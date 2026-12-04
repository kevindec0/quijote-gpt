"""Paso 3: la arquitectura GPT (diapositivas 6, 7 y 8)."""
import torch
import torch.nn as nn
from torch.nn import functional as F
from huggingface_hub import PyTorchModelHubMixin


class Head(nn.Module):
    """Una cabeza de atención causal: cada carácter mira solo hacia atrás."""

    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.query = nn.Linear(n_embd, head_size, bias=False)  # ¿qué busco?
        self.key = nn.Linear(n_embd, head_size, bias=False)    # ¿qué ofrezco?
        self.value = nn.Linear(n_embd, head_size, bias=False)  # ¿qué comunico?
        # Máscara triangular: no es un peso que se aprenda, por eso es un buffer
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)), persistent=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q = self.query(x)  # (B, T, head_size)
        k = self.key(x)    # (B, T, head_size)
        v = self.value(x)  # (B, T, head_size)
        # Atención: softmax(Q·Kᵀ / √d) · V
        pesos = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5          # (B, T, T)
        pesos = pesos.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # no ver el futuro
        pesos = F.softmax(pesos, dim=-1)                                 # cada fila suma 1
        pesos = self.dropout(pesos)
        salida = pesos @ v                                               # (B, T, head_size)
        return salida


class MultiHeadAttention(nn.Module):
    """Varias cabezas en paralelo; se concatenan y se proyectan."""

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        head_size = n_embd // n_head
        self.cabezas = nn.ModuleList([Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)])
        self.proyeccion = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        salida = torch.cat([cabeza(x) for cabeza in self.cabezas], dim=-1)
        return self.dropout(self.proyeccion(salida))


class MLP(nn.Module):
    """Red feed-forward: cada carácter "piensa" por su cuenta."""

    def __init__(self, n_embd, dropout):
        super().__init__()
        self.red = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.red(x)


class Block(nn.Module):
    """Bloque Transformer: atención (comunicación) + MLP (cómputo)."""

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.atencion = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.mlp = MLP(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.atencion(self.ln1(x))  # conexión residual
        x = x + self.mlp(self.ln2(x))       # conexión residual
        return x


class GPT(nn.Module, PyTorchModelHubMixin):
    """El modelo completo. El Mixin añade save_pretrained, from_pretrained y push_to_hub."""

    def __init__(self, vocab_size, block_size, n_layer, n_head, n_embd, dropout):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)     # qué carácter es
        self.position_embedding = nn.Embedding(block_size, n_embd)  # en qué posición está
        self.bloques = nn.Sequential(*[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)])
        self.ln_final = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)  # puntuación para cada carácter
        self.apply(self._iniciar_pesos)

    def _iniciar_pesos(self, modulo):
        # Pesos pequeños al inicio: el modelo empieza sin preferencias
        if isinstance(modulo, (nn.Linear, nn.Embedding)):
            nn.init.normal_(modulo.weight, mean=0.0, std=0.02)
        if isinstance(modulo, nn.Linear) and modulo.bias is not None:
            nn.init.zeros_(modulo.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok = self.token_embedding(idx)                                     # (B, T, C)
        pos = self.position_embedding(torch.arange(T, device=idx.device))  # (T, C)
        x = tok + pos
        x = self.bloques(x)
        x = self.ln_final(x)
        logits = self.lm_head(x)                                            # (B, T, vocab)
        perdida = None
        if targets is not None:
            perdida = F.cross_entropy(logits.reshape(B * T, -1), targets.reshape(B * T))
        return logits, perdida

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperatura=1.0):
        for _ in range(max_new_tokens):
            idx_recortado = idx[:, -self.block_size:]       # como máximo block_size caracteres
            logits, _ = self(idx_recortado)
            logits = logits[:, -1, :] / temperatura         # solo el último carácter
            probs = F.softmax(logits, dim=-1)
            siguiente = torch.multinomial(probs, num_samples=1)  # muestrear, no elegir siempre el mayor
            idx = torch.cat((idx, siguiente), dim=1)
        return idx


if __name__ == "__main__":
    import json
    import math

    from config import BLOCK_SIZE, DATA_DIR, DROPOUT, N_EMBD, N_HEAD, N_LAYER

    meta = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))
    vocab_size = meta["vocab_size"]
    model = GPT(vocab_size, BLOCK_SIZE, N_LAYER, N_HEAD, N_EMBD, DROPOUT)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Vocabulario: {vocab_size} caracteres")
    print(f"Parámetros:  {n_params / 1e6:.2f} M")
    # Prueba rápida: con pesos aleatorios la pérdida debe ser cercana a ln(vocab_size)
    x = torch.randint(vocab_size, (4, BLOCK_SIZE))
    _, perdida = model(x, x)
    print(f"Pérdida con pesos aleatorios: {perdida.item():.2f}  (ln({vocab_size}) = {math.log(vocab_size):.2f})")

"""Paso 5: generar texto con QuijoteGPT desde la terminal (diapositiva 11)."""
import argparse
import json

import torch

from config import BLOCK_SIZE, DATA_DIR, DROPOUT, MODELO_DIR, N_EMBD, N_HEAD, N_LAYER, SEMILLA
from model import GPT

dispositivo = "cuda" if torch.cuda.is_available() else "cpu"

# Vocabulario: el que se guardó junto al modelo (o el de data/ si aún no hay modelo)
ruta_meta = MODELO_DIR / "meta.json"
if not ruta_meta.exists():
    ruta_meta = DATA_DIR / "meta.json"
meta = json.loads(ruta_meta.read_text(encoding="utf-8"))
stoi = {c: i for i, c in enumerate(meta["caracteres"])}
itos = {i: c for i, c in enumerate(meta["caracteres"])}


def encode(s):
    return [stoi[c] for c in s]


def decode(ids):
    return "".join(itos[i] for i in ids)


def cargar_modelo(sin_entrenar=False):
    """Carga el modelo entrenado, o uno con pesos aleatorios para comparar."""
    if sin_entrenar:
        model = GPT(meta["vocab_size"], BLOCK_SIZE, N_LAYER, N_HEAD, N_EMBD, DROPOUT)
    else:
        if not (MODELO_DIR / "config.json").exists():
            raise SystemExit("No hay modelo entrenado. Ejecuta primero: python train.py")
        model = GPT.from_pretrained(str(MODELO_DIR))
    return model.to(dispositivo).eval()  # eval(): apaga el dropout


def generar_texto(model, prompt, temperatura=0.8, longitud=500):
    """Continúa el texto `prompt` con `longitud` caracteres nuevos."""
    omitidos = sorted({c for c in prompt if c not in stoi})
    if omitidos:
        print(f"Aviso: estos caracteres no están en el vocabulario y se omiten: {omitidos}")
    prompt = "".join(c for c in prompt if c in stoi) or "\n"  # si queda vacío, empieza con un salto de línea
    idx = torch.tensor([encode(prompt)], dtype=torch.long, device=dispositivo)
    salida = model.generate(idx, max_new_tokens=longitud, temperatura=temperatura)
    return decode(salida[0].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Genera texto al estilo del Quijote")
    parser.add_argument("--prompt", default="En un lugar de la Mancha", help="texto inicial")
    parser.add_argument("--temperatura", type=float, default=0.8, help="creatividad: baja = conservador, alta = arriesgado")
    parser.add_argument("--longitud", type=int, default=500, help="caracteres nuevos a generar")
    parser.add_argument("--semilla", type=int, default=SEMILLA, help="semilla aleatoria (para repetir el resultado)")
    parser.add_argument("--sin_entrenar", action="store_true", help="usa pesos aleatorios (el 'antes')")
    args = parser.parse_args()

    torch.manual_seed(args.semilla)
    model = cargar_modelo(args.sin_entrenar)
    estado = "SIN ENTRENAR (pesos aleatorios)" if args.sin_entrenar else "ENTRENADO"
    print(f"--- Modelo {estado} | temperatura {args.temperatura} | semilla {args.semilla} ---\n")
    print(generar_texto(model, args.prompt, args.temperatura, args.longitud))

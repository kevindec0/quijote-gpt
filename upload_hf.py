"""Publica QuijoteGPT en Hugging Face: pesos, vocabulario, gráfica y ficha del modelo."""
import argparse
import json
import os

from huggingface_hub import HfApi, login

from config import MODELO_DIR, OUT_DIR
from model import GPT

parser = argparse.ArgumentParser(description="Sube QuijoteGPT a huggingface.co")
parser.add_argument("--repo", required=True, help="por ejemplo: tu-usuario/quijote-gpt")
parser.add_argument("--github", default="[ENLACE_GITHUB]", help="enlace al repositorio de GitHub")
args = parser.parse_args()

# 1. Iniciar sesión: con la variable HF_TOKEN o pidiendo el token en la terminal
token = os.environ.get("HF_TOKEN")
if token:
    login(token=token)
else:
    login()

# 2. Subir los pesos (model.safetensors) y config.json
model = GPT.from_pretrained(str(MODELO_DIR))
model.push_to_hub(args.repo, commit_message="Sube los pesos de QuijoteGPT")

# 3. Ficha del modelo (README.md) con las métricas reales del entrenamiento
m = json.loads((OUT_DIR / "metricas.json").read_text(encoding="utf-8"))
ficha = f"""---
language: es
license: mit
library_name: pytorch
pipeline_tag: text-generation
tags:
- gpt
- from-scratch
- character-level
- pytorch
- educational
---

# QuijoteGPT

Mini modelo de lenguaje tipo GPT (**{m['parametros'] / 1e6:.1f} M de parámetros**) entrenado **desde cero**,
carácter a carácter, para escribir con el estilo de *Don Quijote de la Mancha*.
Proyecto final de la asignatura Inteligencia Artificial, Institución Universitaria del Putumayo (UniPutumayo), Colombia.

## Descripción

Es un Transformer *decoder-only* (como GPT) que predice el siguiente carácter a partir de los
256 anteriores. Es un proyecto educativo: el código es corto y está comentado en español.

## Datos de entrenamiento

- *Don Quijote de la Mancha*, Miguel de Cervantes. Project Gutenberg eBook n.º 2000 (dominio público).
- Se quitaron la cabecera y el pie de Project Gutenberg.
- Tokenización por caracteres: vocabulario de **{m['vocab_size']}** símbolos.
- División: 90 % entrenamiento, 10 % validación.

## Arquitectura

| Hiperparámetro | Valor |
|---|---|
| Bloques Transformer | 6 |
| Cabezas de atención | 6 |
| Dimensión del embedding | 384 |
| Contexto | 256 caracteres |
| Dropout | 0,2 |
| Parámetros | {m['parametros']:,} |

Entrenamiento: AdamW (lr 1e-3), lotes de 64, {m['pasos_entrenados']} pasos, bf16, en {m['dispositivo']}.

## Resultados

| Métrica | Valor |
|---|---|
| Mejor pérdida de validación | {m['mejor_perdida_val']} (paso {m['paso_mejor']}) |
| Perplejidad de validación | {m['perplejidad']} |
| Tiempo de entrenamiento | {m['minutos_entrenamiento']} minutos |

![Curva de pérdida](perdidas.png)

## Cómo usarlo

Descarga `model.py` del repositorio de GitHub ({args.github}) e instala `torch` y `huggingface_hub`:

```python
import json
import torch
from huggingface_hub import hf_hub_download
from model import GPT

model = GPT.from_pretrained("{args.repo}").eval()
meta = json.load(open(hf_hub_download("{args.repo}", "meta.json"), encoding="utf-8"))
caracteres = meta["caracteres"]
stoi = {{c: i for i, c in enumerate(caracteres)}}

idx = torch.tensor([[stoi[c] for c in "En un lugar de la Mancha"]])
salida = model.generate(idx, max_new_tokens=300, temperatura=0.8)
print("".join(caracteres[i] for i in salida[0].tolist()))
```

## Limitaciones

- Es muy pequeño: imita la ortografía, el vocabulario y el ritmo del Quijote, pero no entiende lo que escribe
  y las frases pierden sentido después de unas líneas.
- Solo conoce los {m['vocab_size']} caracteres del libro; cualquier otro símbolo se ignora.
- No es un asistente: no sigue instrucciones ni responde preguntas (no tiene afinado SFT ni RLHF).
- Puede repetir fragmentos del libro original.

## Créditos

- Autor: Kevin Erazo, Institución Universitaria del Putumayo (UniPutumayo).
- Basado en la clase "Let's build GPT: from scratch, in code, spelled out" de Andrej Karpathy y en nanoGPT.
- Texto: Project Gutenberg.
"""

# 4. Subir el vocabulario, la gráfica y la ficha
api = HfApi()
api.upload_file(path_or_fileobj=str(MODELO_DIR / "meta.json"), path_in_repo="meta.json", repo_id=args.repo)
api.upload_file(path_or_fileobj=str(OUT_DIR / "perdidas.png"), path_in_repo="perdidas.png", repo_id=args.repo)
api.upload_file(path_or_fileobj=ficha.encode("utf-8"), path_in_repo="README.md", repo_id=args.repo)
print(f"Listo: https://huggingface.co/{args.repo}")

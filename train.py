"""Paso 4: entrenar QuijoteGPT (diapositivas 9 y 10)."""
import argparse
import csv
import json
import math
import shutil
import time

import matplotlib
matplotlib.use("Agg")  # dibuja la gráfica en un archivo, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import (BATCH_SIZE, BLOCK_SIZE, DATA_DIR, DROPOUT, EVAL_INTERVAL, EVAL_ITERS,
                    LEARNING_RATE, MAX_PASOS, MODELO_DIR, N_EMBD, N_HEAD, N_LAYER, OUT_DIR, SEMILLA)
from model import GPT

parser = argparse.ArgumentParser(description="Entrena QuijoteGPT")
parser.add_argument("--demo", action="store_true", help="entrena sin guardar nada (para mostrarlo en vivo)")
args = parser.parse_args()

torch.manual_seed(SEMILLA)
dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
# bf16 en la GPU: usa la mitad de memoria y es más rápido (en CPU se desactiva)
autocast_bf16 = torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dispositivo == "cuda"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Datos tokenizados (np.memmap lee del disco sin cargar todo en memoria)
meta = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))
vocab_size = meta["vocab_size"]
datos = {
    "train": np.memmap(DATA_DIR / "train.bin", dtype=np.uint16, mode="r"),
    "val": np.memmap(DATA_DIR / "val.bin", dtype=np.uint16, mode="r"),
}


def obtener_lote(split):
    """BATCH_SIZE fragmentos al azar (x) y los mismos desplazados una posición (y)."""
    d = datos[split]
    inicios = torch.randint(len(d) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([torch.from_numpy(d[i:i + BLOCK_SIZE].astype(np.int64)) for i in inicios])
    y = torch.stack([torch.from_numpy(d[i + 1:i + 1 + BLOCK_SIZE].astype(np.int64)) for i in inicios])
    return x.to(dispositivo), y.to(dispositivo)


@torch.no_grad()
def estimar_perdida():
    """Pérdida media en train y val, sin dropout y sin calcular gradientes."""
    resultado = {}
    model.eval()
    for split in ["train", "val"]:
        perdidas = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = obtener_lote(split)
            with autocast_bf16:
                _, perdida = model(X, Y)
            perdidas[k] = perdida.item()
        resultado[split] = perdidas.mean().item()
    model.train()
    return resultado


model = GPT(vocab_size, BLOCK_SIZE, N_LAYER, N_HEAD, N_EMBD, DROPOUT).to(dispositivo)
optimizador = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
max_pasos = MAX_PASOS
n_params = sum(p.numel() for p in model.parameters())

print(f"Dispositivo: {dispositivo}")
if dispositivo == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Parámetros: {n_params / 1e6:.2f} M")
print(f"Pérdida inicial esperada: ln({vocab_size}) = {math.log(vocab_size):.2f}")
if args.demo:
    print("MODO DEMO: no se guardará nada. Detén con Ctrl+C.")

historial = []  # filas (paso, pérdida train, pérdida val)
mejor_val, mejor_paso = float("inf"), 0
inicio = time.time()
try:
    for paso in range(max_pasos):
        # Evaluar cada EVAL_INTERVAL pasos (y en el último)
        if paso % EVAL_INTERVAL == 0 or paso == max_pasos - 1:
            p = estimar_perdida()
            minutos = (time.time() - inicio) / 60
            print(f"paso {paso:5d} | train {p['train']:.4f} | val {p['val']:.4f} | "
                  f"perplejidad {math.exp(p['val']):6.2f} | {minutos:5.1f} min")
            historial.append((paso, p["train"], p["val"]))
            if p["val"] < mejor_val:
                mejor_val, mejor_paso = p["val"], paso
                if not args.demo:
                    model.save_pretrained(MODELO_DIR)
                    shutil.copy(DATA_DIR / "meta.json", MODELO_DIR / "meta.json")
                    print("        * mejor modelo guardado en out/quijote-gpt")

        # Un paso de entrenamiento: predecir, medir el error, corregir los pesos
        X, Y = obtener_lote("train")
        with autocast_bf16:
            logits, perdida = model(X, Y)
        optimizador.zero_grad(set_to_none=True)
        perdida.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # evita saltos bruscos
        optimizador.step()
except torch.cuda.OutOfMemoryError:
    raise SystemExit("\nERROR: la GPU se quedó sin memoria. Baja BATCH_SIZE a 32 en config.py y vuelve a ejecutar.")
except KeyboardInterrupt:
    print("\nEntrenamiento detenido con Ctrl+C.")

if args.demo:
    print("Modo demo terminado: no se guardó nada.")
    raise SystemExit
if not historial:
    raise SystemExit("No hubo ninguna evaluación: no hay nada que guardar.")

minutos_total = (time.time() - inicio) / 60
print(f"\nEntrenamiento terminado en {minutos_total:.1f} minutos.")
print(f"Mejor pérdida de validación: {mejor_val:.4f} (paso {mejor_paso}), "
      f"perplejidad {math.exp(mejor_val):.2f}")

# Guardar las pérdidas en CSV
with open(OUT_DIR / "perdidas.csv", "w", newline="", encoding="utf-8") as f:
    escritor = csv.writer(f)
    escritor.writerow(["paso", "train", "val"])
    escritor.writerows(historial)

# Gráfica de la curva de pérdida
pasos, perdidas_train, perdidas_val = zip(*historial)
plt.figure(figsize=(8, 5))
plt.plot(pasos, perdidas_train, color="tab:blue", label="Entrenamiento")
plt.plot(pasos, perdidas_val, color="tab:orange", label="Validación")
plt.scatter([mejor_paso], [mejor_val], color="red", zorder=3,
            label=f"Mejor val: {mejor_val:.3f} (paso {mejor_paso})")
plt.xlabel("Paso de entrenamiento")
plt.ylabel("Pérdida (entropía cruzada)")
plt.title("QuijoteGPT · curva de pérdida")
plt.grid(alpha=0.3)
plt.legend()
plt.savefig(OUT_DIR / "perdidas.png", dpi=150, bbox_inches="tight")

# Métricas finales
metricas = {
    "mejor_perdida_val": round(mejor_val, 4),
    "perplejidad": round(math.exp(mejor_val), 2),
    "paso_mejor": mejor_paso,
    "pasos_entrenados": pasos[-1] + 1,
    "minutos_entrenamiento": round(minutos_total, 1),
    "parametros": n_params,
    "vocab_size": vocab_size,
    "dispositivo": torch.cuda.get_device_name(0) if dispositivo == "cuda" else "cpu",
}
(OUT_DIR / "metricas.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
print("Guardados: out/perdidas.csv, out/perdidas.png, out/metricas.json")

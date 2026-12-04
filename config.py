"""Hiperparámetros de QuijoteGPT: todo se ajusta desde este archivo."""
from pathlib import Path

# --- Entrenamiento ---
BATCH_SIZE = 64        # fragmentos de texto que el modelo ve a la vez (lote)
BLOCK_SIZE = 256       # contexto: cuántos caracteres "mira" el modelo hacia atrás
LEARNING_RATE = 1e-3   # tasa de aprendizaje del optimizador AdamW
MAX_PASOS = 5000       # pasos totales de entrenamiento
EVAL_INTERVAL = 250    # cada cuántos pasos medimos la pérdida en train y val
EVAL_ITERS = 100       # cuántos lotes promediamos en cada medición

# --- Arquitectura del modelo ---
N_LAYER = 6            # bloques Transformer apilados
N_HEAD = 6             # cabezas de atención por bloque
N_EMBD = 384           # tamaño del vector (embedding) de cada carácter
DROPOUT = 0.2          # fracción de neuronas que se "apagan" al entrenar

SEMILLA = 1337         # semilla para que los resultados se puedan repetir

# --- Rutas (relativas a esta carpeta) ---
RAIZ = Path(__file__).resolve().parent
DATA_DIR = RAIZ / "data"               # texto, vocabulario y datos tokenizados
OUT_DIR = RAIZ / "out"                 # gráfica, métricas y modelo entrenado
MODELO_DIR = OUT_DIR / "quijote-gpt"   # carpeta del mejor modelo guardado

# QuijoteGPT 🛡️

Un mini modelo de lenguaje tipo **GPT** (~10,8 millones de parámetros) creado **desde cero** con PyTorch,
que aprende a escribir con el estilo de *Don Quijote de la Mancha*, carácter a carácter.

Trabajo final de la asignatura **Inteligencia Artificial**, Institución Universitaria del Putumayo (UniPutumayo), Colombia.

- 🎬 **Video explicativo:** [ENLACE_YOUTUBE] (el archivo también está en [`video/`](video/))
- 🤗 **Modelo en Hugging Face:** [ENLACE_HUGGINGFACE]

## ¿Qué es?

Un Transformer *decoder-only* (la misma familia que GPT) que recibe hasta 256 caracteres y predice el siguiente.
Se entrena con el texto completo del Quijote (Project Gutenberg, dominio público) y, al terminar, puede
continuar cualquier frase "a lo Cervantes". El código es corto, está comentado en español y sigue los
5 pasos de la teoría: **datos → tokenización → modelo → entrenamiento → generación**.

| | |
|---|---|
| Datos | *Don Quijote de la Mancha*, ~2,1 millones de caracteres |
| Tokenizador | por caracteres (~92 símbolos) |
| Arquitectura | 6 bloques, 6 cabezas de atención, embedding de 384, contexto de 256 |
| Entrenamiento | AdamW, lr 1e-3, lotes de 64, 5 000 pasos, bf16 en GPU |

## Requisitos

- Python 3.11
- GPU NVIDIA recomendada (probado en una RTX 5060 Laptop de 8 GB). También funciona en CPU, pero mucho más lento.
- **PyTorch con CUDA 12.8 o superior** si la GPU es de la serie RTX 50 (arquitectura Blackwell, sm_120).
  Con versiones cu126 o anteriores aparece el error `sm_120 is not compatible`.

## Instalación (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Uso: los comandos en orden

```powershell
python prepare.py                                   # 1. descarga, limpia y tokeniza el Quijote
python model.py                                     # 2. crea el modelo y cuenta sus parámetros
python train.py                                     # 3. entrena (guarda el mejor modelo en out/quijote-gpt)
python generate.py --sin_entrenar                   # 4. texto ANTES de entrenar (pesos aleatorios)
python generate.py                                  # 5. texto DESPUÉS de entrenar
python generate.py --temperatura 0.5                #    más conservador
python generate.py --temperatura 1.2                #    más arriesgado
python app.py                                       # 6. interfaz web en http://127.0.0.1:7860
python upload_hf.py --repo tu-usuario/quijote-gpt   # 7. publica el modelo en Hugging Face
```

`python train.py --demo` entrena sin guardar nada (útil para mostrar el entrenamiento en vivo sin borrar el modelo ya entrenado).

Si la GPU se queda sin memoria, baja `BATCH_SIZE` a 32 en `config.py`.

## Resultados

Métricas reales en [`out/metricas.json`](out/metricas.json):

| Métrica | Valor |
|---|---|
| Pérdida inicial (≈ ln 92) | ≈ 4,5 |
| Mejor pérdida de validación | [X] (paso [X]) |
| Perplejidad de validación | [X] |
| Tiempo de entrenamiento | [X] minutos en una RTX 5060 Laptop |

![Curva de pérdida](out/perdidas.png)

Ejemplo de texto generado (temperatura 0.8):

```
[PEGAR AQUÍ UN EJEMPLO REAL DE python generate.py]
```

## Estructura del proyecto

```
quijote-gpt/
  config.py        ← todos los hiperparámetros en un solo lugar
  prepare.py       ← descarga, limpia, tokeniza y divide los datos
  model.py         ← la arquitectura GPT (atención escrita a mano)
  train.py         ← entrenamiento, checkpoints y gráfica de pérdida
  generate.py      ← genera texto desde la terminal
  app.py           ← interfaz web con Gradio
  upload_hf.py     ← publica el modelo en Hugging Face
  requirements.txt
  data/            ← se llena al ejecutar prepare.py
  out/             ← se llena al ejecutar train.py
  video/           ← el video del proyecto (con Git LFS)
```

## El video en el repositorio (Git LFS)

Los videos son archivos grandes, así que se suben con **Git LFS** (Large File Storage):

```powershell
git lfs install
git lfs track "*.mp4"
git add .gitattributes video/quijote-gpt.mp4
git commit -m "Agrega el video del proyecto"
git push
```

## Créditos

- **Autor:** Kevin Erazo, Institución Universitaria del Putumayo (UniPutumayo).
- Andrej Karpathy, clase *"Let's build GPT: from scratch, in code, spelled out"* y el repositorio
  [nanoGPT](https://github.com/karpathy/nanoGPT), en los que se basa la arquitectura.
- [Project Gutenberg](https://www.gutenberg.org/ebooks/2000): *Don Quijote*, de Miguel de Cervantes (dominio público).

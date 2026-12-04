"""Pasos 1 y 2: descargar el Quijote, limpiarlo, tokenizarlo y dividirlo."""
import json
import urllib.request

import numpy as np

from config import DATA_DIR

URLS = [
    "https://www.gutenberg.org/cache/epub/2000/pg2000.txt",   # principal
    "https://gutenberg.pglaf.org/cache/epub/2000/pg2000.txt",  # espejo oficial
]

DATA_DIR.mkdir(parents=True, exist_ok=True)
ruta_raw = DATA_DIR / "quijote_raw.txt"

# 1. Descargar el libro (solo la primera vez)
if ruta_raw.exists():
    print(f"El libro ya estaba descargado en {ruta_raw.name}")
else:
    datos_bytes = None
    for url in URLS:
        try:
            print(f"Descargando {url} ...")
            peticion = urllib.request.Request(url, headers={"User-Agent": "QuijoteGPT/1.0"})
            with urllib.request.urlopen(peticion, timeout=60) as respuesta:
                datos_bytes = respuesta.read()
            break
        except Exception as error:  # por ejemplo, 503 por mantenimiento
            print(f"  No se pudo ({error}). Probando la siguiente URL...")
    if datos_bytes is None:
        raise SystemExit("No se pudo descargar el libro. Revisa tu conexión a internet.")
    # El servidor no declara la codificación: la decodificamos nosotros como UTF-8
    texto_raw = datos_bytes.decode("utf-8").replace("\r\n", "\n")
    ruta_raw.write_text(texto_raw, encoding="utf-8", newline="\n")
    print(f"Descargados {len(datos_bytes):,} bytes")

# 2. Quitar la cabecera y el pie de Project Gutenberg
lineas = ruta_raw.read_text(encoding="utf-8").split("\n")
inicio = next(i for i, linea in enumerate(lineas) if linea.startswith("*** START OF"))
fin = next(i for i, linea in enumerate(lineas) if linea.startswith("*** END OF"))
texto = "\n".join(lineas[inicio + 1:fin]).strip()
(DATA_DIR / "quijote.txt").write_text(texto, encoding="utf-8", newline="\n")

# 3. Tokenizador por caracteres: cada carácter distinto recibe un número
caracteres = sorted(set(texto))
vocab_size = len(caracteres)
stoi = {c: i for i, c in enumerate(caracteres)}  # string -> int
itos = {i: c for i, c in enumerate(caracteres)}  # int -> string


def encode(s):
    """Texto -> lista de números."""
    return [stoi[c] for c in s]


def decode(ids):
    """Lista de números -> texto."""
    return "".join(itos[i] for i in ids)


meta = {"vocab_size": vocab_size, "caracteres": caracteres}
(DATA_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

# 4. Codificar todo el libro y dividir 90 % entrenamiento / 10 % validación
datos = np.array(encode(texto), dtype=np.uint16)
n = int(0.9 * len(datos))
datos[:n].tofile(DATA_DIR / "train.bin")
datos[n:].tofile(DATA_DIR / "val.bin")

# 5. Resumen
print(f"Total de caracteres:      {len(texto):,}")
print(f"Tamaño del vocabulario:   {vocab_size}")
print(f"Caracteres: {''.join(caracteres)!r}")
print(f"Tokens de entrenamiento:  {n:,}")
print(f"Tokens de validación:     {len(datos) - n:,}")
ejemplo = encode("Sancho")
print(f'encode("Sancho") -> {ejemplo}')
print(f"decode({ejemplo}) -> {decode(ejemplo)!r}")

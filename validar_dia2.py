import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
DATOS = BASE / "datos"

with open(DATOS / "fragmentos.json", encoding="utf-8") as f:
    fragmentos = json.load(f)

with open(DATOS / "indice_info.json", encoding="utf-8") as f:
    info = json.load(f)

vectores = np.load(
    DATOS / "embeddings.npy",
    allow_pickle=False
)

print("VALIDACION DEL DIA 2")
print("-" * 40)

print(f"Fragmentos: {len(fragmentos)}")
print(f"Vectores: {vectores.shape[0]}")
print(f"Dimensiones: {vectores.shape[1]}")

# Validar cantidad de registros
assert len(fragmentos) == vectores.shape[0], (
    "La cantidad de vectores no coincide."
)

# Validar dimensiones del modelo
assert vectores.shape[1] == 384, (
    "Las dimensiones no son correctas."
)

assert info["dimensiones"] == 384

# Comprobar valores numericos
assert np.isfinite(vectores).all(), (
    "Existen valores numericos invalidos."
)

# Comprobar normalizacion de vectores
normas = np.linalg.norm(vectores, axis=1)

assert np.allclose(normas, 1.0, atol=0.01), (
    "Los vectores no estan normalizados."
)

print("Valores numericos: CORRECTOS")
print("Normalizacion: CORRECTA")
print("Resultado: VALIDACION CORRECTA")
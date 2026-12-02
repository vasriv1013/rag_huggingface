import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Definir rutas del proyecto
BASE = Path(__file__).resolve().parent
DATOS = BASE / "datos"
EVIDENCIA = BASE / "evidencia"

ARCHIVO_JSON = DATOS / "fragmentos.json"
ARCHIVO_VECTORES = DATOS / "embeddings.npy"
ARCHIVO_INFO = DATOS / "indice_info.json"

# 2. Modelo de Hugging Face
MODELO = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)


# 3. Calcular huella del archivo original
def calcular_hash(ruta):
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


# 4. Leer los fragmentos del Dia 1
def cargar_fragmentos():
    if not ARCHIVO_JSON.exists():
        raise FileNotFoundError(
            "No existe datos/fragmentos.json. "
            "Ejecute primero el Dia 1."
        )

    with open(ARCHIVO_JSON, "r", encoding="utf-8") as f:
        fragmentos = json.load(f)

    if not isinstance(fragmentos, list) or not fragmentos:
        raise ValueError("No existen fragmentos validos.")

    for fragmento in fragmentos:
        if not all(
            campo in fragmento
            for campo in ("id", "documento", "pagina", "texto")
        ):
            raise ValueError("Un fragmento tiene campos incompletos.")

        if not isinstance(fragmento["texto"], str):
            raise ValueError("Se encontro texto no valido.")

        if not fragmento["texto"].strip():
            raise ValueError("Se encontro un fragmento vacio.")

    return fragmentos


# 5. Crear embeddings
def generar_indice():
    DATOS.mkdir(exist_ok=True)
    EVIDENCIA.mkdir(exist_ok=True)

    print("Iniciando vectorizacion documental...")

    fragmentos = cargar_fragmentos()
    textos = [item["texto"] for item in fragmentos]

    print(f"Fragmentos encontrados: {len(textos)}")
    print(f"Cargando modelo: {MODELO}")

    # Primera ejecucion: descarga el modelo
    modelo = SentenceTransformer(MODELO, device="cpu")

    print("Generando embeddings...")

    vectores = modelo.encode(
        textos,
        batch_size=8,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Convertir a matriz numerica
    vectores = np.asarray(vectores, dtype=np.float32)

    # 6. Guardar matriz de embeddings
    np.save(ARCHIVO_VECTORES, vectores)

    # 7. Guardar informacion del indice
    informacion = {
        "modelo": MODELO,
        "fragmentos": len(fragmentos),
        "dimensiones": int(vectores.shape[1]),
        "hash_fragmentos": calcular_hash(ARCHIVO_JSON),
        "normalizados": True
    }

    with open(ARCHIVO_INFO, "w", encoding="utf-8") as f:
        json.dump(
            informacion,
            f,
            ensure_ascii=False,
            indent=4
        )

    # 8. Guardar evidencia de vectorizacion
    reporte = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "modelo": MODELO,
        "fragmentos_vectorizados": len(fragmentos),
        "forma_matriz": list(vectores.shape),
        "resultado": "CORRECTO"
    }

    ruta_reporte = EVIDENCIA / "reporte_dia2.json"

    with open(ruta_reporte, "w", encoding="utf-8") as f:
        json.dump(
            reporte,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("\nINDEXACION FINALIZADA")
    print(f"Fragmentos: {len(fragmentos)}")
    print(f"Dimensiones: {vectores.shape[1]}")
    print(f"Matriz generada: {vectores.shape}")
    print(f"Archivo guardado: {ARCHIVO_VECTORES}")
    print(f"Reporte generado: {ruta_reporte}")


if __name__ == "__main__":
    try:
        generar_indice()
    except Exception as error:
        print(f"ERROR: {error}")
        raise SystemExit(1)
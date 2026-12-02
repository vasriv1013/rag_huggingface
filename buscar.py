import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Rutas del proyecto
BASE = Path(__file__).resolve().parent
DATOS = BASE / "datos"
EVIDENCIA = BASE / "evidencia"

ARCHIVO_JSON = DATOS / "fragmentos.json"
ARCHIVO_VECTORES = DATOS / "embeddings.npy"
ARCHIVO_INFO = DATOS / "indice_info.json"

# Cantidad de resultados que se mostraran
TOP_K = 3


# 2. Leer los datos generados
def cargar_indice():
    with open(ARCHIVO_JSON, "r", encoding="utf-8") as f:
        fragmentos = json.load(f)

    with open(ARCHIVO_INFO, "r", encoding="utf-8") as f:
        informacion = json.load(f)

    vectores = np.load(
        ARCHIVO_VECTORES,
        allow_pickle=False
    )

    # Verificar consistencia del indice
    hash_actual = hashlib.sha256(
        ARCHIVO_JSON.read_bytes()
    ).hexdigest()

    if hash_actual != informacion["hash_fragmentos"]:
        raise ValueError(
            "Los fragmentos cambiaron. "
            "Ejecute nuevamente python indexar.py"
        )

    if vectores.ndim != 2:
        raise ValueError("La matriz vectorial no es valida.")

    if len(fragmentos) != len(vectores):
        raise ValueError(
            "Cantidad de fragmentos y vectores diferente."
        )

    if vectores.shape[1] != informacion["dimensiones"]:
        raise ValueError("Dimensiones incompatibles.")

    return fragmentos, vectores, informacion


# 3. Buscar fragmentos relevantes
def buscar(pregunta, modelo, fragmentos, vectores):
    # Convertir pregunta en vector
    vector_pregunta = modelo.encode(
        pregunta,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Comparar pregunta con todos los documentos
    similitudes = vectores @ vector_pregunta

    # Ordenar las puntuaciones de mayor a menor
    indices = np.argsort(similitudes)[::-1][:TOP_K]

    resultados = []

    for indice in indices:
        fragmento = fragmentos[int(indice)]

        resultados.append({
            "id": fragmento["id"],
            "documento": fragmento["documento"],
            "pagina": fragmento["pagina"],
            "similitud": round(float(similitudes[indice]), 4),
            "texto": fragmento["texto"]
        })

    return resultados


# 4. Mostrar los resultados
def mostrar_resultados(resultados):
    print("\nRESULTADOS DE BUSQUEDA")
    print("=" * 50)

    for numero, resultado in enumerate(resultados, start=1):
        print(f"\nRESULTADO {numero}")
        print(f"Documento: {resultado['documento']}")
        print(f"Pagina: {resultado['pagina']}")
        print(f"Similitud: {resultado['similitud']:.4f}")
        print(f"Contenido: {resultado['texto']}")
        print("-" * 50)


# 5. Guardar evidencia de las consultas
def guardar_consultas(historial):
    EVIDENCIA.mkdir(exist_ok=True)

    ruta = EVIDENCIA / "consultas_dia2.json"

    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(
            historial,
            f,
            ensure_ascii=False,
            indent=4
        )

    print(f"\nConsultas guardadas en: {ruta}")


# 6. Programa principal
def main():
    print("Cargando indice documental...")

    fragmentos, vectores, info = cargar_indice()

    print("Cargando modelo de Hugging Face...")
    modelo = SentenceTransformer(
        info["modelo"],
        device="cpu"
    )

    print("\nBUSCADOR SEMANTICO RAG")
    print(f"Fragmentos disponibles: {len(fragmentos)}")
    print("Escriba 'salir' para finalizar.")

    historial = []

    while True:
        pregunta = input("\nIngrese una pregunta: ").strip()

        if pregunta.lower() == "salir":
            break

        if not pregunta:
            print("Debe escribir una pregunta.")
            continue

        resultados = buscar(
            pregunta,
            modelo,
            fragmentos,
            vectores
        )

        mostrar_resultados(resultados)

        historial.append({
            "fecha": datetime.now().isoformat(timespec="seconds"),
            "pregunta": pregunta,
            "resultados": resultados
        })

        # Guardar despues de cada consulta
        guardar_consultas(historial)

    print("\nBuscador finalizado.")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, KeyError) as error:
        print(f"ERROR: {error}")
        print("Compruebe el indice ejecutando python indexar.py")
        raise SystemExit(1)
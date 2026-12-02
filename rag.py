import json
from datetime import datetime
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer
from buscar import cargar_indice, buscar

BASE = Path(__file__).resolve().parent
EVIDENCIA = BASE / "evidencia"
MODELO_GENERATIVO = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_TOKENS = 180
UMBRAL_SIMILITUD = 0.35
MENSAJE_SIN_INFORMACION = (
    "No encuentro información suficiente en los documentos para responder."
)


def construir_contexto(resultados):
    bloques = []
    for numero, resultado in enumerate(resultados, start=1):
        bloques.append(
            f"[Fuente {numero}]\n"
            f"Documento: {resultado['documento']}\n"
            f"Página: {resultado['pagina']}\n"
            f"Contenido: {resultado['texto']}"
        )
    return "\n\n".join(bloques)


def generar_respuesta(pregunta, contexto, tokenizador, modelo):
    instrucciones = (
        "Eres un asistente de consulta documental. "
        "Responde siempre en español, exclusivamente con el contexto. "
        "No inventes datos ni utilices información externa. "
        "Si no hay información suficiente, responde exactamente: "
        f"'{MENSAJE_SIN_INFORMACION}' "
        "Sé breve, claro y preciso."
    )
    mensaje_usuario = (
        f"CONTEXTO DOCUMENTAL:\n{contexto}\n\n"
        f"PREGUNTA:\n{pregunta}\n\nRESPUESTA:"
    )
    mensajes = [
        {"role": "system", "content": instrucciones},
        {"role": "user", "content": mensaje_usuario}
    ]
    entradas = tokenizador.apply_chat_template(
        mensajes,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    )
    with torch.inference_mode():
        salida = modelo.generate(
            entradas,
            max_new_tokens=MAX_TOKENS,
            do_sample=False,
            pad_token_id=tokenizador.eos_token_id
        )
    nuevos_tokens = salida[0][entradas.shape[1]:]
    return tokenizador.decode(
        nuevos_tokens, skip_special_tokens=True
    ).strip()


def mostrar_fuentes(resultados):
    print("\nFUENTES RECUPERADAS")
    print("-" * 50)
    for numero, resultado in enumerate(resultados, start=1):
        print(f"Fuente {numero}:")
        print(f" Documento: {resultado['documento']}")
        print(f" Página: {resultado['pagina']}")
        print(f" Similitud: {resultado['similitud']:.4f}\n")


def guardar_historial(historial):
    EVIDENCIA.mkdir(exist_ok=True)
    archivo = EVIDENCIA / "consultas_rag.json"
    with open(archivo, "w", encoding="utf-8") as f:
        json.dump(historial, f, ensure_ascii=False, indent=4)


def main():
    print("INICIANDO SISTEMA RAG")
    fragmentos, vectores, info = cargar_indice()

    print("Cargando modelo de embeddings...")
    modelo_embeddings = SentenceTransformer(info["modelo"], device="cpu")

    print("Cargando modelo generativo...")
    tokenizador = AutoTokenizer.from_pretrained(MODELO_GENERATIVO)
    modelo_generativo = AutoModelForCausalLM.from_pretrained(
        MODELO_GENERATIVO, torch_dtype=torch.float32
    )
    modelo_generativo.to("cpu")
    modelo_generativo.eval()

    print("\nSISTEMA RAG OPERATIVO")
    print(f"Fragmentos disponibles: {len(fragmentos)}")
    print("Escriba 'salir' para finalizar.")

    historial = []
    while True:
        pregunta = input("\nPregunta: ").strip()
        if pregunta.lower() == "salir":
            break
        if not pregunta:
            print("Debe escribir una pregunta.")
            continue

        resultados = buscar(pregunta, modelo_embeddings, fragmentos, vectores)
        relevantes = [
            item for item in resultados
            if item["similitud"] >= UMBRAL_SIMILITUD
        ]

        if not relevantes:
            respuesta = MENSAJE_SIN_INFORMACION
        else:
            contexto = construir_contexto(relevantes)
            respuesta = generar_respuesta(
                pregunta, contexto, tokenizador, modelo_generativo
            )

        print("\nRESPUESTA RAG")
        print("=" * 50)
        print(respuesta)
        if relevantes:
            mostrar_fuentes(relevantes)
        else:
            print("\nNo se recuperaron fuentes suficientes.")

        historial.append({
            "fecha": datetime.now().isoformat(timespec="seconds"),
            "pregunta": pregunta,
            "respuesta": respuesta,
            "fuentes": relevantes
        })
        guardar_historial(historial)

    print("\nSistema RAG finalizado.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}")
        raise SystemExit(1)
    
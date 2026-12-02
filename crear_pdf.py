from pathlib import Path
import pymupdf

CARPETA = Path(__file__).resolve().parent / "documentos"
CARPETA.mkdir(exist_ok=True)
archivo = CARPETA / "introduccion_rag.pdf"

contenido = [
    (
        "Introduccion a RAG",
        "RAG significa Retrieval-Augmented Generation. "
        "Es una arquitectura que combina recuperacion de "
        "informacion con generacion de texto.\n\n"
        "Su objetivo es mejorar las respuestas de un modelo "
        "de lenguaje utilizando documentos externos.\n\n"
        "Un sistema RAG puede consultar manuales, informes, "
        "documentacion tecnica y otras fuentes de conocimiento."
    ),
    (
        "Procesamiento documental",
        "El procesamiento documental permite extraer texto "
        "de archivos PDF para su posterior analisis.\n\n"
        "Una tecnica importante es el chunking, que divide "
        "el texto en fragmentos pequenos.\n\n"
        "Los fragmentos pueden conservar informacion sobre "
        "el nombre del documento y su pagina de origen."
    ),
    (
        "Embeddings y busqueda semantica",
        "Los embeddings representan textos mediante vectores "
        "numericos que permiten comparar su significado.\n\n"
        "Hugging Face dispone de modelos que pueden generar "
        "representaciones vectoriales del texto.\n\n"
        "La busqueda semantica permite recuperar fragmentos "
        "relevantes incluso cuando las palabras de una "
        "pregunta no coinciden exactamente con el documento."
    ),
    (
        "Generacion de respuestas",
        "Un sistema RAG recupera fragmentos relevantes "
        "y los proporciona como contexto a un modelo "
        "generativo de lenguaje.\n\n"
        "El modelo utiliza ese contexto para construir "
        "una respuesta relacionada con la pregunta.\n\n"
        "Las respuestas deben asociarse con sus fuentes. "
        "Cuando no exista informacion suficiente, el sistema "
        "debe reconocer esa limitacion."
    ),
]

documento = pymupdf.open()

for titulo, texto in contenido:
    pagina = documento.new_page()
    pagina.insert_text((50, 60), titulo, fontsize=18)
    area = pymupdf.Rect(50, 100, 540, 760)
    pagina.insert_textbox(area, texto, fontsize=12, lineheight=1.5)

documento.save(archivo)
documento.close()
print(f"PDF generado correctamente: {archivo}")
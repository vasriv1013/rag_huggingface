import json
from datetime import datetime
from pathlib import Path
import pymupdf

# 1. Rutas del proyecto
BASE = Path(__file__).resolve().parent
CARPETA_PDF = BASE / "documentos"
CARPETA_DATOS = BASE / "datos"
CARPETA_EVIDENCIA = BASE / "evidencia"

# 2. Parametros de fragmentacion
TAMANO_FRAGMENTO = 500
SOLAPAMIENTO = 100

# 3. Extraer el texto por pagina
def extraer_texto_pdf(ruta_pdf):
    paginas = []
    with pymupdf.open(ruta_pdf) as documento:
        for numero, pagina in enumerate(documento, start=1):
            texto = pagina.get_text("text", sort=True)
            if texto.strip():
                paginas.append({
                    "pagina": numero,
                    "texto": texto.strip()
                })
    return paginas

# 4. Crear fragmentos con solapamiento
def fragmentar_texto(texto):
    fragmentos = []
    if not texto:
        return fragmentos
    paso = TAMANO_FRAGMENTO - SOLAPAMIENTO
    for inicio in range(0, len(texto), paso):
        fin = inicio + TAMANO_FRAGMENTO
        fragmento = texto[inicio:fin].strip()
        if fragmento:
            fragmentos.append(fragmento)
        if fin >= len(texto):
            break
    return fragmentos

# 5. Procesar todos los archivos PDF
def procesar_documentos():
    CARPETA_PDF.mkdir(exist_ok=True)
    CARPETA_DATOS.mkdir(exist_ok=True)
    CARPETA_EVIDENCIA.mkdir(exist_ok=True)

    archivos = sorted(CARPETA_PDF.glob("*.pdf"))
    if not archivos:
        print("No se encontraron documentos PDF.")
        return

    todos_fragmentos = []
    resumen = []

    for ruta_pdf in archivos:
        print(f"\nProcesando: {ruta_pdf.name}")
        try:
            paginas = extraer_texto_pdf(ruta_pdf)
        except Exception as error:
            print(f"Error al leer PDF: {error}")
            continue

        cantidad = 0
        for pagina in paginas:
            fragmentos = fragmentar_texto(pagina["texto"])
            for fragmento in fragmentos:
                registro = {
                    "id": len(todos_fragmentos) + 1,
                    "documento": ruta_pdf.name,
                    "pagina": pagina["pagina"],
                    "texto": fragmento
                }
                todos_fragmentos.append(registro)
                cantidad += 1

        resumen.append({
            "documento": ruta_pdf.name,
            "paginas_con_texto": len(paginas),
            "fragmentos": cantidad
        })
        print(f"Paginas con texto: {len(paginas)}")
        print(f"Fragmentos generados: {cantidad}")

    if not resumen:
        print("No se pudieron procesar documentos.")
        return

    # 6. Guardar fragmentos JSON
    ruta_json = CARPETA_DATOS / "fragmentos.json"
    with open(ruta_json, "w", encoding="utf-8") as archivo:
        json.dump(todos_fragmentos, archivo,
                  ensure_ascii=False, indent=4)

    # 7. Guardar texto de consulta
    ruta_txt = CARPETA_DATOS / "texto_extraido.txt"
    with open(ruta_txt, "w", encoding="utf-8") as archivo:
        for registro in todos_fragmentos:
            archivo.write(
                f"\nDocumento: {registro['documento']}\n"
                f"Pagina: {registro['pagina']}\n"
                f"{registro['texto']}\n"
                + "-" * 50 + "\n"
            )

    # 8. Guardar reporte
    reporte = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "documentos_procesados": len(resumen),
        "total_fragmentos": len(todos_fragmentos),
        "detalle": resumen
    }
    ruta_reporte = CARPETA_EVIDENCIA / "reporte_dia1.json"
    with open(ruta_reporte, "w", encoding="utf-8") as archivo:
        json.dump(reporte, archivo,
                  ensure_ascii=False, indent=4)

    print("\nPROCESAMIENTO FINALIZADO")
    print(f"Documentos procesados: {len(resumen)}")
    print(f"Total de fragmentos: {len(todos_fragmentos)}")
    print(f"Archivo JSON: {ruta_json}")
    print(f"Reporte: {ruta_reporte}")

if __name__ == "__main__":
    procesar_documentos()
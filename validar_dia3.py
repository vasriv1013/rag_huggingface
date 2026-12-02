import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
ARCHIVO = BASE / "evidencia" / "consultas_rag.json"

print("VALIDACION DEL DIA 3")
print("-" * 40)

if not ARCHIVO.exists():
    print("ERROR: No existen consultas RAG.")
    raise SystemExit(1)

with open(ARCHIVO, "r", encoding="utf-8") as f:
    consultas = json.load(f)

assert isinstance(consultas, list)
assert consultas, "No existen consultas."

campos = {"pregunta", "respuesta", "fuentes"}
for consulta in consultas:
    assert campos.issubset(consulta), "Faltan campos en una consulta."
    assert consulta["pregunta"].strip(), "Pregunta vacía."
    assert consulta["respuesta"].strip(), "Respuesta vacía."
    assert isinstance(consulta["fuentes"], list)
    for fuente in consulta["fuentes"]:
        assert "documento" in fuente
        assert "pagina" in fuente
        assert "texto" in fuente
        assert fuente["texto"].strip()

print(f"Consultas registradas: {len(consultas)}")
print("Estructura de respuestas: CORRECTA")
print("Metadatos de fuentes: CORRECTOS")
print("Resultado: VALIDACION CORRECTA")
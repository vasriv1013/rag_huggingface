import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
archivo = BASE / "datos" / "fragmentos.json"

if not archivo.exists():
    print("ERROR: No existe fragmentos.json")
    raise SystemExit(1)

with open(archivo, "r", encoding="utf-8") as f:
    datos = json.load(f)

print("VALIDACION DE FRAGMENTOS")
print("-" * 35)

if not datos:
    print("ERROR: El archivo no contiene fragmentos.")
    raise SystemExit(1)

campos = {"id", "documento", "pagina", "texto"}

for fragmento in datos:
    assert campos.issubset(fragmento), "Faltan campos"
    assert fragmento["texto"].strip(), "Fragmento vacio"
    assert fragmento["pagina"] >= 1, "Pagina invalida"

print(f"Fragmentos encontrados: {len(datos)}")
print(f"Primer documento: {datos[0]['documento']}")
print(f"Primera pagina: {datos[0]['pagina']}")
print(f"Caracteres del primer fragmento: {len(datos[0]['texto'])}")
print("Resultado: VALIDACION CORRECTA")
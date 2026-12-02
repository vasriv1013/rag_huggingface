import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELO = "Qwen/Qwen2.5-0.5B-Instruct"

print("Cargando tokenizador...")
tokenizador = AutoTokenizer.from_pretrained(MODELO)

print("Cargando modelo generativo...")
modelo = AutoModelForCausalLM.from_pretrained(
    MODELO,
    torch_dtype=torch.float32
)
modelo.to("cpu")
modelo.eval()

mensajes = [
    {"role": "system", "content": "Responde de forma breve y en español."},
    {"role": "user", "content": "¿Qué es la inteligencia artificial?"}
]

entradas = tokenizador.apply_chat_template(
    mensajes,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt"
)

print("\nGenerando respuesta...")
with torch.inference_mode():
    salida = modelo.generate(
        entradas,
        max_new_tokens=100,
        do_sample=False,
        pad_token_id=tokenizador.eos_token_id
    )

nuevos_tokens = salida[0][entradas.shape[1]:]
respuesta = tokenizador.decode(nuevos_tokens, skip_special_tokens=True)

print("\nRESPUESTA GENERADA")
print(respuesta)
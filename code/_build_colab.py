"""Builder del notebook Colab para reentreno rápido (2 épocas, Unsloth, T4).
Genera code/COLAB-reentreno-1.5b-unsloth.ipynb — para subir a Google Colab (runtime T4).
"""
import nbformat as nbf
from pathlib import Path
nb = nbf.v4.new_notebook(); celdas=[]
def md(s): celdas.append(nbf.v4.new_markdown_cell(s))
def py(s): celdas.append(nbf.v4.new_code_cell(s))

md(r"""# Reentreno rápido — Qwen2.5-1.5B QLoRA con Unsloth (Colab T4)

**Objetivo:** reentrenar el generador de casaciones con **2 épocas** (vs 1 del primer intento) usando **Unsloth** (~2× más rápido que el stack estándar), y evaluar con **muestreo** (temp 0,7) para eliminar la repetición genérica de la decodificación *greedy*.

**Antes de correr:**
1. Runtime → Cambiar tipo de entorno de ejecución → **GPU T4**.
2. Sube el archivo `corte_suprema_alpaca.jsonl` (24 MB, generado por el NB01) cuando la celda 2 lo pida, **o** monta tu Google Drive y ajusta la ruta.

**Tiempo estimado:** ~10-15 min setup + ~1,5 h entrenamiento (2 épocas) en T4 gratis.

**Salida:** un `.zip` con el adaptador LoRA para descargar y usar localmente (misma estructura que `models/qwen2.5-1.5b-qlora-cs/`).
""")

md(r"""## 1. Instalar Unsloth

Solo `unsloth` (trae trl/transformers/peft/bitsandbytes compatibles). No fijar `trl` viejo.""")
py(r"""%%capture
!pip install unsloth""")

md(r"""## 2. Localizar el corpus de entrenamiento

Conectado el runtime de Colab desde el IDE, el archivo `corte_suprema_alpaca.jsonl` puede estar:
- En el workspace sincronizado por la extensión (ajusta `RUTA` a esa ubicación), o
- En Google Drive (descomenta el bloque de `drive.mount`).

La celda busca en varias rutas candidatas y avisa si no lo encuentra.""")
py(r"""import os
# ← Opción Drive (descomenta si el archivo está en tu Drive):
# from google.colab import drive; drive.mount('/content/drive')

CANDIDATAS = [
    "corte_suprema_alpaca.jsonl",
    "data/processed/corte_suprema_alpaca.jsonl",
    "/content/corte_suprema_alpaca.jsonl",
    "/content/drive/MyDrive/corte_suprema_alpaca.jsonl",
    # añade aquí la ruta del workspace montado por la extensión del IDE
]
RUTA = next((p for p in CANDIDATAS if os.path.exists(p)), None)
assert RUTA, ("No encontré corte_suprema_alpaca.jsonl. Ajusta CANDIDATAS con la ruta real "
              "del workspace montado, o monta Drive.")
print("Corpus:", RUTA, "|", round(os.path.getsize(RUTA)/1e6,1), "MB")""")

md(r"""## 3. Cargar el modelo con Unsloth (4-bit)""")
py(r"""from unsloth import FastLanguageModel
import torch
MAX_LEN = 2048
modelo, tokenizador = FastLanguageModel.from_pretrained(
    model_name = "Qwen/Qwen2.5-1.5B",
    max_seq_length = MAX_LEN,
    dtype = None,              # ← autodetecta (float16 en T4)
    load_in_4bit = True,
)
modelo = FastLanguageModel.get_peft_model(
    modelo,
    r = 16, lora_alpha = 32, lora_dropout = 0, bias = "none",
    target_modules = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    use_gradient_checkpointing = "unsloth",   # ← ahorro de VRAM optimizado de Unsloth
    random_state = 3407,
)
print("Modelo Qwen2.5-1.5B cargado con Unsloth")""")

md(r"""## 4. Preparar el dataset (formato prompt/completion)

Con `completion_only_loss=True` la pérdida solo penaliza la respuesta (enmascara el prompt).""")
py(r"""import json
from datasets import Dataset

filas = []
with open(RUTA, encoding="utf-8") as f:
    for l in f:
        r = json.loads(l)
        if r["split"] != "train":
            continue
        prompt = f"### Instrucción:\n{r['instruction']}\n\n### Entrada:\n{r['input']}\n\n### Respuesta:\n"
        filas.append({"prompt": prompt, "completion": r["output"]})
ds = Dataset.from_list(filas)
print(f"Ejemplos de entrenamiento: {len(ds):,}")
print("PROMPT:", ds[0]["prompt"][:250], "...")""")

md(r"""## 5. Entrenar (2 épocas)

Cambios respecto al primer intento (1 época en la RTX 5060):
- **2 épocas** (el loss seguía bajando en 1,45).
- **Lote 16** (la T4 tiene 16 GB, el doble que la GPU local).
- **API moderna de `trl`**: `SFTConfig` + `processing_class` + `completion_only_loss` (validada localmente; evita el error de `tokenizer=`).""")
py(r"""from trl import SFTTrainer, SFTConfig
import time

cfg = SFTConfig(
    output_dir = "outputs",
    per_device_train_batch_size = 16, gradient_accumulation_steps = 1,
    num_train_epochs = 2, learning_rate = 2e-4,
    warmup_steps = 50, lr_scheduler_type = "cosine", weight_decay = 0.01,
    max_length = MAX_LEN, packing = False, completion_only_loss = True,
    optim = "adamw_8bit", fp16 = True, bf16 = False,
    logging_steps = 25, seed = 3407, report_to = "none",
)
trainer = SFTTrainer(model = modelo, args = cfg, train_dataset = ds, processing_class = tokenizador)
t0 = time.time(); res = trainer.train()
print(f"\n✔ {res.training_loss:.3f} loss final | {(time.time()-t0)/60:.1f} min | VRAM pico {torch.cuda.max_memory_reserved()/1e9:.1f} GB")""")

md(r"""## 6. Prueba cualitativa con muestreo

A diferencia del primer intento (greedy), aquí generamos con **muestreo** (temp 0,7), lo que reduce la repetición genérica.""")
py(r"""FastLanguageModel.for_inference(modelo)
ejemplos = [
    "Pretensión: Reposición\nSala: Sala de Derecho Constitucional y Social Permanente\nTipo de recurso: Casación\nTipo de resolución: Ejecutoria Suprema",
    "Pretensión: Nulidad de Resolución Administrativa\nSala: Segunda Sala de Derecho Constitucional y Social Transitoria\nTipo de recurso: Casación\nTipo de resolución: Ejecutoria Suprema",
]
INSTR = "Eres un asistente jurídico experto en jurisprudencia de la Corte Suprema del Perú. Redacta la sumilla doctrinal de la resolución descrita, en el estilo formal de una casación."
for e in ejemplos:
    prompt = f"### Instrucción:\n{INSTR}\n\n### Entrada:\n{e}\n\n### Respuesta:\n"
    ent = tokenizador(prompt, return_tensors="pt").to("cuda")
    out = modelo.generate(**ent, max_new_tokens=180, do_sample=True, temperature=0.7,
                          top_p=0.9, repetition_penalty=1.15)
    print("="*90)
    print("ENTRADA:", e.replace(chr(10), " | "))
    print("SUMILLA:", tokenizador.decode(out[0][ent.input_ids.shape[1]:], skip_special_tokens=True).strip()[:400])""")

md(r"""## 7. Guardar el adaptador

Se guarda solo el adaptador LoRA (pocos MB). Cópialo a tu proyecto como `models/qwen2.5-1.5b-qlora-cs-v2/` y evalúalo localmente con el NB05.""")
py(r"""DESTINO = "qwen2.5-1.5b-qlora-cs-v2"
modelo.save_pretrained(DESTINO)
tokenizador.save_pretrained(DESTINO)
!zip -qr {DESTINO}.zip {DESTINO}

# ← Copia a Drive si lo montaste (recomendado con la extensión del IDE):
import os
if os.path.isdir("/content/drive/MyDrive"):
    import shutil; shutil.copy(f"{DESTINO}.zip", "/content/drive/MyDrive/")
    print(f"✔ Copiado a Drive: MyDrive/{DESTINO}.zip")
else:
    print(f"✔ Guardado en el runtime: {DESTINO}.zip  (cópialo vía el IDE o monta Drive)")""")

nb["cells"]=celdas
nb["metadata"]={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"},
                "language_info":{"name":"python"},"accelerator":"GPU","colab":{"provenance":[]}}
salida=Path(__file__).resolve().parent/"COLAB-reentreno-1.5b-unsloth.ipynb"
nbf.write(nb,salida); print("Escrito:",salida)

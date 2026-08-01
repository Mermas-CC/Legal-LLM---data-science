"""Builder del notebook Colab para entrenamiento RAG (generación anclada) con modelo pequeño.
Genera code/COLAB-reentreno-rag-unsloth.ipynb — para runtime T4 desde el IDE.
"""
import nbformat as nbf
from pathlib import Path
nb = nbf.v4.new_notebook(); celdas=[]
def md(s): celdas.append(nbf.v4.new_markdown_cell(s))
def py(s): celdas.append(nbf.v4.new_code_cell(s))

md(r"""# Entrenamiento RAG (generación anclada) — modelo pequeño con Unsloth (Colab T4)

**Objetivo:** entrenar el generador de casaciones sobre el corpus **enriquecido con contexto normativo recuperado** (RAG). A diferencia del primer intento, el `input` ya trae las normas relevantes recuperadas de las 606 K del ejecutivo/legislativo (hecho localmente en el NB06). El modelo aprende a redactar **anclado en normas reales**.

**Modelo:** por defecto **Qwen2.5-1.5B** (el más rápido). Puedes subirlo a `Qwen/Qwen2.5-3B` cambiando `MODELO` en la celda 3 si el tiempo alcanza.

**Antes de correr:**
1. Runtime → GPU **T4**.
2. Necesitas **un solo archivo** en el runtime: `corte_suprema_alpaca_rag.jsonl` (≈40 MB, generado por el NB06).

**Tiempo estimado (T4, 1 época, 1.5B, con los ajustes de la celda 5):** ~10 min setup + ~45-60 min entrenamiento.

> **Nota tras el primer intento:** una corrida de 2 épocas con `max_length=2048` daba 2 664 pasos (≈2 h 23 min) y la sesión se cayó en el paso 1 435. Esta versión reduce la longitud a 768 (los datos reales llegan a 647), agrupa por longitud, usa 1 época y **guarda checkpoints reanudables en Drive**. Si se corta, se vuelve a ejecutar la celda 5 y continúa sola.

**Salida:** adaptador LoRA `qwen-rag-cs/` (para evaluar localmente con el NB05, comparando contra el modelo sin RAG).
""")

md(r"""## 1. Instalar Unsloth

Instalamos solo `unsloth`; él trae versiones compatibles de `trl`, `transformers`, `peft` y `bitsandbytes`. **No fijar versiones viejas de `trl`** (causa el error `tokenizer` vs `processing_class`).""")
py(r"""%%capture
!pip install unsloth""")

md(r"""## 2. Montar Drive y localizar el corpus aumentado

**Recomendado montar Drive:** ahí se guardan los checkpoints, de modo que si la sesión se corta (como en el primer intento) el progreso no se pierde y el entrenamiento se reanuda.""")
py(r"""import os
try:
    from google.colab import drive
    drive.mount('/content/drive')           # ← checkpoints sobreviven a la caída de sesión
except Exception as e:
    print("Drive no montado (los checkpoints quedarán solo en el runtime):", e)

ARCHIVO = "corte_suprema_alpaca_rag_v2.jsonl"   # ← corpus corregido (NB08, prior por pretensión)
CANDIDATAS = [ARCHIVO, f"data/processed/{ARCHIVO}", f"/content/{ARCHIVO}",
              f"/content/drive/MyDrive/{ARCHIVO}"]
RUTA = next((p for p in CANDIDATAS if os.path.exists(p)), None)
assert RUTA, f"No encontré {ARCHIVO}. Ajusta CANDIDATAS o cópialo a Drive."
print("Corpus RAG:", RUTA, "|", round(os.path.getsize(RUTA)/1e6,1), "MB")""")

md(r"""## 3. Cargar el modelo (Unsloth, 4-bit)""")
py(r"""from unsloth import FastLanguageModel
import torch
MODELO = "Qwen/Qwen2.5-1.5B"     # ← cambia a "Qwen/Qwen2.5-3B" si quieres más calidad
MAX_LEN = 2048
modelo, tokenizador = FastLanguageModel.from_pretrained(
    model_name = MODELO, max_seq_length = MAX_LEN, dtype = None, load_in_4bit = True)
modelo = FastLanguageModel.get_peft_model(
    modelo, r = 16, lora_alpha = 32, lora_dropout = 0, bias = "none",
    target_modules = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    use_gradient_checkpointing = "unsloth", random_state = 3407)
print(MODELO, "cargado")""")

md(r"""## 4. Dataset en formato prompt/completion

Formato `prompt` / `completion`: con `completion_only_loss=True` la pérdida ignora el prompt y solo penaliza la respuesta. El `input` ya trae el contexto normativo recuperado.""")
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
print(f"Ejemplos train: {len(ds):,}")
print("PROMPT:", ds[0]["prompt"][:300], "...")
print("COMPLETION:", ds[0]["completion"][:150], "...")""")

md(r"""## 5. Entrenar (con checkpoints y reanudación)

Configuración pensada para **terminar dentro de una sesión de Colab**, tras la caída de conexión del primer intento (2 664 pasos a 0,31 it/s = 2 h 23 min, demasiado):

| Ajuste | Motivo |
|---|---|
| `max_length = 768` | Los datos con contexto llegan a p95 = 456 y máx. 647 tokens. Usar 2 048 desperdicia cómputo. |
| `group_by_length = True` | Agrupa ejemplos de longitud similar: mucho menos relleno por lote, entrenamiento bastante más rápido. |
| `num_train_epochs = 1` | ~1 332 pasos (≈1 h). Cabe holgado en una sesión. Sube a 2 solo si tienes Colab Pro. |
| `save_steps = 250` | Puntos de guardado frecuentes para poder reanudar. |
| `output_dir` en Drive | Los checkpoints sobreviven aunque se reinicie la máquina virtual. |

**Reanudación:** si la sesión se corta, vuelve a ejecutar esta celda tal cual. Detecta el último checkpoint y continúa desde ahí.""")
py(r"""from trl import SFTTrainer, SFTConfig
from transformers.trainer_utils import get_last_checkpoint
import os, time

# ← Guarda en Drive si está montado (sobrevive a reinicios de la VM)
SALIDA = "/content/drive/MyDrive/qwen_rag_v2_outputs" if os.path.isdir("/content/drive/MyDrive") else "outputs"
os.makedirs(SALIDA, exist_ok=True)

ARGS = dict(
    output_dir = SALIDA,
    per_device_train_batch_size = 16, gradient_accumulation_steps = 1,
    num_train_epochs = 1,                 # ← 1 época ≈ 1 h; sube a 2 si tienes Colab Pro
    learning_rate = 2e-4,
    warmup_steps = 50, lr_scheduler_type = "cosine", weight_decay = 0.01,
    max_length = 768,                     # ← datos reales: p95 456, máx 647
    packing = False, completion_only_loss = True,
    optim = "adamw_8bit", fp16 = True, bf16 = False,
    logging_steps = 25, seed = 3407, report_to = "none",
    save_strategy = "steps", save_steps = 250, save_total_limit = 2,
)

# ← El agrupado por longitud cambió de nombre entre versiones de trl/Unsloth.
#   Se detecta cuál acepta esta instalación en vez de fijar una y romper.
import inspect
acepta = set(inspect.signature(SFTConfig.__init__).parameters)
if "train_sampling_strategy" in acepta:
    ARGS["train_sampling_strategy"] = "group_by_length"
elif "group_by_length" in acepta:
    ARGS["group_by_length"] = True
else:
    print("Sin agrupado por longitud en esta versión: el entrenamiento será algo más lento.")
print("Agrupado por longitud:", ARGS.get("train_sampling_strategy") or ARGS.get("group_by_length") or "no disponible")

cfg = SFTConfig(**ARGS)
trainer = SFTTrainer(model = modelo, args = cfg, train_dataset = ds, processing_class = tokenizador)

ultimo = get_last_checkpoint(SALIDA)      # ← reanuda si hay checkpoint previo
if ultimo:
    print("Reanudando desde:", ultimo)
t0 = time.time()
res = trainer.train(resume_from_checkpoint = ultimo)
print(f"\n✔ loss {res.training_loss:.3f} | {(time.time()-t0)/60:.1f} min | VRAM {torch.cuda.max_memory_reserved()/1e9:.1f} GB")""")

md(r"""## 6. Prueba con muestreo (input con contexto recuperado)""")
py(r"""FastLanguageModel.for_inference(modelo)
INSTR = "Eres un asistente jurídico experto en jurisprudencia de la Corte Suprema del Perú. Redacta la sumilla doctrinal de la resolución descrita, en el estilo formal de una casación."
ENTRADA = ("Pretensión: Reposición\nSala: Sala de Derecho Constitucional y Social Permanente\n"
           "Tipo de recurso: Casación\nTipo de resolución: Ejecutoria Suprema\n\n"
           "Contexto normativo recuperado:\n1. Ley de Productividad y Competitividad Laboral\n"
           "2. Reglamento de la Ley de Fomento del Empleo\n3. Ley Procesal del Trabajo")
prompt = f"### Instrucción:\n{INSTR}\n\n### Entrada:\n{ENTRADA}\n\n### Respuesta:\n"
ent = tokenizador(prompt, return_tensors="pt").to("cuda")
out = modelo.generate(**ent, max_new_tokens=180, do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.15)
print(tokenizador.decode(out[0][ent.input_ids.shape[1]:], skip_special_tokens=True).strip())""")

md(r"""## 7. Guardar el adaptador""")
py(r"""DESTINO = "qwen-rag-v2-cs"
modelo.save_pretrained(DESTINO); tokenizador.save_pretrained(DESTINO)
!zip -qr {DESTINO}.zip {DESTINO}
import os
if os.path.isdir("/content/drive/MyDrive"):
    import shutil; shutil.copy(f"{DESTINO}.zip", "/content/drive/MyDrive/"); print("✔ Copiado a Drive")
else:
    print(f"✔ {DESTINO}.zip en el runtime (cópialo vía el IDE o monta Drive)")""")

nb["cells"]=celdas
nb["metadata"]={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"},
                "language_info":{"name":"python"},"accelerator":"GPU","colab":{"provenance":[]}}
p=Path(__file__).resolve().parent/"COLAB-reentreno-rag-unsloth.ipynb"; nbf.write(nb,p); print("Escrito:",p)

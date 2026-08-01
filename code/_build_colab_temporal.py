"""Builder de los tres notebooks Colab del reentreno con partición temporal — Fase 1.
Genera COLAB-temporal-{m1,m2,m3}.ipynb, idénticos salvo corpus y destino.
Ejecutar: python code/_build_colab_temporal.py
"""
import nbformat as nbf
from pathlib import Path

# ← lo único que cambia entre los tres: el corpus de entrada y el nombre del adaptador
CONFIGS = [
    {"id": "m1", "archivo": "corte_suprema_alpaca_temporal.jsonl", "destino": "qwen-temporal-cs",
     "titulo": "M1 · ajuste sin contexto",
     "que_ve": "solo los metadatos de la casación (pretensión, sala, tipo de recurso)",
     "papel": "Mide el efecto del ajuste de dominio por sí solo. Es la línea contra la que se comparan los dos modelos anclados."},
    {"id": "m2", "archivo": "corte_suprema_alpaca_rag_temporal.jsonl", "destino": "qwen-temporal-rag-cs",
     "titulo": "M2 · anclado con recuperador semántico",
     "que_ve": "los metadatos más tres sumillas normativas recuperadas por *bge-m3* ajustado al dominio legal",
     "papel": "Es el anclaje con un recuperador **desalineado**: su Hit@3 contra el gold es 0 %. Sirve para mostrar que anclar mal es peor que no anclar."},
    {"id": "m3", "archivo": "corte_suprema_alpaca_rag_v2_temporal.jsonl", "destino": "qwen-temporal-rag-v2-cs",
     "titulo": "M3 · anclado con prior de citación",
     "que_ve": "los metadatos más tres normas del prior de citación condicionado a la pretensión",
     "papel": "Es el sistema propuesto. Su prior se estimó **solo con casaciones de $t\\le2022$**, sin fuga temporal, y alcanza Hit@3 = 42,5 % sobre el test de 2024–2025."},
]

for cfg in CONFIGS:
    nb = nbf.v4.new_notebook(); celdas = []
    def md(s): celdas.append(nbf.v4.new_markdown_cell(s))
    def py(s): celdas.append(nbf.v4.new_code_cell(s))

    md(rf"""# Reentreno temporal — {cfg['titulo']}

**Partición temporal estricta.** Entrena con casaciones de $t \le 2022$ y deja 2024–2025 intactas para la prueba. Es lo que hace defendible la evaluación: sin esto, el modelo ve casaciones de 2024 durante el entrenamiento y luego se le evalúa con casaciones de 2024.

**Qué ve este modelo en la entrada:** {cfg['que_ve']}.

**Papel en el experimento.** {cfg['papel']}

**Archivo que debe estar en el runtime:** `{cfg['archivo']}`
**Salida:** adaptador LoRA `{cfg['destino']}/`

## Antes de correr
1. Runtime → GPU **T4**.
2. Copia `{cfg['archivo']}` al runtime o a tu Drive.

## Tiempo estimado
El entrenamiento temporal usa 11 420 ejemplos, no 21 304, así que son ~714 pasos a lote 16: alrededor de **35 minutos**, bastante menos que las corridas anteriores. Aun así se guardan checkpoints reanudables por si la sesión se corta.
""")

    md(r"""## 1. Instalar Unsloth

Solo `unsloth`, que trae versiones compatibles de `trl`, `transformers`, `peft` y `bitsandbytes`. Fijar una versión vieja de `trl` provoca el error de `tokenizer` frente a `processing_class`.""")
    py(r"""%%capture
!pip install unsloth""")

    md(rf"""## 2. Montar Drive y localizar el corpus

Conviene montar Drive: ahí van los checkpoints, de modo que un corte de sesión no borre el progreso.""")
    py(rf"""import os
try:
    from google.colab import drive
    drive.mount('/content/drive')           # ← los checkpoints sobreviven a un reinicio de la VM
except Exception as e:
    print("Drive no montado (los checkpoints quedarán solo en el runtime):", e)

ARCHIVO = "{cfg['archivo']}"
CANDIDATAS = [ARCHIVO, f"data/processed/{{ARCHIVO}}", f"/content/{{ARCHIVO}}",
              f"/content/drive/MyDrive/{{ARCHIVO}}"]
RUTA = next((p for p in CANDIDATAS if os.path.exists(p)), None)
assert RUTA, f"No encontré {{ARCHIVO}}. Ajusta CANDIDATAS o cópialo a Drive."
print("Corpus:", RUTA, "|", round(os.path.getsize(RUTA)/1e6,1), "MB")""")

    md(r"""## 3. Cargar el modelo (Unsloth, 4 bits)""")
    py(r"""from unsloth import FastLanguageModel
import torch
MODELO = "Qwen/Qwen2.5-1.5B"
modelo, tokenizador = FastLanguageModel.from_pretrained(
    model_name = MODELO, max_seq_length = 2048, dtype = None, load_in_4bit = True)
modelo = FastLanguageModel.get_peft_model(
    modelo, r = 16, lora_alpha = 32, lora_dropout = 0, bias = "none",
    target_modules = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    use_gradient_checkpointing = "unsloth", random_state = 3407)
print(MODELO, "cargado")""")

    md(r"""## 4. Dataset

Se toma **solo la partición de entrenamiento**, que en este corpus significa $t \le 2022$. El formato `prompt`/`completion` con `completion_only_loss=True` hace que la pérdida ignore el prompt y penalice únicamente la sumilla.""")
    py(r"""import json
from collections import Counter
from datasets import Dataset

filas, anios = [], Counter()
with open(RUTA, encoding="utf-8") as f:
    for l in f:
        r = json.loads(l)
        if r["split"] != "train":
            continue
        anios[int(r["anio"])] += 1
        prompt = f"### Instrucción:\n{r['instruction']}\n\n### Entrada:\n{r['input']}\n\n### Respuesta:\n"
        filas.append({"prompt": prompt, "completion": r["output"]})
ds = Dataset.from_list(filas)

assert max(anios) <= 2022, f"¡fuga temporal! el train contiene {max(anios)}"   # ← la comprobación que importa
print(f"Ejemplos de entrenamiento: {len(ds):,}")
print(f"Rango de años: {min(anios)}–{max(anios)}  ✔ sin casos posteriores a 2022")
print("\nPROMPT:", ds[0]["prompt"][:400], "…")""")

    md(r"""## 5. Entrenar

`max_length=768` porque los datos reales llegan a 647 tokens; reservar 2 048 desperdicia cómputo. El agrupado por longitud reduce el relleno de cada lote, y su nombre cambió entre versiones de `trl`, así que se detecta cuál acepta la instalación en vez de fijar uno y romper.

Si la sesión se corta, se vuelve a ejecutar esta celda tal cual: detecta el último checkpoint y continúa.""")
    py(rf"""from trl import SFTTrainer, SFTConfig
from transformers.trainer_utils import get_last_checkpoint
import os, time, inspect

SALIDA = ("/content/drive/MyDrive/{cfg['destino']}_outputs"
          if os.path.isdir("/content/drive/MyDrive") else "outputs_{cfg['id']}")
os.makedirs(SALIDA, exist_ok=True)

ARGS = dict(
    output_dir = SALIDA,
    per_device_train_batch_size = 16, gradient_accumulation_steps = 1,
    num_train_epochs = 1, learning_rate = 2e-4,
    warmup_steps = 50, lr_scheduler_type = "cosine", weight_decay = 0.01,
    max_length = 768, packing = False, completion_only_loss = True,
    optim = "adamw_8bit", fp16 = True, bf16 = False,
    logging_steps = 25, seed = 3407, report_to = "none",
    save_strategy = "steps", save_steps = 200, save_total_limit = 2,
)
acepta = set(inspect.signature(SFTConfig.__init__).parameters)
if "train_sampling_strategy" in acepta:
    ARGS["train_sampling_strategy"] = "group_by_length"
elif "group_by_length" in acepta:
    ARGS["group_by_length"] = True
print("Agrupado por longitud:", ARGS.get("train_sampling_strategy") or ARGS.get("group_by_length") or "no disponible")

cfg_ent = SFTConfig(**ARGS)
trainer = SFTTrainer(model = modelo, args = cfg_ent, train_dataset = ds, processing_class = tokenizador)

ultimo = get_last_checkpoint(SALIDA)
if ultimo: print("Reanudando desde:", ultimo)
t0 = time.time()
res = trainer.train(resume_from_checkpoint = ultimo)
dur = (time.time()-t0)/60
vram = torch.cuda.max_memory_reserved()/1e9
print(f"\n✔ loss {{res.training_loss:.4f}} | {{dur:.1f}} min | VRAM {{vram:.2f}} GB")

# ← El historial por paso es lo que permite dibujar la curva de convergencia. En la corrida
#   anterior no se guardó, y la figura del borrador quedó sin datos que la respaldaran.
import json as _json
historial = {{
    "modelo": "{cfg['destino']}", "corpus": ARCHIVO,
    "n_train": len(ds), "pasos": int(res.global_step),
    "loss_final": float(res.training_loss), "duracion_min": round(dur,2),
    "vram_pico_gb": round(vram,3),
    "log_history": trainer.state.log_history,      # ← pérdida cada 25 pasos
}}
with open(f"historial_{cfg['destino']}.json", "w") as f:
    _json.dump(historial, f, indent=2)
if os.path.isdir("/content/drive/MyDrive"):
    import shutil as _sh; _sh.copy(f"historial_{cfg['destino']}.json", "/content/drive/MyDrive/")
print(f"✔ historial_{cfg['destino']}.json guardado ({{len(trainer.state.log_history)}} registros) "
      f"— bájalo junto con el adaptador")""")

    md(r"""## 6. Prueba rápida""")
    py(r"""FastLanguageModel.for_inference(modelo)
ej = [json.loads(l) for l in open(RUTA, encoding="utf-8") if '"test"' in l][0]
prompt = f"### Instrucción:\n{ej['instruction']}\n\n### Entrada:\n{ej['input']}\n\n### Respuesta:\n"
ent = tokenizador(prompt, return_tensors="pt").to("cuda")
out = modelo.generate(**ent, max_new_tokens=180, do_sample=True, temperature=0.7,
                      top_p=0.9, repetition_penalty=1.15)
print("CASO DE PRUEBA (año", ej["anio"], ")\n")
print(tokenizador.decode(out[0][ent.input_ids.shape[1]:], skip_special_tokens=True).strip())""")

    md(rf"""## 7. Guardar el adaptador

Descárgalo y colócalo en `models/{cfg['destino']}/` del proyecto. El NB07 lo evalúa desde ahí.""")
    py(rf"""DESTINO = "{cfg['destino']}"
modelo.save_pretrained(DESTINO); tokenizador.save_pretrained(DESTINO)
!zip -qr {{DESTINO}}.zip {{DESTINO}}
import os, shutil
if os.path.isdir("/content/drive/MyDrive"):
    shutil.copy(f"{{DESTINO}}.zip", "/content/drive/MyDrive/"); print("✔ Copiado a Drive")
else:
    print(f"✔ {{DESTINO}}.zip en el runtime")""")

    nb["cells"] = celdas
    nb["metadata"] = {"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"},
                      "language_info":{"name":"python"},"accelerator":"GPU","colab":{"provenance":[]}}
    p = Path(__file__).resolve().parent / f"COLAB-temporal-{cfg['id']}.ipynb"
    nbf.write(nb, p); print("Escrito:", p.name)

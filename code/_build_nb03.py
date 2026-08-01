"""Builder del NB03: ajuste QLoRA de Qwen2.5-1.5B sobre casaciones (Sprint 2).
Ejecutar: python code/_build_nb03.py → escribe code/NB03-finetuning-qlora-1.5b.ipynb
"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
celdas = []
def md(src): celdas.append(nbf.v4.new_markdown_cell(src))
def py(src): celdas.append(nbf.v4.new_code_cell(src))

# ── Bloque 1 ──
md(r"""# NB03 — Ajuste QLoRA de Qwen2.5-1.5B sobre casaciones

Ajusta el generador por instrucción sobre las casaciones del *train*, con QLoRA en 4 bits, y compara la generación del modelo base contra el ajustado.

**Por qué Qwen2.5-1.5B y no Llama-3.2-1B.** El plan fijaba Llama, pero es un repositorio *gated*. Qwen resultó además mejor elección metodológica: es de la misma familia que el generador grande, con idéntico *tokenizer* y arquitectura, de modo que en la frontera de Pareto la única variable es el tamaño y no la familia. Todo el stack queda abierto.

**Método.** QLoRA (Dettmers et al., 2023): el modelo base se cuantiza a 4 bits y se entrenan solo matrices de bajo rango. La configuración se alinea con Valerio et al. (2024) para que la comparación sea legítima: rango 16, alpha 32, longitud 2 048, una época.

**Produce:** adaptador en `models/qwen2.5-1.5b-qlora-cs/`, `config_entrenamiento_1.5b.json` con hiperparámetros, duración y VRAM pico, y ejemplos cualitativos.
""")

# ── Bloque 2 ──
md(r"""## 1. Importaciones, semillas y estado de la GPU""")
py(r"""import json, time, warnings, gc
from pathlib import Path
from datetime import datetime
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, set_seed
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer, SFTConfig

warnings.filterwarnings("ignore")
SEMILLA = 3407
set_seed(SEMILLA)

MODELO = "Qwen/Qwen2.5-1.5B"
RUTA_BASE = Path("..").resolve()
RUTA_PROC = RUTA_BASE / "data" / "processed"
RUTA_MODELOS = RUTA_BASE / "models"
RUTA_MODELOS.mkdir(exist_ok=True)
RUTA_ADAPTADOR = RUTA_MODELOS / "qwen2.5-1.5b-qlora-cs"

torch.cuda.reset_peak_memory_stats()
print("GPU:", torch.cuda.get_device_name(0))
print(f"VRAM libre: {torch.cuda.mem_get_info()[0]/1e9:.2f} GB de {torch.cuda.mem_get_info()[1]/1e9:.2f} GB")
""")

# ── Bloque 3 ──
md(r"""## 2. Datos: formato prompt/completion y pérdida solo en la respuesta

El corpus del Sprint 0 se reformatea a dos campos:

- **`prompt`**: la instrucción y la entrada, más el encabezado `### Respuesta:\n`.
- **`completion`**: la sumilla a generar.

Con `completion_only_loss=True`, la función de pérdida ignora los tokens del `prompt` y solo penaliza los de la `completion`. Así el modelo aprende a *generar* la sumilla, no a repetir el enunciado. Es la práctica estándar de ajuste por instrucción.""")
py(r"""def cargar(split):
    filas = []
    with open(RUTA_PROC / "corte_suprema_alpaca.jsonl", encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            if r["split"] != split:
                continue
            prompt = (f"### Instrucción:\n{r['instruction']}\n\n"
                      f"### Entrada:\n{r['input']}\n\n### Respuesta:\n")
            filas.append({"prompt": prompt, "completion": r["output"]})
    return Dataset.from_list(filas)

ds_train = cargar("train")
ds_val = cargar("val")
print(f"train: {len(ds_train):,} | val: {len(ds_val):,}")
print("\n── Ejemplo ──")
print("PROMPT:", ds_train[0]["prompt"][:160], "...")
print("COMPLETION:", ds_train[0]["completion"][:160], "...")
""")

# ── Bloque 4 ──
md(r"""## 3. Modelo base cuantizado a 4 bits (QLoRA)

`BitsAndBytesConfig` define la cuantización:

- **`nf4`** (*NormalFloat4*): tipo de dato de 4 bits óptimo para pesos con distribución normal, mejor que int4 uniforme.
- **Doble cuantización**: cuantiza también las constantes de cuantización, ahorra ~0,4 bits por parámetro.
- **`compute_dtype = bfloat16`**: los cálculos (forward/backward) se hacen en bf16, aunque los pesos se guarden en 4 bits.

`prepare_model_for_kbit_training` congela el modelo base, activa *gradient checkpointing* (recomputa activaciones en el backward para ahorrar VRAM) y prepara las capas para recibir los adaptadores.""")
py(r"""t0 = time.time()
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
tokenizador = AutoTokenizer.from_pretrained(MODELO)
if tokenizador.pad_token is None:
    tokenizador.pad_token = tokenizador.eos_token

modelo = AutoModelForCausalLM.from_pretrained(MODELO, quantization_config=bnb,
                                              device_map={"": 0}, dtype=torch.bfloat16)
modelo = prepare_model_for_kbit_training(modelo, use_gradient_checkpointing=True)
modelo.config.use_cache = False   # ← incompatible con gradient checkpointing
print(f"Modelo cargado en {time.time()-t0:.0f}s | VRAM {torch.cuda.memory_allocated()/1e9:.2f} GB")
""")

# ── Bloque 5 ──
md(r"""## 4. Configuración LoRA

LoRA (Hu et al. 2021) inserta en cada matriz objetivo `W` un par de matrices de bajo rango `A` (d×r) y `B` (r×d), y entrena solo `A` y `B`, dejando `W` congelada. Con rank `r=16` sobre un modelo de 1,5 B, los parámetros entrenables caen a menos del 1 %.

| Hiperparámetro | Valor | Justificación |
|---|---|---|
| `r` (rank) | 16 | Alineado con Valerio et al. (2024) |
| `lora_alpha` | 32 | Escala de la actualización (α/r = 2) |
| `lora_dropout` | 0.05 | Regularización estándar |
| `target_modules` | q,k,v,o + gate,up,down | Atención + MLP (adaptación completa) |""")
py(r"""lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                  target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
modelo = get_peft_model(modelo, lora)
tot = sum(p.numel() for p in modelo.parameters())
entren = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
print(f"Parámetros totales: {tot/1e6:,.0f} M | entrenables: {entren/1e6:.2f} M ({100*entren/tot:.2f} %)")
""")

# ── Bloque 6 ──
md(r"""## 5. Entrenamiento

Hiperparámetros de la corrida, limitados por los 8 GB de VRAM:

| Hiperparámetro | Valor | Justificación |
|---|---|---|
| `epocas` | 1 | Alineado con Valerio et al.; evita sobreajuste |
| `batch` efectivo | 8 (8 × 1) | El 1.5B en 4-bit deja VRAM de sobra (pico ~3,4 GB); lote físico 8 |
| `max_length` | 2 048 | Ventana confirmada suficiente en Sprint 0 |
| `learning_rate` | 2e-4 | Default QLoRA |
| `scheduler` | cosine, warmup 3 % | Estándar |
| `optim` | `paged_adamw_8bit` | Optimizador de baja huella |
| `precisión` | bf16 | Estable en Blackwell |""")
py(r"""cfg = SFTConfig(
    output_dir=str(RUTA_MODELOS / "_tmp_1.5b"),
    num_train_epochs=1,
    per_device_train_batch_size=8, gradient_accumulation_steps=1,
    max_length=2048, packing=False, completion_only_loss=True,
    learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.03,
    optim="paged_adamw_8bit", bf16=True,
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=25, save_strategy="no", report_to="none", seed=SEMILLA,
)
entrenador = SFTTrainer(model=modelo, args=cfg, train_dataset=ds_train, processing_class=tokenizador)

torch.cuda.reset_peak_memory_stats()
t_ini = time.time()
resultado = entrenador.train()
dur = time.time() - t_ini
vram_pico = torch.cuda.max_memory_allocated() / 1e9
print(f"\n✔ Entrenamiento: {dur/60:.1f} min | loss final {resultado.training_loss:.3f} | VRAM pico {vram_pico:.2f} GB")
""")

# ── Bloque 7 ──
md(r"""## 6. Guardado del adaptador y trazabilidad

Guardamos solo el adaptador LoRA (pocos MB), no el modelo completo. El `config_entrenamiento_1.5b.json` registra los hiperparámetros reales, la duración y la VRAM pico, para que la tabla del paper (T7) se genere desde datos, no a mano.""")
py(r"""modelo.save_pretrained(RUTA_ADAPTADOR)
tokenizador.save_pretrained(RUTA_ADAPTADOR)

meta = {
    "modelo_base": MODELO, "fecha": datetime.now().isoformat(timespec="seconds"),
    "n_train": len(ds_train), "epocas": 1, "batch_efectivo": 8, "max_length": 2048,
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "learning_rate": 2e-4,
    "optim": "paged_adamw_8bit", "precision": "bf16-nf4",
    "duracion_min": round(dur/60, 1), "vram_pico_gb": round(vram_pico, 2),
    "loss_final": round(resultado.training_loss, 4),
    "params_entrenables_M": round(entren/1e6, 2),
}
(RUTA_PROC / "config_entrenamiento_1.5b.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
print("✔ Adaptador en", RUTA_ADAPTADOR)
print(json.dumps(meta, indent=2, ensure_ascii=False))
""")

# ── Bloque 8 ──
md(r"""## 7. Inspección cualitativa: base vs ajustado

Comparamos la generación del modelo **base** y del **ajustado** sobre las mismas entradas del *test* (que el modelo no vio). Usamos `disable_adapter()` para alternar entre ambos con un solo modelo cargado en memoria. Lo que buscamos: mejor estilo doctrinal, uso de rama correcta (sustantivo/procesal) y citas normativas plausibles. La evaluación cuantitativa completa es del Sprint 3.""")
py(r"""import random
modelo.config.use_cache = True
modelo.eval()

# ← Muestra del test
test = []
with open(RUTA_PROC / "corte_suprema_alpaca.jsonl", encoding="utf-8") as f:
    for l in f:
        r = json.loads(l)
        if r["split"] == "test":
            test.append(r)
random.seed(SEMILLA)
muestra = random.sample(test, 3)

def generar(prompt):
    ent = tokenizador(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        sal = modelo.generate(**ent, max_new_tokens=180, do_sample=False,
                              repetition_penalty=1.2, pad_token_id=tokenizador.pad_token_id)
    return tokenizador.decode(sal[0][ent.input_ids.shape[1]:], skip_special_tokens=True).strip()

for r in muestra:
    try:
        prompt = f"### Instrucción:\n{r['instruction']}\n\n### Entrada:\n{r['input']}\n\n### Respuesta:\n"
        print("="*100)
        print("ENTRADA:", r["input"].replace("\n", " | "))
        with modelo.disable_adapter():
            base = generar(prompt)
        ajust = generar(prompt)
        print(f"\n[BASE]     {base[:280]}")
        print(f"\n[AJUSTADO] {ajust[:280]}")
        print(f"\n[REAL]     {r['output'][:280]}")
    except Exception as e:
        print("  (error al generar este ejemplo:", type(e).__name__, str(e)[:80], ")")
""")

# ── Bloque 9 ──
md(r"""## 8. Conclusiones

Este notebook valida el pipeline de ajuste QLoRA en la RTX 5060 (8 GB) con el stack de HuggingFace (bitsandbytes + peft + trl), sin Unsloth (evita romper el entorno compartido en la GPU Blackwell sm_120), y produce el adaptador del modelo pequeño.

Los ejemplos cualitativos dan una primera señal del efecto del ajuste (estilo y rama); la medición formal de forma (E1), rama (E2), alucinación (E3) y factualidad (E4) es del Sprint 3.

**Lo que sigue.**
- **NB04:** el mismo procedimiento sobre Qwen2.5-7B (descarga mayor, VRAM más ajustada).
- **Sprint 3 (NB05, NB06):** evaluación con este adaptador y el de 7B, más el baseline peruano KUNTUR Gemma-2B.
""")

nb["cells"] = celdas
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
salida = Path(__file__).resolve().parent / "NB03-finetuning-qlora-1.5b.ipynb"
nbf.write(nb, salida)
print("Escrito:", salida)

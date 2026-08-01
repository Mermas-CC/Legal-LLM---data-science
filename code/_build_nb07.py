"""Builder del NB07: evaluación comparativa de generación anclada — Sprints 4 y 5.
Seis condiciones: base, ajustado, anclado con recuperador semántico (±contexto) y
anclado con prior de citación (±contexto).
Ejecutar: python code/_build_nb07.py → escribe code/NB07-evaluacion-comparativa-rag.ipynb
"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
celdas = []
def md(src): celdas.append(nbf.v4.new_markdown_cell(src))
def py(src): celdas.append(nbf.v4.new_code_cell(src))

# ── Bloque 1 ──
md(r"""# NB07 — ¿Sirve anclar la generación en normas recuperadas?

Experimento central del artículo. Compara seis condiciones sobre los mismos casos y separa dos cosas que la literatura suele confundir: si conviene anclar la generación, y si el recuperador que provee ese anclaje está haciendo bien su trabajo.

| Condición | Modelo | Entrada |
|---|---|---|
| **M0** | Qwen2.5-1.5B sin ajustar | metadatos |
| **M1** | + QLoRA sobre casaciones (NB03) | metadatos |
| **M2 / M2⁻** | + QLoRA con contexto **semántico** (NB06) | con y sin bloque de contexto |
| **M3 / M3⁻** | + QLoRA con contexto del **prior de citación** (NB08) | con y sin bloque de contexto |

Los pares con menos (⁻) son los que sostienen el argumento. Sin ellos, cualquier diferencia podría venir de haber entrenado una segunda vez y no del anclaje; evaluando el mismo modelo con y sin el bloque, la diferencia queda aislada. Las seis condiciones corren sobre exactamente los mismos casos del *test*.

**Por qué hay dos anclajes.** El primero falló: M2 empeoró la atribución, y el NB08 halló la causa en un recuperador semántico con Hit@3 de 0 % contra el *gold*, de modo que el modelo aprendió a citar normas que nunca eran las del caso. M3 lo sustituye por un prior condicionado a la pretensión y comprueba si la mejora del contexto llega hasta el generador.

**Entradas:** adaptadores `qwen2.5-1.5b-qlora-cs`, `qwen-rag-cs` y `qwen-rag-v2-cs` · `corte_suprema_alpaca_rag{,_v2}.jsonl` · `nb05_generaciones.jsonl` · `gold_citas_verificado.jsonl` y `verificacion_citas.py`.
""")

# ── Bloque 2 ──
md(r"""## 1. Los tres adaptadores sobre un solo modelo base

Los tres adaptadores LoRA son de rango 16 y tocan los mismos módulos, así que se acoplan al mismo modelo base cuantizado y se alterna entre ellos con `set_adapter()`. En memoria hay un solo juego de pesos de 1,5 B; cada adaptador añade unas decenas de MB. Con `disable_adapter()` se recupera además el modelo sin ajustar.

Los adaptadores M2 y M3 se entrenaron en Colab sobre la variante pre-cuantizada de Unsloth (`unsloth/qwen2.5-1.5b-unsloth-bnb-4bit`). Son los mismos pesos de Qwen2.5-1.5B, de modo que se acoplan al base cuantizado localmente con *bitsandbytes* NF4.""")
py(r"""import json, re, time, random, warnings, pickle
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

warnings.filterwarnings("ignore")
SEMILLA = 3407; random.seed(SEMILLA); np.random.seed(SEMILLA)

# ← paleta fija: gris=base, azul=ajustado, rojo=anclaje desalineado, verde=anclaje alineado
COLOR = {"M0":"#8d8d8d", "M1":"#2a4d69", "M2":"#c0392b", "M2m":"#e8a99f",
         "M3":"#2e8b57", "M3m":"#a8d5ba"}
ETIQ  = {"M0":"M0 base", "M1":"M1 ajustado",
         "M2":"M2 anclado · semántico", "M2m":"M2⁻ sin contexto",
         "M3":"M3 anclado · prior", "M3m":"M3⁻ sin contexto"}
ORDEN = ["M0","M1","M2m","M2","M3m","M3"]
ESTADO_COLOR = {"VIGENTE":"#4a9d5b","MODIFICADA":"#e8a33d","DEROGADA":"#c0392b",
                "SUSTITUIDA":"#8e44ad","NO_RESUELTA":"#95a5a6"}
plt.rcParams.update({"figure.dpi":120,"savefig.dpi":200,"savefig.bbox":"tight","font.size":11,
    "axes.titlesize":13,"axes.titleweight":"bold","axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":True,"grid.alpha":0.25})

RUTA_BASE = Path("..").resolve(); RUTA_PROC = RUTA_BASE/"data"/"processed"; RUTA_FIG = RUTA_BASE/"figures"
MODELO     = "Qwen/Qwen2.5-1.5B"
ADAPT_FT   = RUTA_BASE/"models"/"qwen2.5-1.5b-qlora-cs"   # ← M1
ADAPT_RAG  = RUTA_BASE/"models"/"qwen-rag-cs"             # ← M2, recuperador semántico
ADAPT_RAG2 = RUTA_BASE/"models"/"qwen-rag-v2-cs"          # ← M3, prior de citación

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
tok = AutoTokenizer.from_pretrained(MODELO)
if tok.pad_token is None: tok.pad_token = tok.eos_token
tok.padding_side = "left"       # ← imprescindible para generar por lotes con decoder-only

base = AutoModelForCausalLM.from_pretrained(MODELO, quantization_config=bnb,
                                            device_map={"":0}, dtype=torch.bfloat16)
modelo = PeftModel.from_pretrained(base, ADAPT_FT, adapter_name="ft")
modelo.load_adapter(str(ADAPT_RAG),  adapter_name="rag")
modelo.load_adapter(str(ADAPT_RAG2), adapter_name="rag2")
modelo.eval()
print("Adaptadores acoplados:", list(modelo.peft_config.keys()))
print(f"VRAM ocupada: {torch.cuda.memory_allocated()/1e9:.2f} GB")
""")

# ── Bloque 3 ──
md(r"""### 1.1 Cómo se entrenó cada uno

Los tres comparten la configuración LoRA. Difieren en los datos y en el presupuesto de cómputo, y conviene tenerlo a la vista para no atribuir al anclaje lo que venga de otra parte. M2 y M3 comparten hiperparámetros exactos y solo difieren en el recuperador que armó su contexto: esa es la comparación limpia entre recuperadores.""")
py(r"""cfg_cmp = pd.DataFrame({
    "M1 · ajustado (local)": {
        "Contexto en la entrada": "ninguno",
        "Recuperador": "—",
        "Hit@3 del contexto": "—",
        "Ejemplos": "21 304",
        "Longitud máxima": "2 048 tokens",
        "Lote efectivo": "8",
        "Hardware": "RTX 5060 8 GB",
        "Duración": "84 min",
    },
    "M2 · anclado semántico (T4)": {
        "Contexto en la entrada": "3 sumillas normativas",
        "Recuperador": "bge-m3-legal-pe sobre 462 K sumillas",
        "Hit@3 del contexto": "0,0 %",
        "Ejemplos": "21 304",
        "Longitud máxima": "768 tokens",
        "Lote efectivo": "16",
        "Hardware": "Tesla T4 16 GB",
        "Duración": "~60 min",
    },
    "M3 · anclado por prior (T4)": {
        "Contexto en la entrada": "3 normas del prior",
        "Recuperador": "prior de citación por pretensión",
        "Hit@3 del contexto": "72,7 %",
        "Ejemplos": "21 304",
        "Longitud máxima": "768 tokens",
        "Lote efectivo": "16",
        "Hardware": "Tesla T4 16 GB",
        "Duración": "~60 min",
    },
})
display(cfg_cmp)
print("Los tres: QLoRA NF4 con doble cuantización, rango 16 / alpha 32, 1 época,")
print("tasa 2e-4 con coseno, pérdida solo sobre la respuesta, semilla 3407.")
""")

# ── Bloque 4 ──
md(r"""## 2. Muestra pareada y armado de los prompts

Se reutilizan los IDs evaluados en el NB05. De cada corpus anclado se toman dos versiones de la entrada:

- `input` — metadatos más el bloque `Contexto normativo recuperado`.
- `input_original` — solo metadatos, idéntico al que vieron M0 y M1.

En ambos casos la consulta de recuperación fue la pretensión, disponible tanto en entrenamiento como en inferencia. La sumilla objetivo nunca llega al recuperador, así que no hay fuga.""")
py(r"""gen05 = pd.read_json(RUTA_PROC/"nb05_generaciones.jsonl", lines=True)
ids_eval = gen05["ID"].tolist(); set_ids = set(ids_eval)
print(f"Casos pareados heredados del NB05: {len(ids_eval)}")

def cargar_corpus(nombre):
    d = {}
    for l in open(RUTA_PROC/nombre, encoding="utf-8"):
        r = json.loads(l)
        if r["ID"] in set_ids: d[r["ID"]] = r
    faltan = [i for i in ids_eval if i not in d]
    assert not faltan, f"{len(faltan)} IDs del NB05 no están en {nombre}"
    return d

rag_v1 = cargar_corpus("corte_suprema_alpaca_rag.jsonl")      # ← contexto semántico
rag_v2 = cargar_corpus("corte_suprema_alpaca_rag_v2.jsonl")   # ← contexto del prior
print(f"Casos con contexto en ambos corpus: {len(rag_v1)} / {len(rag_v2)}")

def prompt_de(r, con_contexto=True):
    ent = r["input"] if con_contexto else r["input_original"]
    return f"### Instrucción:\n{r['instruction']}\n\n### Entrada:\n{ent}\n\n### Respuesta:\n"

i0 = ids_eval[0]
print("\n── SIN CONTEXTO (M0, M1, M2⁻, M3⁻) ──\n", rag_v1[i0]["input_original"])
print("\n── CONTEXTO SEMÁNTICO (M2) ──\n", rag_v1[i0]["input"].split("Contexto normativo recuperado:")[-1].strip()[:400])
print("\n── CONTEXTO DEL PRIOR (M3) ──\n", rag_v2[i0]["input"].split("Contexto normativo recuperado:")[-1].strip()[:400])
""")

# ── Bloque 5 ──
md(r"""## 3. Generación

M0 y M1 vienen del NB05. Faltan cuatro condiciones, y se generan de forma incremental: si el archivo de generaciones ya tiene una columna, no se vuelve a producir. Así el notebook se puede reejecutar sin pagar de nuevo la hora de GPU.

La generación va por lotes con relleno a la izquierda, que es lo correcto en un modelo *decoder-only*: con relleno a la derecha la generación arrancaría después de los tokens de relleno y saldría basura. Decodificación *greedy*, para que el resultado no dependa de una semilla de muestreo.""")
py(r"""LOTE = 8
def generar_lote(prompts, adaptador, etiqueta):
    modelo.set_adapter(adaptador)
    salidas, t0 = [], time.time()
    for i in range(0, len(prompts), LOTE):
        ent = tok(prompts[i:i+LOTE], return_tensors="pt", padding=True,
                  truncation=True, max_length=1024).to("cuda")
        with torch.no_grad():
            out = modelo.generate(**ent, max_new_tokens=160, do_sample=False,
                                  repetition_penalty=1.2, pad_token_id=tok.pad_token_id)
        largo = ent.input_ids.shape[1]
        salidas += [tok.decode(o[largo:], skip_special_tokens=True).strip() for o in out]
        if (i//LOTE) % 12 == 0:
            print(f"  {etiqueta}: {min(i+LOTE,len(prompts))}/{len(prompts)}  ({(time.time()-t0)/60:.1f} min)", flush=True)
    return salidas

RUTA_GEN = RUTA_PROC/"nb07_generaciones.jsonl"
gen = pd.read_json(RUTA_GEN, lines=True) if RUTA_GEN.exists() else gen05.copy()
gen = gen.rename(columns={"gen_base":"gen_m0", "gen_ft":"gen_m1"})

PLAN = [("gen_m2",  "rag",  rag_v1, True,  "M2 semántico"),
        ("gen_m2m", "rag",  rag_v1, False, "M2⁻ sin contexto"),
        ("gen_m3",  "rag2", rag_v2, True,  "M3 prior"),
        ("gen_m3m", "rag2", rag_v2, False, "M3⁻ sin contexto")]

nuevas = False
for col, adap, corpus, con_ctx, etq in PLAN:
    if col in gen.columns and gen[col].notna().all():
        print(f"✔ {etq}: reutilizado"); continue
    print(f"Generando {etq}…")
    gen[col] = generar_lote([prompt_de(corpus[i], con_ctx) for i in ids_eval], adap, etq)
    nuevas = True
if nuevas:
    gen.to_json(RUTA_GEN, orient="records", lines=True, force_ascii=False)
    print(f"✔ Guardado {RUTA_GEN.name}")

COLS = {"M0":"gen_m0", "M1":"gen_m1", "M2":"gen_m2", "M2m":"gen_m2m",
        "M3":"gen_m3", "M3m":"gen_m3m"}
print("\nGeneraciones disponibles:"); print(gen[list(COLS.values())].notna().sum())
""")

# ── Bloque 6 ──
md(r"""### 3.1 Un vistazo al texto

Las métricas resumen pero no explican. Antes de calcular nada conviene ver qué está cambiando entre condiciones.""")
py(r"""for k in range(2):
    r = gen.iloc[k]
    print("="*104)
    print("REFERENCIA :", r["referencia"][:260], "…")
    for m in ORDEN:
        print(f"\n{ETIQ[m]:>26} : {str(r[COLS[m]])[:260]} …")
    print()
""")

# ── Bloque 7 ──
md(r"""## 4. E1 — Calidad de la forma

Qué capta cada métrica:

- **ROUGE-1 / ROUGE-2 / ROUGE-L** — solapamiento de unigramas, bigramas y subsecuencia común más larga con la sumilla real. Son léxicas: premian usar las mismas palabras. ROUGE-2 es la más exigente porque pide pares consecutivos.
- **BLEU** — precisión de n-gramas con penalización por brevedad. Muy sensible al registro exacto.
- **Similitud semántica** — coseno entre *embeddings* de la generación y la referencia. Tolera el parafraseo, así que corrige la ceguera de ROUGE y BLEU ante sinónimos.

Ninguna de las cinco dice nada sobre si las normas citadas son correctas. Para eso está la sección 5.""")
py(r"""from rouge_score import rouge_scorer
import sacrebleu
from sentence_transformers import SentenceTransformer

scorer = rouge_scorer.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=False)
emb_model = SentenceTransformer("hiiamsid/sentence_similarity_spanish_es", device="cpu")

def metricas_forma(refs, hyps):
    r1=r2=rl=0.0
    for ref, hyp in zip(refs, hyps):
        s = scorer.score(ref, hyp)
        r1 += s["rouge1"].fmeasure; r2 += s["rouge2"].fmeasure; rl += s["rougeL"].fmeasure
    n = len(refs)
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    e_ref = emb_model.encode(refs, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    e_hyp = emb_model.encode(hyps, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    return {"ROUGE-1":r1/n,"ROUGE-2":r2/n,"ROUGE-L":rl/n,"BLEU":bleu/100,
            "Sem.":float((e_ref*e_hyp).sum(1).mean())}

refs = gen["referencia"].tolist()
forma = {m: metricas_forma(refs, gen[COLS[m]].astype(str).tolist()) for m in ORDEN}
tab_forma = pd.DataFrame({ETIQ[m]: forma[m] for m in ORDEN}).round(4)
tab_forma["Δ anclaje M3"] = (tab_forma[ETIQ["M3"]] - tab_forma[ETIQ["M3m"]]).round(4)
tab_forma["Δ anclaje M2"] = (tab_forma[ETIQ["M2"]] - tab_forma[ETIQ["M2m"]]).round(4)
tab_forma.to_csv(RUTA_PROC/"nb07_e1_forma.csv")
display(tab_forma)
""")

# ── Bloque 8 ──
md(r"""### 4.1 Figura E1""")
py(r"""fig, ax = plt.subplots(figsize=(12,4.4))
met = ["ROUGE-1","ROUGE-2","ROUGE-L","BLEU","Sem."]
x = np.arange(len(met)); w = 0.14
for j, m in enumerate(ORDEN):
    vals = [forma[m][k] for k in met]; pos = x + (j-2.5)*w
    ax.bar(pos, vals, w, label=ETIQ[m], color=COLOR[m])
    for p, v in zip(pos, vals):
        ax.text(p, v+0.006, f"{v:.2f}", ha="center", fontsize=6.8)
ax.set_xticks(x); ax.set_xticklabels(met); ax.set_ylabel("puntaje")
ax.set_title("E1 · Calidad de la sumilla generada en las seis condiciones")
ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5,-0.10))
fig.savefig(RUTA_FIG/"nb07_e1_forma.png"); plt.show()
""")

# ── Bloque 9 ──
md(r"""## 5. E3 — Alucinación de citas

El núcleo del artículo. Por cada sumilla generada:

1. Se **extraen** las normas citadas del texto libre.
2. Se **resuelven** contra el grafo nacional de 598 637 normas: ¿la norma existe?
3. **Atribución**: ¿coincide con alguna del *gold* de esa resolución concreta?
4. **Vigencia**: ¿en qué estado está?

| Métrica | Qué es | Qué significa que suba |
|---|---|---|
| Cobertura de cita | generaciones con al menos una norma citada | el modelo se atreve a citar |
| Citas por generación | número medio de normas citadas | densidad normativa del texto |
| Tasa de existencia | citas resueltas en el grafo sobre citas emitidas | menos normas inventadas |
| **Precisión de atribución** | citas resueltas que están en el *gold* | **cita la norma que el caso exige** |

La atribución es la que decide. Un modelo puede llegar al 100 % de existencia citando siempre el Código Civil y no servir para nada.""")
py(r"""import sys; sys.path.insert(0, ".")
from verificacion_citas import ResolverCitas, extraer_citas_texto

RUTA_KG = KG  # ← ver code/rutas.py
G = pickle.load(open(RUTA_KG/"grafo.pickle","rb"))
corpus = pd.read_parquet(RUTA_KG/"corpus_sumillas.parquet",
                         columns=["op","numero","tipo_dispositivo","fecha_publicacion"])
resolver = ResolverCitas(G, corpus)

gold = {}
for l in open(RUTA_PROC/"gold_citas_verificado.jsonl", encoding="utf-8"):
    g = json.loads(l)
    gold[g["ID"]] = {c["op"] for c in g["citas"] if c.get("op")}
con_gold = sum(1 for i in gen["ID"] if gold.get(i))
print(f"Capa 3 lista | grafo: {G.number_of_nodes():,} nodos | casos con gold: {con_gold}/{len(gen)}")
""")

py(r"""# Analiza las citas de una columna de generaciones.
# filtrar_inexistentes=True → condición L2: la capa 3 descarta la cita que no resuelve.
def analizar(col, filtrar_inexistentes=False):
    n_citan = total = existen = 0
    atrib_hit = atrib_tot = 0
    estados = Counter()
    for _, r in gen.iterrows():
        citas = extraer_citas_texto(str(r[col]))
        if citas: n_citan += 1
        ops = set()
        for c in citas:
            op, via = resolver.resolver_op(c)
            ok = bool(op) and (op == "__CONSTITUCION__" or not str(op).startswith("__"))
            if filtrar_inexistentes and not ok:
                continue
            total += 1
            if ok:
                existen += 1
                if op == "__CONSTITUCION__":
                    estados["VIGENTE"] += 1
                else:
                    ops.add(op); estados[resolver.verificar_vigencia(op)["estado"]] += 1
        g = gold.get(r["ID"], set())
        if g and ops:
            atrib_tot += len(ops); atrib_hit += len(ops & g)
    n = len(gen)
    return {"Cobertura de cita": n_citan/n,
            "Citas por generación": total/n,
            "Tasa de existencia": existen/total if total else 0.0,
            "Precisión de atribución": atrib_hit/atrib_tot if atrib_tot else 0.0,
            "_citas": total, "_estados": estados}

cita = {m: analizar(COLS[m]) for m in ORDEN}
tab_cita = pd.DataFrame({ETIQ[m]: {k:v for k,v in cita[m].items() if not k.startswith("_")}
                         for m in ORDEN}).round(3)
tab_cita.to_csv(RUTA_PROC/"nb07_e3_citas.csv")
display(tab_cita)
print("\nCitas totales emitidas:", {ETIQ[m]: cita[m]["_citas"] for m in ORDEN})
""")

# ── Bloque 10 ──
md(r"""### 5.1 Figuras E3""")
py(r"""fig, axes = plt.subplots(1, 2, figsize=(14,4.4))
met = ["Cobertura de cita","Tasa de existencia","Precisión de atribución"]
x = np.arange(len(met)); w = 0.14
for j, m in enumerate(ORDEN):
    vals = [cita[m][k] for k in met]; pos = x + (j-2.5)*w
    axes[0].bar(pos, vals, w, label=ETIQ[m], color=COLOR[m])
    for p, v in zip(pos, vals):
        axes[0].text(p, v+0.012, f"{v:.2f}", ha="center", fontsize=6.8)
axes[0].set_xticks(x); axes[0].set_xticklabels(met, fontsize=9)
axes[0].set_ylim(0,1.14); axes[0].set_ylabel("puntaje")
axes[0].set_title("E3 · Citas normativas en las seis condiciones")
axes[0].legend(frameon=False, ncol=2, fontsize=7.5)

etiquetas = ["VIGENTE","MODIFICADA","DEROGADA","SUSTITUIDA"]
x2 = np.arange(len(etiquetas)); w2 = 0.26
for j, m in enumerate(["M1","M2","M3"]):
    vals = [cita[m]["_estados"].get(e,0) for e in etiquetas]; pos = x2 + (j-1)*w2
    axes[1].bar(pos, vals, w2, label=ETIQ[m], color=COLOR[m])
    for p, v in zip(pos, vals):
        if v: axes[1].text(p, v+0.6, str(v), ha="center", fontsize=7.5)
axes[1].set_xticks(x2); axes[1].set_xticklabels(etiquetas, fontsize=9)
axes[1].set_ylabel("nº de citas"); axes[1].legend(frameon=False, fontsize=8.5)
axes[1].set_title("E3 · Estado de vigencia de las normas citadas")
fig.savefig(RUTA_FIG/"nb07_e3_citas.png"); plt.show()
""")

# ── Bloque 11 ──
md(r"""## 6. L0 vs L2 — el precio de garantizar la existencia

Dos condiciones de anclaje sobre cada modelo ajustado:

- **L0** — el modelo genera y se cuenta todo lo que cita, tal como llegaría al usuario.
- **L2** — la capa 3 verifica cada cita contra el grafo y descarta la que no resuelve.

Por construcción L2 lleva la existencia al 100 %. Lo informativo es cuántas citas hay que descartar para llegar ahí. Cuanto mejor sea el generador, menos texto se pierde por el camino, y ese descarte es el precio que paga el usuario por la garantía.""")
py(r"""filas = []
for m in ["M1","M2m","M2","M3m","M3"]:
    l0 = analizar(COLS[m], False); l2 = analizar(COLS[m], True)
    desc = l0["_citas"] - l2["_citas"]
    filas.append({"modelo": ETIQ[m], "citas L0": l0["_citas"], "citas L2": l2["_citas"],
                  "descartadas": desc, "% descartado": desc/l0["_citas"] if l0["_citas"] else 0,
                  "existencia L0": l0["Tasa de existencia"], "existencia L2": l2["Tasa de existencia"],
                  "atribución L0": l0["Precisión de atribución"],
                  "atribución L2": l2["Precisión de atribución"]})
tab_l = pd.DataFrame(filas).set_index("modelo")
tab_l.round(3).to_csv(RUTA_PROC/"nb07_l0_l2.csv")
display(tab_l.round(3))

fig, ax = plt.subplots(figsize=(9.5,4.2))
mods = tab_l.index.tolist(); x = np.arange(len(mods)); w = 0.36
ax.bar(x-w/2, tab_l["existencia L0"], w, label="L0 (modelo solo)", color="#8d8d8d")
ax.bar(x+w/2, tab_l["existencia L2"], w, label="L2 (+ capa 3)", color="#4a9d5b")
for i in range(len(mods)):
    ax.text(i-w/2, tab_l["existencia L0"].iloc[i]+0.015, f"{tab_l['existencia L0'].iloc[i]:.0%}",
            ha="center", fontsize=8.5)
    ax.text(i+w/2, tab_l["existencia L2"].iloc[i]+0.015, "100%", ha="center", fontsize=8.5, fontweight="bold")
    ax.text(i, 0.04, f"−{int(tab_l['descartadas'].iloc[i])}", ha="center", fontsize=8.5, color="#c0392b")
ax.set_xticks(x); ax.set_xticklabels(mods, fontsize=8.5); ax.set_ylim(0,1.15)
ax.set_ylabel("tasa de existencia"); ax.legend(frameon=False)
ax.set_title("L0 vs L2 · la verificación garantiza existencia; abajo, las citas descartadas")
fig.savefig(RUTA_FIG/"nb07_l0_l2.png"); plt.show()
""")

# ── Bloque 12 ──
md(r"""## 7. ¿Sobreviven las diferencias al azar?

Con 300 casos, una diferencia de una centésima en ROUGE-L puede ser ruido. Dos pruebas apropiadas para muestras pareadas:

- ***Bootstrap* pareado** sobre ROUGE-L, 10 000 remuestreos. Se remuestrean los casos con reemplazo y se mira el intervalo de la diferencia media. No supone normalidad.
- **McNemar** sobre la cobertura de cita, que es la prueba correcta para una proporción pareada: cuenta solo los casos en que las dos condiciones discrepan.

El resultado se declara tal como salga, también si es no significativo.""")
py(r"""from scipy import stats

def rougeL_por_caso(col):
    return np.array([scorer.score(ref, str(hyp))["rougeL"].fmeasure
                     for ref, hyp in zip(gen["referencia"], gen[col])])
rl = {m: rougeL_por_caso(COLS[m]) for m in ORDEN}

def bootstrap_pareado(a, b, n=10000, semilla=SEMILLA):
    rng = np.random.default_rng(semilla); d = a - b; m = len(d)
    reps = np.array([d[rng.integers(0, m, m)].mean() for _ in range(n)])
    return d.mean(), np.percentile(reps, 2.5), np.percentile(reps, 97.5)

COMPARA = [("M1","M0","efecto del ajuste de dominio"),
           ("M2","M2m","anclaje con recuperador desalineado"),
           ("M3","M3m","anclaje con recuperador alineado"),
           ("M3","M2","efecto de corregir el recuperador"),
           ("M3","M1","sistema anclado vs ajuste solo")]
filas = []
for a, b, etq in COMPARA:
    dif, lo, hi = bootstrap_pareado(rl[a], rl[b])
    ca = np.array([len(extraer_citas_texto(str(t)))>0 for t in gen[COLS[a]]])
    cb = np.array([len(extraer_citas_texto(str(t)))>0 for t in gen[COLS[b]]])
    b01, b10 = int((~ca & cb).sum()), int((ca & ~cb).sum())
    p_mc = stats.binomtest(b10, b01+b10, 0.5).pvalue if (b01+b10) else 1.0
    filas.append({"comparación": f"{ETIQ[a]} − {ETIQ[b]}", "lectura": etq,
                  "Δ ROUGE-L": round(dif,4), "IC 95 %": f"[{lo:+.4f}, {hi:+.4f}]",
                  "significativo": "sí" if lo*hi > 0 else "no",
                  "McNemar cobertura p": f"{p_mc:.2e}" if p_mc < 0.001 else round(p_mc,4)})
tab_sig = pd.DataFrame(filas)
tab_sig.to_csv(RUTA_PROC/"nb07_significancia.csv", index=False)
display(tab_sig)
""")

# ── Bloque 13 ──
md(r"""## 8. Tabla de síntesis para el artículo

Una sola tabla con forma, factualidad y anclaje por condición. Es la que va al paper.""")
py(r"""sintesis = pd.DataFrame({
    ETIQ[m]: {
        "ROUGE-L": round(forma[m]["ROUGE-L"], 3),
        "BLEU": round(forma[m]["BLEU"], 3),
        "Similitud semántica": round(forma[m]["Sem."], 3),
        "Cobertura de cita": round(cita[m]["Cobertura de cita"], 3),
        "Tasa de existencia (L0)": round(cita[m]["Tasa de existencia"], 3),
        "Precisión de atribución": round(cita[m]["Precisión de atribución"], 3),
        "Citas emitidas": cita[m]["_citas"],
    } for m in ORDEN
})
sintesis.to_csv(RUTA_PROC/"nb07_sintesis.csv")
display(sintesis)

# ← figura resumen: el eje que decide (atribución) frente al que engaña (existencia)
fig, ax = plt.subplots(figsize=(8.5,5.2))
for m in ORDEN:
    ax.scatter(cita[m]["Tasa de existencia"], cita[m]["Precisión de atribución"],
               s=90 + cita[m]["_citas"], color=COLOR[m], edgecolor="white", linewidth=1.5, zorder=3)
    ax.annotate(ETIQ[m], (cita[m]["Tasa de existencia"], cita[m]["Precisión de atribución"]),
                textcoords="offset points", xytext=(0,14), ha="center", fontsize=8.5)
ax.set_xlabel("Tasa de existencia (¿la norma existe?)")
ax.set_ylabel("Precisión de atribución (¿es la del caso?)")
ax.set_xlim(0.78, 1.05); ax.set_ylim(-0.06, 0.62)
ax.set_title("Existencia y atribución no van de la mano\n(el tamaño del punto crece con las citas emitidas)",
             fontsize=12)
fig.savefig(RUTA_FIG/"nb07_existencia_vs_atribucion.png"); plt.show()
""")

# ── Bloque 14 ──
md(r"""## 9. Cómo leer esto

Las cifras responden cuatro preguntas distintas y conviene no mezclarlas:

1. **¿Sirve el ajuste de dominio?** M1 frente a M0.
2. **¿Sirve anclar?** M2 frente a M2⁻ y M3 frente a M3⁻. Son las únicas comparaciones limpias: mismos pesos, y lo único que cambia es el bloque de contexto.
3. **¿Cuánto importa el recuperador?** M3 frente a M2. Mismo cómputo y mismo tamaño de contexto; lo distinto es de dónde salieron las normas.
4. **¿Sirve verificar?** L0 frente a L2. La existencia queda garantizada y el costo son las citas descartadas.

**Advertencia.** M2 y M3 frente a M1 mezclan el anclaje con un segundo entrenamiento de hiperparámetros distintos, así que se reportan como diferencia de sistema y no como efecto causal. M3 frente a M2 sí es causal respecto del recuperador.

**Límites declarados.** Subconjunto del *test*, del que solo una parte tiene citas de referencia para medir atribución. Un solo modelo base, decodificación voraz y contexto de tres normas. Escalar a 7 B, barrer el tamaño del contexto y añadir juicio humano con acuerdo entre anotadores queda para la versión extendida.
""")

nb["cells"] = celdas
nb["metadata"] = {"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"},
                  "language_info":{"name":"python"}}
salida = Path(__file__).resolve().parent / "NB07-evaluacion-comparativa-rag.ipynb"
nbf.write(nb, salida)
print("Escrito:", salida)

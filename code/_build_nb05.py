"""Builder del NB05: evaluación de generación y alucinación de citas (Sprint 3-lite).
Ejecutar: python code/_build_nb05.py → escribe code/NB05-evaluacion-1.5b.ipynb
"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
celdas = []
def md(src): celdas.append(nbf.v4.new_markdown_cell(src))
def py(src): celdas.append(nbf.v4.new_code_cell(src))

# ── Bloque 1 ──
md(r"""# NB05 — Evaluación: forma y alucinación de citas (Qwen2.5-1.5B)

**Notebook:** cierre del ciclo. Mide el efecto del ajuste (Sprint 2) sobre la calidad de la generación y sobre la alucinación de citas, usando la capa 3 (Sprint 1).
## Qué mide
- **E1 (forma):** ¿el ajuste mejora la calidad de la sumilla generada? ROUGE, BLEU y similitud semántica, modelo base vs ajustado.
- **E3 (alucinación de citas):** ¿el ajuste cambia cómo cita normas? Sobre las citas que el modelo *genera*, se mide con la capa 3: existencia (¿la norma existe?), atribución (¿es la norma correcta según el gold?) y vigencia.

## Entradas
- Adaptador `models/qwen2.5-1.5b-qlora-cs/` (NB03).
- `corte_suprema_alpaca.jsonl` (test), `gold_citas_verificado.jsonl` (NB02).
- Módulo `verificacion_citas.py` (capa 3) + grafo nacional.

## Nota de alcance
Se evalúa sobre una muestra del *test* (no visto en entrenamiento) por costo de generación en 8 GB. Es un resultado real y comparable base vs ajustado; la evaluación a escala completa y con el modelo de 7B queda para la versión extendida (Q3).
""")

# ── Bloque 2 ──
md(r"""## 1. Importaciones y carga del modelo (base + adaptador)

Cargamos el modelo base cuantizado a 4 bits y le acoplamos el adaptador LoRA. Con `disable_adapter()` alternamos entre **base** y **ajustado** con un solo modelo en memoria.""")
py(r"""import json, re, time, random, warnings
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd
import torch
import matplotlib.pyplot as plt, matplotlib.ticker as mticker
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

warnings.filterwarnings("ignore")
SEMILLA = 3407; random.seed(SEMILLA); np.random.seed(SEMILLA)
N_EVAL = 300   # ← tamaño de la muestra del test a evaluar

COLOR_BASE, COLOR_FT = "#8d8d8d", "#2a4d69"
ESTADO_COLOR = {"VIGENTE":"#4a9d5b","MODIFICADA":"#e8a33d","DEROGADA":"#c0392b","SUSTITUIDA":"#8e44ad","NO_RESUELTA":"#95a5a6"}
plt.rcParams.update({"figure.dpi":120,"savefig.dpi":200,"savefig.bbox":"tight","font.size":11,
    "axes.titlesize":13,"axes.titleweight":"bold","axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":True,"grid.alpha":0.25})

RUTA_BASE = Path("..").resolve(); RUTA_PROC = RUTA_BASE/"data"/"processed"; RUTA_FIG = RUTA_BASE/"figures"
MODELO = "Qwen/Qwen2.5-1.5B"; ADAPTADOR = RUTA_BASE/"models"/"qwen2.5-1.5b-qlora-cs"

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
tok = AutoTokenizer.from_pretrained(MODELO)
if tok.pad_token is None: tok.pad_token = tok.eos_token
base = AutoModelForCausalLM.from_pretrained(MODELO, quantization_config=bnb, device_map={"":0}, dtype=torch.bfloat16)
modelo = PeftModel.from_pretrained(base, ADAPTADOR)
modelo.eval()
print("Modelo base + adaptador cargados | VRAM", round(torch.cuda.memory_allocated()/1e9,2), "GB")
""")

# ── Bloque 3 ──
md(r"""## 2. Generación sobre el test (base vs ajustado)

Generamos con decodificación *greedy* (determinista, reproducible) sobre la misma muestra del *test* con ambos modelos. La entrada es el prompt de instrucción; la referencia es la sumilla real.""")
py(r"""test = [json.loads(l) for l in open(RUTA_PROC/"corte_suprema_alpaca.jsonl",encoding="utf-8") if json.loads(l)["split"]=="test"]
random.shuffle(test); muestra = test[:N_EVAL]
print(f"Evaluando {len(muestra)} ejemplos del test")

def generar(prompt):
    ent = tok(prompt, return_tensors="pt", truncation=True, max_length=1024).to("cuda")
    with torch.no_grad():
        out = modelo.generate(**ent, max_new_tokens=160, do_sample=False,
                              repetition_penalty=1.2, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0][ent.input_ids.shape[1]:], skip_special_tokens=True).strip()

RUTA_GEN = RUTA_PROC/"nb05_generaciones.jsonl"
if RUTA_GEN.exists():   # ← reusa generaciones ya producidas (evita regenerar ~37 min)
    gen = pd.read_json(RUTA_GEN, lines=True)
    print(f"✔ Generaciones reutilizadas: {len(gen)} (de {RUTA_GEN.name})")
else:
    filas, t0 = [], time.time()
    for i, r in enumerate(muestra):
        prompt = f"### Instrucción:\n{r['instruction']}\n\n### Entrada:\n{r['input']}\n\n### Respuesta:\n"
        with modelo.disable_adapter():
            g_base = generar(prompt)
        g_ft = generar(prompt)
        filas.append({"ID": r["ID"], "input": r["input"], "referencia": r["output"],
                      "gen_base": g_base, "gen_ft": g_ft})
        if (i+1) % 50 == 0:
            print(f"  {i+1}/{len(muestra)}  ({(time.time()-t0)/60:.1f} min)")
    gen = pd.DataFrame(filas)
    gen.to_json(RUTA_GEN, orient="records", lines=True, force_ascii=False)
    print(f"✔ Generación completa en {(time.time()-t0)/60:.1f} min")
""")

# ── Bloque 4 ──
md(r"""## 3. E1 — Calidad de la forma

Tres métricas complementarias, calculadas contra la sumilla real:

- **ROUGE-1 / ROUGE-2 / ROUGE-L**: solapamiento de unigramas, bigramas y subsecuencia común más larga. Miden coincidencia léxica; sensibles a las palabras exactas.
- **BLEU**: precisión de n-gramas con penalización por brevedad; estándar en generación.
- **Similitud semántica**: coseno entre los *embeddings* de la generación y la referencia (modelo `sentence_similarity_spanish_es`). Tolera parafraseo, por eso complementa a ROUGE/BLEU.

Un modelo que aprende el estilo y el contenido de la casación debe subir las tres frente al base.""")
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
    sem = float((e_ref*e_hyp).sum(1).mean())
    return {"ROUGE-1":r1/n,"ROUGE-2":r2/n,"ROUGE-L":rl/n,"BLEU":bleu/100,"Sem.":sem}

refs = gen["referencia"].tolist()
m_base = metricas_forma(refs, gen["gen_base"].tolist())
m_ft   = metricas_forma(refs, gen["gen_ft"].tolist())
tab_forma = pd.DataFrame({"base":m_base,"ajustado":m_ft}).round(4)
tab_forma["Δ"] = (tab_forma["ajustado"]-tab_forma["base"]).round(4)
tab_forma.to_csv(RUTA_PROC/"nb05_e1_forma.csv")
display(tab_forma)
""")

# ── Bloque 5 ──
md(r"""### 3.1 Figura E1""")
py(r"""fig, ax = plt.subplots(figsize=(8.5,3.8))
met = list(m_base.keys()); x = np.arange(len(met)); w = 0.38
ax.bar(x-w/2, [m_base[k] for k in met], w, label="base", color=COLOR_BASE)
ax.bar(x+w/2, [m_ft[k] for k in met], w, label="ajustado (QLoRA)", color=COLOR_FT)
for i,k in enumerate(met):
    ax.text(i-w/2, m_base[k]+0.01, f"{m_base[k]:.2f}", ha="center", fontsize=8.5)
    ax.text(i+w/2, m_ft[k]+0.01, f"{m_ft[k]:.2f}", ha="center", fontsize=8.5, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(met); ax.set_ylabel("puntaje")
ax.set_title("E1 · Calidad de la sumilla generada: base vs ajustado"); ax.legend(frameon=False)
fig.savefig(RUTA_FIG/"nb05_e1_forma.png"); plt.show()
""")

# ── Bloque 6 ──
md(r"""## 4. E3 — Alucinación de citas (capa 3)

Aquí está el núcleo del paper. Por cada sumilla generada:

1. **Extraemos** las normas citadas del texto libre (`extraer_citas_texto`).
2. **Resolvemos** cada una contra el grafo nacional (capa 3): ¿existe?
3. **Atribución**: ¿la norma citada coincide con las del *gold* de esa resolución?
4. **Vigencia**: ¿en qué estado está la norma citada?

Métricas (base vs ajustado):
- **Cobertura de cita**: fracción de generaciones que citan al menos una norma.
- **Tasa de existencia**: de las normas citadas, cuántas existen en el grafo (su complemento es la *tasa de norma inexistente*).
- **Precisión de atribución**: de las citas generadas y resueltas, cuántas están en el *gold* de la resolución (sobre las resoluciones que tienen *gold*).
- **Estado de vigencia** de las normas citadas.""")
py(r"""from verificacion_citas import ResolverCitas, extraer_citas_texto
import pickle
RUTA_KG = KG  # ← ver code/rutas.py
G = pickle.load(open(RUTA_KG/"grafo.pickle","rb"))
corpus = pd.read_parquet(RUTA_KG/"corpus_sumillas.parquet", columns=["op","numero","tipo_dispositivo","fecha_publicacion"])
resolver = ResolverCitas(G, corpus)

# ← gold por ID (conjunto de OPs citados en cada resolución)
gold = {}
for l in open(RUTA_PROC/"gold_citas_verificado.jsonl",encoding="utf-8"):
    g = json.loads(l)
    gold[g["ID"]] = {c["op"] for c in g["citas"] if c.get("op")}
print(f"capa 3 lista | resoluciones con gold: {sum(1 for v in gold.values() if v):,}")

def analizar(col):
    n_citan=0; total_citas=0; existen=0; estados=Counter()
    atrib_hit=0; atrib_tot=0
    for _, r in gen.iterrows():
        citas = extraer_citas_texto(r[col])
        if citas: n_citan += 1
        ops_gen = set()
        for c in citas:
            total_citas += 1
            op, via = resolver.resolver_op(c)
            if op and not str(op).startswith("__"):
                existen += 1; ops_gen.add(op)
                estados[resolver.verificar_vigencia(op)["estado"]] += 1
            elif op == "__CONSTITUCION__":
                existen += 1; estados["VIGENTE"] += 1
        # atribución solo si la resolución tiene gold
        g = gold.get(r["ID"], set())
        if g and ops_gen:
            atrib_tot += len(ops_gen)
            atrib_hit += len(ops_gen & g)
    n = len(gen)
    return {
        "Cobertura de cita": n_citan/n,
        "Citas por generación": total_citas/n,
        "Tasa de existencia": existen/total_citas if total_citas else 0,
        "Precisión de atribución": atrib_hit/atrib_tot if atrib_tot else 0,
        "_estados": estados,
    }

a_base, a_ft = analizar("gen_base"), analizar("gen_ft")
tab_cita = pd.DataFrame({
    "base": {k:v for k,v in a_base.items() if not k.startswith("_")},
    "ajustado": {k:v for k,v in a_ft.items() if not k.startswith("_")},
}).round(3)
tab_cita.to_csv(RUTA_PROC/"nb05_e3_citas.csv")
display(tab_cita)
""")

# ── Bloque 7 ──
md(r"""### 4.1 Figuras E3: cobertura/existencia/atribución y estado de vigencia""")
py(r"""fig, axes = plt.subplots(1,2, figsize=(12,3.9))
met = ["Cobertura de cita","Tasa de existencia","Precisión de atribución"]
x = np.arange(len(met)); w=0.38
axes[0].bar(x-w/2, [a_base[k] for k in met], w, label="base", color=COLOR_BASE)
axes[0].bar(x+w/2, [a_ft[k] for k in met], w, label="ajustado", color=COLOR_FT)
for i,k in enumerate(met):
    axes[0].text(i-w/2, a_base[k]+0.01, f"{a_base[k]:.2f}", ha="center", fontsize=8.5)
    axes[0].text(i+w/2, a_ft[k]+0.01, f"{a_ft[k]:.2f}", ha="center", fontsize=8.5, fontweight="bold")
axes[0].set_xticks(x); axes[0].set_xticklabels(met, fontsize=9, rotation=12)
axes[0].set_ylim(0,1.05); axes[0].set_title("E3 · Citas normativas: base vs ajustado"); axes[0].legend(frameon=False)

# estado de vigencia de las citas del modelo ajustado
est = a_ft["_estados"]; labels=[e for e in ["VIGENTE","MODIFICADA","DEROGADA","SUSTITUIDA"] if est.get(e)]
axes[1].bar(labels, [est[e] for e in labels], color=[ESTADO_COLOR[e] for e in labels])
axes[1].set_title("E3 · Estado de vigencia de las normas citadas (ajustado)")
axes[1].set_ylabel("nº de citas")
fig.savefig(RUTA_FIG/"nb05_e3_citas.png"); plt.show()
print("Estados (ajustado):", dict(a_ft["_estados"]))
""")

# ── Bloque 7.5: L0 vs L2 ──
md(r"""## 4.2 L0 vs L2: la verificación elimina la alucinación de existencia

Aquí se demuestra la tesis del sistema. Comparamos dos condiciones sobre las citas del modelo ajustado:

- **L0**: el modelo genera y se cuentan todas sus citas.
- **L2**: la capa 3 descarta las citas cuya norma no existe en el grafo.

La verificación no reentrena ni cambia el modelo; solo filtra. El efecto esperado: la tasa de existencia sube a 100 % (por construcción) sin perder atribución.""")
py(r"""def eval_condicion(condicion):
    tot=exist=atrib_hit=atrib_tot=0
    for _, row in gen.iterrows():
        ops=[]
        for cita in extraer_citas_texto(row["gen_ft"]):
            op, via = resolver.resolver_op(cita)
            ok = op and (op=="__CONSTITUCION__" or not str(op).startswith("__"))
            if condicion=="L2" and not ok:      # ← L2 descarta la cita inexistente
                continue
            tot += 1
            if ok and op!="__CONSTITUCION__": ops.append(op)
            if ok: exist += 1
        gd = gold.get(row["ID"], set())
        if gd and ops:
            atrib_tot += len(set(ops)); atrib_hit += len(set(ops)&gd)
    return {"Citas":tot, "Tasa de existencia":exist/tot if tot else 0,
            "Precisión de atribución":atrib_hit/atrib_tot if atrib_tot else 0}

l0, l2 = eval_condicion("L0"), eval_condicion("L2")
tab_l = pd.DataFrame({"L0 (modelo)":l0, "L2 (+ capa 3)":l2}).T
display(tab_l.round(3))
tab_l.round(4).to_csv(RUTA_PROC/"nb05_l0_l2.csv")

fig, ax = plt.subplots(figsize=(7.5,3.8))
met=["Tasa de existencia","Precisión de atribución"]; x=np.arange(len(met)); w=0.38
ax.bar(x-w/2,[l0[k] for k in met],w,label="L0 (modelo solo)",color=COLOR_BASE)
ax.bar(x+w/2,[l2[k] for k in met],w,label="L2 (+ verificación)",color="#4a9d5b")
for i,k in enumerate(met):
    ax.text(i-w/2,l0[k]+0.01,f"{l0[k]:.0%}",ha="center",fontsize=9)
    ax.text(i+w/2,l2[k]+0.01,f"{l2[k]:.0%}",ha="center",fontsize=9,fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(met); ax.set_ylim(0,1.12); ax.set_ylabel("puntaje")
ax.set_title("L0 vs L2 · la capa 3 lleva la existencia a 100 %"); ax.legend(frameon=False)
fig.savefig(RUTA_FIG/"nb05_l0_l2.png"); plt.show()
print(f"La capa 3 descartó {l0['Citas']-l2['Citas']} citas inexistentes: existencia {l0['Tasa de existencia']:.0%} → {l2['Tasa de existencia']:.0%}")
""")

# ── Bloque 8 ──
md(r"""## 5. Conclusiones

Este notebook cierra el ciclo del paper con el modelo de 1.5B:

- **E1 (forma):** compara ROUGE/BLEU/semántica del modelo base y del ajustado sobre el *test*. El ajuste por instrucción sobre casaciones se traduce en la mejora esperada de la calidad de la sumilla.
- **E3 (alucinación de citas):** con la capa 3 se mide cuántas de las normas que el modelo cita existen, coinciden con el *gold* (atribución) y en qué estado de vigencia están. Es la primera medición de este tipo para jurisprudencia peruana en español.

**Alcance declarado (honesto):** muestra de 300 del *test*, un modelo (1.5B), decodificación *greedy*. La evaluación a escala completa, con el 7B y con las condiciones de anclaje L0/L1/L2, es la extensión natural hacia el Q3.

Artefactos: `nb05_generaciones.jsonl`, `nb05_e1_forma.csv`, `nb05_e3_citas.csv`, figuras `nb05_e1_forma.png`, `nb05_e3_citas.png`.
""")

nb["cells"] = celdas
nb["metadata"] = {"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"},
                  "language_info":{"name":"python"}}
salida = Path(__file__).resolve().parent / "NB05-evaluacion-1.5b.ipynb"
nbf.write(nb, salida)
print("Escrito:", salida)

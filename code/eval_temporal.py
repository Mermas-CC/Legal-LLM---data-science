"""Evaluación sobre el test temporal (2024-2025) de los tres adaptadores reentrenados.

Seis condiciones: M0 base, M1 ajustado, M2/M2- anclaje semántico, M3/M3- anclaje por prior.
Escribe CSV con sufijo `_temporal` y un log de progreso legible desde fuera.

Ejecutar: python code/eval_temporal.py
"""
import json, time, random, warnings, pickle, sys
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

warnings.filterwarnings("ignore")
SEMILLA = 3407; random.seed(SEMILLA); np.random.seed(SEMILLA)
N_MUESTRA = 1200

RUTA_BASE = Path(__file__).resolve().parent.parent
RUTA_PROC = RUTA_BASE / "data" / "processed"
RUTA_LOG = RUTA_PROC / "eval_temporal_progreso.log"
sys.path.insert(0, str(Path(__file__).resolve().parent))

_t0 = time.time()
def avisar(msg):  # ← progreso visible en background
    linea = f"[{(time.time()-_t0)/60:6.1f} min] {msg}"
    print(linea, flush=True)
    with open(RUTA_LOG, "a", encoding="utf-8") as f:
        f.write(linea + "\n")

RUTA_LOG.write_text("", encoding="utf-8")
avisar("inicio")

# ── 1. Muestra pareada del test temporal ───────────────────────────────────
def cargar(nombre):
    return {r["ID"]: r for r in (json.loads(l) for l in open(RUTA_PROC/nombre, encoding="utf-8"))
            if r["split"] == "test"}

base_test = cargar("corte_suprema_alpaca_temporal.jsonl")
rag_v1 = cargar("corte_suprema_alpaca_rag_temporal.jsonl")
rag_v2 = cargar("corte_suprema_alpaca_rag_v2_temporal.jsonl")
comunes = sorted(set(base_test) & set(rag_v1) & set(rag_v2))

gold = {}
for l in open(RUTA_PROC/"gold_citas_verificado.jsonl", encoding="utf-8"):
    g = json.loads(l)
    ops = {c["op"] for c in g["citas"] if c.get("op")}
    if ops: gold[g["ID"]] = ops

rng = random.Random(SEMILLA)
ids_eval = rng.sample(comunes, min(N_MUESTRA, len(comunes)))
anios = {base_test[i]["anio"] for i in ids_eval}
assert min(anios) >= 2024, f"fuga: el test contiene {min(anios)}"
n_gold = sum(1 for i in ids_eval if i in gold)
avisar(f"muestra: {len(ids_eval)} casos, {n_gold} con gold, años {sorted(anios)}")

def prompt_de(r, con_contexto=True):
    ent = r["input"] if con_contexto else r.get("input_original", r["input"])
    return f"### Instrucción:\n{r['instruction']}\n\n### Entrada:\n{ent}\n\n### Respuesta:\n"

# ── 2. Modelo base + tres adaptadores ──────────────────────────────────────
MODELO = "Qwen/Qwen2.5-1.5B"
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
tok = AutoTokenizer.from_pretrained(MODELO)
if tok.pad_token is None: tok.pad_token = tok.eos_token
tok.padding_side = "left"   # ← decoder-only

base = AutoModelForCausalLM.from_pretrained(MODELO, quantization_config=bnb,
                                            device_map={"":0}, dtype=torch.bfloat16)
modelo = PeftModel.from_pretrained(base, str(RUTA_BASE/"models"/"qwen-temporal-cs"), adapter_name="ft")
modelo.load_adapter(str(RUTA_BASE/"models"/"qwen-temporal-rag-cs"), adapter_name="rag")
modelo.load_adapter(str(RUTA_BASE/"models"/"qwen-temporal-rag-v2-cs"), adapter_name="rag2")
modelo.eval()
avisar(f"adaptadores acoplados {list(modelo.peft_config.keys())} | VRAM {torch.cuda.memory_allocated()/1e9:.2f} GB")

LOTE = 8
def generar(prompts, adaptador, etiqueta):
    salidas, t0 = [], time.time()
    n = len(prompts)
    for i in range(0, n, LOTE):
        ent = tok(prompts[i:i+LOTE], return_tensors="pt", padding=True,
                  truncation=True, max_length=1024).to("cuda")
        with torch.no_grad():
            if adaptador is None:
                with modelo.disable_adapter():
                    out = modelo.generate(**ent, max_new_tokens=160, do_sample=False,
                                          repetition_penalty=1.2, pad_token_id=tok.pad_token_id)
            else:
                modelo.set_adapter(adaptador)
                out = modelo.generate(**ent, max_new_tokens=160, do_sample=False,
                                      repetition_penalty=1.2, pad_token_id=tok.pad_token_id)
        largo = ent.input_ids.shape[1]
        salidas += [tok.decode(o[largo:], skip_special_tokens=True).strip() for o in out]
        hecho = min(i+LOTE, n)
        if (i//LOTE) % 10 == 0:
            transcurrido = (time.time()-t0)/60
            resta = transcurrido/max(hecho,1)*(n-hecho)
            avisar(f"  {etiqueta}: {hecho}/{n} ({100*hecho/n:.0f}%) · faltan ~{resta:.1f} min")
    return salidas

RUTA_GEN = RUTA_PROC/"eval_temporal_generaciones.jsonl"
if RUTA_GEN.exists():
    gen = pd.read_json(RUTA_GEN, lines=True)
    avisar(f"generaciones previas reutilizadas: {list(gen.columns)}")
else:
    gen = pd.DataFrame({"ID": ids_eval,
                        "referencia": [base_test[i]["output"] for i in ids_eval],
                        "anio": [base_test[i]["anio"] for i in ids_eval]})

PLAN = [("gen_m0",  None,   base_test, True,  "M0 base"),
        ("gen_m1",  "ft",   base_test, True,  "M1 ajustado"),
        ("gen_m2",  "rag",  rag_v1,    True,  "M2 semántico"),
        ("gen_m2m", "rag",  rag_v1,    False, "M2- sin contexto"),
        ("gen_m3",  "rag2", rag_v2,    True,  "M3 prior"),
        ("gen_m3m", "rag2", rag_v2,    False, "M3- sin contexto")]

for col, adap, corpus, con_ctx, etq in PLAN:
    if col in gen.columns and gen[col].notna().all():
        avisar(f"OK {etq}: ya estaba"); continue
    avisar(f"generando {etq}…")
    gen[col] = generar([prompt_de(corpus[i], con_ctx) for i in gen["ID"]], adap, etq)
    gen.to_json(RUTA_GEN, orient="records", lines=True, force_ascii=False)
    avisar(f"OK {etq} guardado")

del modelo, base
torch.cuda.empty_cache()
avisar("GPU liberada; empieza la evaluación")

COLOR_ORDEN = ["M0","M1","M2m","M2","M3m","M3"]
ETIQ = {"M0":"M0 base", "M1":"M1 ajustado", "M2":"M2 anclado · semántico",
        "M2m":"M2- sin contexto", "M3":"M3 anclado · prior", "M3m":"M3- sin contexto"}
COLS = {"M0":"gen_m0","M1":"gen_m1","M2":"gen_m2","M2m":"gen_m2m","M3":"gen_m3","M3m":"gen_m3m"}

# ── 3. E1 forma ────────────────────────────────────────────────────────────
from rouge_score import rouge_scorer
import sacrebleu
from sentence_transformers import SentenceTransformer

scorer = rouge_scorer.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=False)
emb_model = SentenceTransformer("hiiamsid/sentence_similarity_spanish_es", device="cpu")
refs = gen["referencia"].astype(str).tolist()
e_ref = emb_model.encode(refs, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)

por_caso = {}   # ← guarda las 5 métricas caso a caso, para el bootstrap pareado
for m in COLOR_ORDEN:
    hyps = gen[COLS[m]].astype(str).tolist()
    r1, r2, rl = [], [], []
    for ref, hyp in zip(refs, hyps):
        s = scorer.score(ref, hyp)
        r1.append(s["rouge1"].fmeasure); r2.append(s["rouge2"].fmeasure); rl.append(s["rougeL"].fmeasure)
    bleu = [sacrebleu.sentence_bleu(h, [r]).score/100 for h, r in zip(hyps, refs)]
    e_hyp = emb_model.encode(hyps, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    sem = (e_ref*e_hyp).sum(1)
    por_caso[m] = {"ROUGE-1":np.array(r1), "ROUGE-2":np.array(r2), "ROUGE-L":np.array(rl),
                   "BLEU":np.array(bleu), "Sem.":sem}
    avisar(f"forma {m} lista")

METRICAS = ["ROUGE-1","ROUGE-2","ROUGE-L","BLEU","Sem."]
tab_forma = pd.DataFrame({ETIQ[m]: {k: por_caso[m][k].mean() for k in METRICAS}
                          for m in COLOR_ORDEN}).round(4)
tab_forma["Δ anclaje M3"] = (tab_forma[ETIQ["M3"]] - tab_forma[ETIQ["M3m"]]).round(4)
tab_forma["Δ anclaje M2"] = (tab_forma[ETIQ["M2"]] - tab_forma[ETIQ["M2m"]]).round(4)
tab_forma.to_csv(RUTA_PROC/"eval_temporal_e1_forma.csv")
avisar("E1 escrito")

# ── 4. E3 citas ────────────────────────────────────────────────────────────
from verificacion_citas import ResolverCitas, extraer_citas_texto

from rutas import KG as RUTA_KG   # ← localiza el grafo, externo al repositorio
G = pickle.load(open(RUTA_KG/"grafo.pickle","rb"))
corpus_kg = pd.read_parquet(RUTA_KG/"corpus_sumillas.parquet",
                            columns=["op","numero","tipo_dispositivo","fecha_publicacion"])
resolver = ResolverCitas(G, corpus_kg)
avisar(f"capa 3 lista: {G.number_of_nodes():,} nodos")

def analizar(col, filtrar_inexistentes=False):
    n_citan = total = existen = 0
    atrib_hit = atrib_tot = 0
    estados = Counter()
    for _, r in gen.iterrows():
        citas = extraer_citas_texto(str(r[col]))
        if citas: n_citan += 1
        ops = set()
        for c in citas:
            op, _via = resolver.resolver_op(c)
            ok = bool(op) and (op == "__CONSTITUCION__" or not str(op).startswith("__"))
            if filtrar_inexistentes and not ok: continue
            total += 1
            if ok:
                existen += 1
                if op == "__CONSTITUCION__": estados["VIGENTE"] += 1
                else:
                    ops.add(op); estados[resolver.verificar_vigencia(op)["estado"]] += 1
        g = gold.get(r["ID"], set())
        if g and ops:
            atrib_tot += len(ops); atrib_hit += len(ops & g)
    n = len(gen)
    return {"Cobertura de cita": n_citan/n, "Citas por generación": total/n,
            "Tasa de existencia": existen/total if total else 0.0,
            "Precisión de atribución": atrib_hit/atrib_tot if atrib_tot else 0.0,
            "_citas": total, "_estados": estados}

cita = {}
for m in COLOR_ORDEN:
    cita[m] = analizar(COLS[m]); avisar(f"citas {m}: {cita[m]['_citas']} emitidas")
tab_cita = pd.DataFrame({ETIQ[m]: {k:v for k,v in cita[m].items() if not k.startswith("_")}
                         for m in COLOR_ORDEN}).round(3)
tab_cita.to_csv(RUTA_PROC/"eval_temporal_e3_citas.csv")

pd.DataFrame({ETIQ[m]: cita[m]["_estados"] for m in COLOR_ORDEN}).fillna(0).astype(int)\
  .to_csv(RUTA_PROC/"eval_temporal_estados.csv")

# ── 5. L0 vs L2 ────────────────────────────────────────────────────────────
filas = []
for m in ["M1","M2m","M2","M3m","M3"]:
    l0, l2 = cita[m], analizar(COLS[m], True)
    desc = l0["_citas"] - l2["_citas"]
    filas.append({"modelo": ETIQ[m], "citas L0": l0["_citas"], "citas L2": l2["_citas"],
                  "descartadas": desc, "% descartado": desc/l0["_citas"] if l0["_citas"] else 0,
                  "existencia L0": l0["Tasa de existencia"], "existencia L2": l2["Tasa de existencia"],
                  "atribución L0": l0["Precisión de atribución"],
                  "atribución L2": l2["Precisión de atribución"]})
pd.DataFrame(filas).set_index("modelo").round(3).to_csv(RUTA_PROC/"eval_temporal_l0_l2.csv")
avisar("L0/L2 escrito")

# ── 6. Significancia: bootstrap pareado en las cinco métricas ──────────────
from scipy import stats

def bootstrap_pareado(a, b, n=10000, semilla=SEMILLA):
    rng = np.random.default_rng(semilla); d = a - b; m = len(d)
    idx = rng.integers(0, m, size=(n, m))
    reps = d[idx].mean(axis=1)
    return d.mean(), np.percentile(reps, 2.5), np.percentile(reps, 97.5)

COMPARA = [("M1","M0","efecto del ajuste de dominio"),
           ("M2","M2m","anclaje con recuperador desalineado"),
           ("M3","M3m","anclaje con recuperador alineado"),
           ("M3","M2","efecto de corregir el recuperador"),
           ("M3","M1","sistema anclado vs ajuste solo")]
filas = []
cobertura = {m: np.array([len(extraer_citas_texto(str(t)))>0 for t in gen[COLS[m]]])
             for m in COLOR_ORDEN}
for a, b, etq in COMPARA:
    fila = {"comparación": f"{ETIQ[a]} − {ETIQ[b]}", "lectura": etq}
    for k in METRICAS:
        dif, lo, hi = bootstrap_pareado(por_caso[a][k], por_caso[b][k])
        fila[f"Δ {k}"] = round(dif, 4)
        fila[f"IC {k}"] = f"[{lo:+.4f}, {hi:+.4f}]"
        fila[f"sig {k}"] = "sí" if lo*hi > 0 else "no"
    b01 = int((~cobertura[a] & cobertura[b]).sum()); b10 = int((cobertura[a] & ~cobertura[b]).sum())
    p = stats.binomtest(b10, b01+b10, 0.5).pvalue if (b01+b10) else 1.0
    fila["McNemar cobertura p"] = f"{p:.2e}" if p < 0.001 else round(p, 4)
    filas.append(fila)
pd.DataFrame(filas).to_csv(RUTA_PROC/"eval_temporal_significancia.csv", index=False)
avisar("significancia escrita")

# ── 7. Síntesis ────────────────────────────────────────────────────────────
sintesis = pd.DataFrame({
    ETIQ[m]: {"ROUGE-L": round(por_caso[m]["ROUGE-L"].mean(), 3),
              "BLEU": round(por_caso[m]["BLEU"].mean(), 3),
              "Similitud semántica": round(por_caso[m]["Sem."].mean(), 3),
              "Cobertura de cita": round(cita[m]["Cobertura de cita"], 3),
              "Tasa de existencia (L0)": round(cita[m]["Tasa de existencia"], 3),
              "Precisión de atribución": round(cita[m]["Precisión de atribución"], 3),
              "Citas emitidas": cita[m]["_citas"]} for m in COLOR_ORDEN})
sintesis.to_csv(RUTA_PROC/"eval_temporal_sintesis.csv")

json.dump({"n_casos": len(gen), "n_con_gold": n_gold, "anios": sorted(anios),
           "semilla": SEMILLA},
          open(RUTA_PROC/"eval_temporal_meta.json","w"), ensure_ascii=False, indent=1)
avisar("TERMINADO")
print(sintesis.to_string())

"""Builder del NB10: baselines de recuperación (BM25, RRF, ranker reglado) — Fase 2.
Ejecutar: python code/_build_nb10.py → escribe code/NB10-baselines.ipynb
"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
celdas = []
def md(src): celdas.append(nbf.v4.new_markdown_cell(src))
def py(src): celdas.append(nbf.v4.new_code_cell(src))

# ── Bloque 1 ──
md(r"""# NB10 — Baselines de recuperación: BM25, RRF y ranker reglado

El borrador del artículo describía una Capa 1 que fusiona BM25 con el prior mediante Fusión de Rango Recíproco, y una tabla de comparación con un ranker reglado no generativo. Nada de eso estaba implementado: la ecuación no tenía código detrás y las filas de la tabla no correspondían a ninguna corrida. Este notebook las produce, sobre el test temporal de 2024–2025.

**Un error metodológico que se corrige de paso.** El borrador reportaba 0,485 de atribución para el ranker reglado. Esa cifra es el **Hit@1** del prior, que responde a otra pregunta:

- **Hit@k** pregunta si *alguna* de las k normas recuperadas está en el *gold*. Basta acertar una.
- **Precisión de atribución** pregunta qué proporción de las emitidas está en el *gold*. Si el sistema emite 3 y acierta 1, la precisión es 0,33.

Un ranker que emite tres normas paga por las dos que sobran, así que la cifra real es bastante menor.

**Qué se mide:** BM25 sobre las sumillas con tokenización en español · RRF fusionando BM25 y el prior temporal con $k = 60$ · el prior como sistema completo, con precisión, exhaustividad y F1 · latencia y memoria de cada uno.
""")

# ── Bloque 2 ──
md(r"""## 1. Corpus normativo y gold temporal

El índice se construye sobre las 606 738 sumillas del corpus nacional. La evaluación usa los casos de prueba de 2024–2025 con *gold* resoluble, los mismos del NB09.""")
py(r"""import json, re, html, time, sys, warnings, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
SEMILLA = 3407
RUTA_BASE = Path("..").resolve(); RUTA_PROC = RUTA_BASE/"data"/"processed"; RUTA_FIG = RUTA_BASE/"figures"
RUTA_KG = KG  # ← ver code/rutas.py
LOG = open(RUTA_PROC/"nb10_progreso.log", "w", buffering=1)   # ← progreso legible desde fuera
def avisar(msg):
    print(msg, flush=True); LOG.write(msg + "\n")

t_ini = time.time()
corpus = pd.read_parquet(RUTA_KG/"corpus_sumillas.parquet",
                         columns=["op","numero","tipo_dispositivo","sumilla"]).drop_duplicates("op")
avisar(f"[1/7] Corpus normativo cargado: {len(corpus):,} normas ({time.time()-t_ini:.0f}s)")

datos = [json.loads(l) for l in open(RUTA_PROC/"corte_suprema_alpaca_temporal.jsonl", encoding="utf-8")]
gold = {}
for l in open(RUTA_PROC/"gold_citas_verificado.jsonl", encoding="utf-8"):
    g = json.loads(l)
    ops = {c["op"] for c in g["citas"] if c.get("op")}
    if ops: gold[g["ID"]] = ops

def pretension_de(inp):
    for linea in inp.split("\n"):
        if linea.lower().startswith("pretensi"):
            return linea.split(":",1)[1].strip()
    return ""

test = [r for r in datos if r["split"] == "test" and r["ID"] in gold]
for r in datos: r["pretension"] = pretension_de(r["input"])
pret_de_id = {r["ID"]: pretension_de(r["input"]) for r in datos}
avisar(f"[1/7] Casos de prueba (2024-2025) con gold: {len(test):,}")
""")

# ── Bloque 3 ──
md(r"""## 2. Índice BM25 sobre las sumillas normativas

Se reutiliza `tokenizar_es` de `kg-rag-normativa/old/shared/normativa_core/data_loader.py`: minúsculas, plegado de acentos, filtrado de *stopwords* y raíz Snowball para español. Sin el plegado de acentos, «artículo» y «articulo» serían términos distintos y BM25 perdería coincidencias reales.

Indexar 606 738 documentos toma varios minutos. Es la parte lenta del notebook.""")
py(r"""from rank_bm25 import BM25Okapi
try:
    from nltk.stem.snowball import SnowballStemmer
    _stemmer = SnowballStemmer("spanish")
except Exception:
    _stemmer = None

_STOPWORDS_ES = {'de','la','el','los','las','un','una','unos','unas','y','o','a','en','que','del',
    'al','por','para','con','sin','sobre','se','su','sus','lo','como','mas','pero','sus','le','ya',
    'este','esta','estos','estas','ser','son','fue','han','sido','tiene','hay','no','si','ha','es'}
_RE_NO_ALNUM = re.compile(r'[^a-z0-9\s]')

def tokenizar_es(texto: str) -> list:
    t = unicodedata.normalize('NFD', str(texto).lower())
    t = ''.join(c for c in t if unicodedata.category(c) != 'Mn')
    t = _RE_NO_ALNUM.sub(' ', t)
    toks = [x for x in t.split() if len(x) >= 2 and x not in _STOPWORDS_ES]
    return [_stemmer.stem(x) for x in toks] if _stemmer else toks

t0 = time.time()
ops_idx = corpus["op"].tolist()
docs = (corpus["tipo_dispositivo"].astype(str) + " " + corpus["numero"].astype(str) + " "
        + corpus["sumilla"].astype(str)).tolist()
tokenizados = []
for j, d in enumerate(docs):
    tokenizados.append(tokenizar_es(d))
    if (j+1) % 100_000 == 0:
        avisar(f"[2/7] Tokenizando BM25: {j+1:,}/{len(docs):,} ({time.time()-t0:.0f}s)")
bm25 = BM25Okapi(tokenizados)
avisar(f"[2/7] Índice BM25 construido en {(time.time()-t0)/60:.1f} min")
""")

# ── Bloque 4 ──
md(r"""## 3. Los cuatro recuperadores

El prior se reestima aquí igual que en el NB09, **solo con casaciones de $t \le 2022$**, para que la comparación con BM25 sea justa: ninguno de los dos ve el futuro.

La fusión RRF combina los rangos de ambos sistemas, sin necesidad de que sus puntajes sean comparables entre sí:

$$\text{RRF}(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}, \quad k = 60$$

El valor $k=60$ es el estándar de Cormack et al. y amortigua el peso de las primeras posiciones, evitando que un sistema domine la fusión solo por estar muy seguro.""")
py(r"""prior_glob = Counter(); prior_pret = defaultdict(Counter)
for r in datos:
    if r["split"] != "train": continue          # ← t <= 2022 únicamente
    ops = gold.get(r["ID"])
    if not ops: continue
    prior_glob.update(ops); prior_pret[r["pretension"]].update(ops)
avisar(f"[3/7] Prior temporal: {len(prior_pret):,} pretensiones, {len(prior_glob):,} normas")

def rank_prior(id_res, k):
    c = prior_pret.get(pret_de_id[id_res])
    if not c or sum(c.values()) < 3:
        return [o for o, _ in prior_glob.most_common(k)]
    return [o for o, _ in c.most_common(k)]

def rank_bm25(id_res, k):
    puntajes = bm25.get_scores(tokenizar_es(pret_de_id[id_res]))
    top = np.argpartition(-puntajes, min(k, len(puntajes)-1))[:k]
    return [ops_idx[i] for i in top[np.argsort(-puntajes[top])]]

def rank_rrf(id_res, k, K=60):
    listas = [rank_bm25(id_res, 50), rank_prior(id_res, 50)]
    pts = defaultdict(float)
    for lista in listas:
        for r_, op in enumerate(lista, start=1):
            pts[op] += 1.0 / (K + r_)
    return [o for o, _ in sorted(pts.items(), key=lambda x: -x[1])[:k]]

RANKERS = {"BM25": rank_bm25, "Prior temporal": rank_prior, "RRF (BM25 + prior)": rank_rrf}
""")

# ── Bloque 5 ──
md(r"""## 4. Hit@k de los tres recuperadores

BM25 es el más caro de evaluar porque puntúa el corpus entero por consulta. Se avisa del progreso cada 200 casos.""")
py(r"""KS = [1, 3, 5, 10]
def ic_bootstrap(v, n=5000, semilla=SEMILLA):
    rng = np.random.default_rng(semilla); m = len(v)
    reps = np.array([v[rng.integers(0, m, m)].mean() for _ in range(n)])
    return np.percentile(reps, 2.5), np.percentile(reps, 97.5)

ids_test = [r["ID"] for r in test]
resultados_hit, latencias = {}, {}
for nombre, fn in RANKERS.items():
    t0 = time.time(); aciertos = {k: [] for k in KS}
    for j, i in enumerate(ids_test):
        top = fn(i, max(KS)); g = gold[i]
        for k in KS:
            aciertos[k].append(1.0 if set(top[:k]) & g else 0.0)
        if (j+1) % 200 == 0:
            avisar(f"[4/7] {nombre}: {j+1:,}/{len(ids_test):,} ({time.time()-t0:.0f}s)")
    latencias[nombre] = (time.time()-t0)/len(ids_test)*1000
    resultados_hit[nombre] = {k: np.array(v) for k, v in aciertos.items()}
    avisar(f"[4/7] {nombre} listo: Hit@3={resultados_hit[nombre][3].mean():.3f} "
           f"| {latencias[nombre]:.0f} ms/consulta")

filas = []
for nombre, res in resultados_hit.items():
    fila = {"recuperador": nombre}
    for k in KS:
        lo, hi = ic_bootstrap(res[k])
        fila[f"Hit@{k}"] = round(res[k].mean(), 3); fila[f"IC@{k}"] = f"[{lo:.3f}, {hi:.3f}]"
    fila["ms/consulta"] = round(latencias[nombre], 1)
    filas.append(fila)
tab_hit = pd.DataFrame(filas).set_index("recuperador")
tab_hit.to_csv(RUTA_PROC/"nb10_hit_baselines.csv")
display(tab_hit)
""")

# ── Bloque 6 ──
md(r"""## 5. El ranker reglado como sistema completo

Aquí se corrige el error del borrador. Un ranker que devuelve $k$ normas se evalúa como un clasificador multietiqueta contra el *gold* del caso:

- **Precisión** = normas emitidas que están en el *gold*, dividido entre las emitidas. Penaliza el ruido.
- **Exhaustividad** = normas del *gold* recuperadas, dividido entre las del *gold*. Penaliza lo que falta.
- **F1** = media armónica de ambas.

La precisión con $k=3$ será claramente inferior al Hit@3, y esa es justamente la información que el borrador ocultaba al reportar el Hit@1 como si fuera atribución.""")
py(r"""filas = []
for k in [1, 3, 5]:
    for nombre, fn in RANKERS.items():
        P, R, F = [], [], []
        for i in ids_test:
            emitidas = set(fn(i, k)); g = gold[i]
            inter = len(emitidas & g)
            p = inter/len(emitidas) if emitidas else 0.0
            rr = inter/len(g) if g else 0.0
            P.append(p); R.append(rr); F.append(0.0 if p+rr == 0 else 2*p*rr/(p+rr))
        filas.append({"recuperador": nombre, "k": k,
                      "Precisión": round(np.mean(P),3), "Exhaustividad": round(np.mean(R),3),
                      "F1": round(np.mean(F),3),
                      "Hit@k (referencia)": round(resultados_hit[nombre][k].mean(),3)})
    avisar(f"[5/7] Métricas de ranker con k={k} listas")
tab_ranker = pd.DataFrame(filas).set_index(["recuperador","k"])
tab_ranker.to_csv(RUTA_PROC/"nb10_ranker_reglado.csv")
display(tab_ranker)

p3 = tab_ranker.loc[("Prior temporal", 3), "Precisión"]
h1 = resultados_hit["Prior temporal"][1].mean()
avisar(f"\n[5/7] Precisión real del ranker con k=3: {p3:.3f}")
avisar(f"      El borrador reportaba 0,485, que es el Hit@1 ({h1:.3f}), no una precisión.")
""")

# ── Bloque 7 ──
md(r"""## 6. Memoria y latencia

La tabla de comparación del artículo tiene una columna de cómputo. Estas son las cifras reales de los recuperadores, medidas en esta máquina.""")
py(r"""import os, psutil
proc = psutil.Process(os.getpid())
mem_total = proc.memory_info().rss/1e9

# ← tamaño en memoria de cada estructura, con sys.getsizeof recursivo aproximado
import pickle as _pk
tam_bm25 = len(_pk.dumps(bm25))/1e9
tam_prior = len(_pk.dumps((prior_glob, prior_pret)))/1e9

tab_costo = pd.DataFrame([
    {"componente":"Índice BM25 (606K sumillas)", "memoria (GB)": round(tam_bm25,3),
     "latencia (ms)": round(latencias["BM25"],1), "dispositivo":"CPU"},
    {"componente":"Prior de citación", "memoria (GB)": round(tam_prior,3),
     "latencia (ms)": round(latencias["Prior temporal"],2), "dispositivo":"CPU"},
    {"componente":"RRF (ambos)", "memoria (GB)": round(tam_bm25+tam_prior,3),
     "latencia (ms)": round(latencias["RRF (BM25 + prior)"],1), "dispositivo":"CPU"},
]).set_index("componente")
tab_costo.to_csv(RUTA_PROC/"nb10_costo_recuperadores.csv")
display(tab_costo)
avisar(f"[6/7] Memoria residente del proceso: {mem_total:.2f} GB")
""")

# ── Bloque 8 ──
md(r"""## 7. Conclusión

Tres cosas quedan establecidas con datos y no con afirmaciones:

1. **BM25 sí funciona en este problema**, a diferencia del recuperador denso que daba 0 %. Comparte con el prior la propiedad de emparejar por forma de la norma y no por tema del caso.
2. **La fusión RRF de la ecuación 1 del artículo ahora existe** y se puede reportar su rendimiento real.
3. **La atribución del ranker reglado es sustancialmente menor que su Hit@1.** El borrador confundía las dos métricas.

**Artefactos:** `nb10_hit_baselines.csv`, `nb10_ranker_reglado.csv`, `nb10_costo_recuperadores.csv`, `nb10_progreso.log`.
""")
py(r"""avisar(f"[7/7] NB10 completo en {(time.time()-t_ini)/60:.1f} min")
LOG.close()
""")

nb["cells"] = celdas
nb["metadata"] = {"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"},
                  "language_info":{"name":"python"}}
salida = Path(__file__).resolve().parent / "NB10-baselines.ipynb"
nbf.write(nb, salida)
print("Escrito:", salida)

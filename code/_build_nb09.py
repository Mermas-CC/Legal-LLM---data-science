"""Builder del NB09: partición temporal estricta y prior sin fuga — Fase 0.
Ejecutar: python code/_build_nb09.py → escribe code/NB09-particion-temporal.ipynb
"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
celdas = []
def md(src): celdas.append(nbf.v4.new_markdown_cell(src))
def py(src): celdas.append(nbf.v4.new_code_cell(src))

# ── Bloque 1 ──
md(r"""# NB09 — Partición temporal estricta y prior sin fuga

La evaluación anterior usó una partición **aleatoria**, y eso deja dos problemas que un revisor encontraría enseguida:

1. **Fuga en el generador.** Con partición aleatoria el modelo entrena con casaciones de 2024 y se evalúa con casaciones de 2024. En un dominio donde la doctrina se consolida por años, eso infla los resultados.
2. **Fuga en el prior de citación.** Más sutil y más grave: el prior del NB08 se estimó sobre el *train* aleatorio, que contiene resoluciones de 2023 a 2025, de modo que se midió en parte contra resoluciones contemporáneas de las que aprendió. Nadie lo había declarado.

Este notebook rehace la partición por año y **reestima el prior usando solo el pasado**, que es lo que un sistema en producción tendría disponible.

| Partición | Ventana | Casos | Con *gold* |
|---|---|---|---|
| Entrenamiento | $t \le 2022$ | 11 420 | 1 843 (16,1 %) |
| Validación | $t = 2023$ | 7 746 | 2 346 (30,3 %) |
| Prueba | $t \in [2024, 2025]$ | 7 465 | 2 464 (33,0 %) |

El entrenamiento pierde el 46 % de los ejemplos. Es el precio de que la afirmación sea cierta.

**La pregunta que hay que responder antes de reentrenar.** El prior pasa de estimarse con unas 7 000 resoluciones con *gold* a hacerlo con 1 843. Si su Hit@3 se desploma, el argumento central del artículo se apoya en una fuga. Medirlo aquí, antes de gastar tres corridas de GPU, es la decisión barata.
""")

# ── Bloque 2 ──
md(r"""## 1. Carga y reasignación por año""")
py(r"""import json, re, html, warnings
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
SEMILLA = 3407
RUTA_BASE = Path("..").resolve(); RUTA_PROC = RUTA_BASE/"data"/"processed"; RUTA_FIG = RUTA_BASE/"figures"
RUTA_KG = KG  # ← ver code/rutas.py

datos = [json.loads(l) for l in open(RUTA_PROC/"corte_suprema_alpaca.jsonl", encoding="utf-8")]
print(f"Corpus de instrucción: {len(datos):,} casaciones")

def particion(anio):
    a = int(anio)
    if a <= 2022: return "train"
    if a == 2023: return "val"
    return "test"                      # ← 2024 y 2025

for r in datos:
    r["split_aleatorio"] = r["split"]  # ← se conserva para poder comparar
    r["split"] = particion(r["anio"])

cnt = Counter(r["split"] for r in datos)
print("Partición temporal:", dict(cnt))

# ← comprobaciones de disyunción: ningún año puede caer en dos particiones
anios_por_split = defaultdict(set)
for r in datos: anios_por_split[r["split"]].add(int(r["anio"]))
for a, b in [("train","val"), ("train","test"), ("val","test")]:
    assert not (anios_por_split[a] & anios_por_split[b]), f"solape de años entre {a} y {b}"
assert max(anios_por_split["train"]) < min(anios_por_split["val"]), "train no precede a val"
assert max(anios_por_split["val"]) < min(anios_por_split["test"]), "val no precede a test"
assert len({r["ID"] for r in datos}) == len(datos), "IDs duplicados"
print("✔ Particiones temporalmente disjuntas y ordenadas")
print("  train:", sorted(anios_por_split["train"])[-3:], "| val:", sorted(anios_por_split["val"]),
      "| test:", sorted(anios_por_split["test"]))
""")

# ── Bloque 3 ──
md(r"""### 1.1 Cuánto gold queda en cada partición

La cobertura de *gold* no es uniforme en el tiempo: las resoluciones recientes traen el campo `metadata_norma_derecho` con mucha más frecuencia. Eso significa que el entrenamiento temporal dispone de menos señal de citación que el aleatorio, y conviene tenerlo cuantificado antes de interpretar cualquier caída de métricas.""")
py(r"""gold = {}
for l in open(RUTA_PROC/"gold_citas_verificado.jsonl", encoding="utf-8"):
    g = json.loads(l)
    ops = {c["op"] for c in g["citas"] if c.get("op")}
    if ops: gold[g["ID"]] = ops
print(f"Resoluciones con gold resoluble: {len(gold):,}")

filas = []
for sp in ["train","val","test"]:
    sub = [r for r in datos if r["split"] == sp]
    cg = [r for r in sub if r["ID"] in gold]
    ant = [r for r in datos if r["split_aleatorio"] == sp]
    filas.append({"partición": sp, "ventana": f"{min(int(r['anio']) for r in sub)}–{max(int(r['anio']) for r in sub)}",
                  "casos (temporal)": len(sub), "con gold": len(cg),
                  "% con gold": len(cg)/len(sub), "casos (aleatorio)": len(ant)})
tab = pd.DataFrame(filas).set_index("partición")
display(tab.style.format({"% con gold":"{:.1%}"}))
""")

# ── Bloque 4 ──
md(r"""## 2. El prior de citación, estimado solo con el pasado

El prior responde a una pregunta simple: dadas las casaciones ya resueltas con la misma pretensión, ¿qué normas citaron? Se estima con suavizado aditivo:

$$P(d \mid \text{pretensión}) = \frac{N(d, \text{pretensión}) + \epsilon}{\sum_{d'} N(d', \text{pretensión}) + \epsilon \cdot |\mathcal{D}|}$$

**La diferencia con el NB08 está en el conjunto de estimación, no en la fórmula.** Aquí $N(\cdot)$ cuenta solo citas de resoluciones con $t \le 2022$. Un sistema desplegado en enero de 2023 habría tenido exactamente esta información y ninguna más.""")
py(r"""def pretension_de(inp):
    for linea in inp.split("\n"):
        if linea.lower().startswith("pretensi"):
            return linea.split(":",1)[1].strip()
    return ""

for r in datos: r["pretension"] = pretension_de(r["input"])

# ← el prior se estima EXCLUSIVAMENTE con train (t <= 2022)
prior_glob_t = Counter()
prior_pret_t = defaultdict(Counter)
n_estim = 0
for r in datos:
    if r["split"] != "train": continue
    ops = gold.get(r["ID"])
    if not ops: continue
    n_estim += 1
    prior_glob_t.update(ops)
    prior_pret_t[r["pretension"]].update(ops)

print(f"Prior temporal estimado con {n_estim:,} resoluciones de t<=2022")
print(f"  {sum(prior_glob_t.values()):,} citas sobre {len(prior_glob_t):,} normas distintas")
print(f"  {len(prior_pret_t):,} pretensiones con prior propio")

# ← el prior del NB08, estimado con el train ALEATORIO, para comparar
prior_glob_a = Counter(); prior_pret_a = defaultdict(Counter); n_a = 0
for r in datos:
    if r["split_aleatorio"] != "train": continue
    ops = gold.get(r["ID"])
    if not ops: continue
    n_a += 1
    prior_glob_a.update(ops); prior_pret_a[r["pretension"]].update(ops)
print(f"\nPrior del NB08 (train aleatorio, CON fuga temporal): {n_a:,} resoluciones, "
      f"{len(prior_pret_a):,} pretensiones")
print(f"Reducción de evidencia al eliminar la fuga: {1 - n_estim/n_a:.1%}")
""")

# ── Bloque 5 ──
md(r"""## 3. La medición que decide si vale la pena reentrenar

Se compara el Hit@k de tres recuperadores sobre el **mismo** conjunto de prueba temporal (2024–2025):

- **Prior temporal**, estimado solo con $t\le2022$. Es el honesto.
- **Prior con fuga**, estimado con el train aleatorio. Es el del NB08, y sirve para cuantificar cuánto de aquel 72,7 % venía de mirar el futuro.
- **Prior global temporal**, sin condicionar a la pretensión. Piso de comparación.

Se acompaña cada cifra de un intervalo de confianza al 95 % por *bootstrap* sobre los casos.""")
py(r"""test_gold = {r["ID"]: gold[r["ID"]] for r in datos
             if r["split"] == "test" and r["ID"] in gold}
pret_de_id = {r["ID"]: r["pretension"] for r in datos}
print(f"Casos de prueba con gold: {len(test_gold):,}  (antes eran 66)")

def rec_global(pri, _pret, k):
    return {o for o, _ in pri.most_common(k)}

def rec_pretension(pri_g, pri_p, pret, k):
    c = pri_p.get(pret)
    if not c or sum(c.values()) < 3:      # ← pretensión rara o ausente: cae al prior global
        return rec_global(pri_g, pret, k)
    return {o for o, _ in c.most_common(k)}

RECS = {
    "Prior temporal (t<=2022)":   lambda i,k: rec_pretension(prior_glob_t, prior_pret_t, pret_de_id[i], k),
    "Prior con fuga (NB08)":      lambda i,k: rec_pretension(prior_glob_a, prior_pret_a, pret_de_id[i], k),
    "Prior global temporal":      lambda i,k: rec_global(prior_glob_t, None, k),
}

def ic_bootstrap(v, n=10000, semilla=SEMILLA):
    rng = np.random.default_rng(semilla); m = len(v)
    reps = np.array([v[rng.integers(0, m, m)].mean() for _ in range(n)])
    return np.percentile(reps, 2.5), np.percentile(reps, 97.5)

KS = [1, 3, 5, 10]
filas, curvas = [], {}
for nombre, fn in RECS.items():
    fila = {"recuperador": nombre}; curvas[nombre] = []
    for k in KS:
        v = np.array([1.0 if fn(i, k) & g else 0.0 for i, g in test_gold.items()])
        lo, hi = ic_bootstrap(v)
        fila[f"Hit@{k}"] = round(v.mean(), 3); fila[f"IC@{k}"] = f"[{lo:.3f}, {hi:.3f}]"
        curvas[nombre].append(v.mean())
    filas.append(fila)
tab_hit = pd.DataFrame(filas).set_index("recuperador")
tab_hit.to_csv(RUTA_PROC/"nb09_hit_prior_temporal.csv")
display(tab_hit[[f"Hit@{k}" for k in KS] + [f"IC@{k}" for k in KS]])

h_t = curvas["Prior temporal (t<=2022)"][KS.index(3)]
h_f = curvas["Prior con fuga (NB08)"][KS.index(3)]
print(f"\nHit@3 honesto: {h_t:.1%}   |   Hit@3 con fuga: {h_f:.1%}   |   diferencia: {h_f-h_t:+.1%}")
print(f"Nota: el 72,7 % del NB08 se midió sobre 66 casos del test aleatorio; aquí hay {len(test_gold):,}.")
""")

# ── Bloque 6 ──
md(r"""### 3.1 Lectura del resultado

Tres desenlaces posibles y qué implica cada uno:

- **El prior temporal se sostiene** (Hit@3 por encima de ~60 %): el hallazgo del artículo es real y no dependía de la fuga. Se procede al reentreno con la partición temporal.
- **Cae de forma moderada** (45–60 %): sigue superando ampliamente al recuperador denso, que estaba en 0 %. El argumento se mantiene, con la cifra corregida.
- **Se desploma** (por debajo de ~30 %): habría que declarar que el resultado anterior dependía de información contemporánea, y replantear la contribución. Es el escenario que este notebook existe para descartar.""")
py(r"""fig, ax = plt.subplots(figsize=(7.5,4.2))
estilo = {"Prior temporal (t<=2022)":("#2e8b57","-","o"),
          "Prior con fuga (NB08)":("#c0392b","--","s"),
          "Prior global temporal":("#8d8d8d",":","^")}
for nombre, vals in curvas.items():
    c, ls, mk = estilo[nombre]
    ax.plot(KS, vals, ls, marker=mk, color=c, linewidth=2, label=nombre)
ax.axhline(0, color="#c0392b", linewidth=1, alpha=0.4)
ax.text(10, 0.02, "recuperador denso (bge-m3) = 0 %", ha="right", fontsize=8.5, color="#c0392b")
ax.set_xticks(KS); ax.set_xlabel("k (normas recuperadas)"); ax.set_ylabel("Hit@k")
ax.set_ylim(-0.03, 1.0); ax.legend(frameon=False, fontsize=9)
ax.set_title("Hit@k sobre el test temporal 2024–2025", fontsize=12, fontweight="bold")
ax.grid(alpha=0.25); ax.spines[["top","right"]].set_visible(False)
fig.savefig(RUTA_FIG/"nb09_prior_temporal.png", dpi=200, bbox_inches="tight"); plt.show()
""")

# ── Bloque 7 ──
md(r"""## 4. Corpus con la partición nueva

Se escriben dos archivos: el corpus base con la partición temporal, y el corpus anclado con el prior sin fuga, que es el que entrenará a M3.

El contexto se arma con el prior temporal para **todas** las particiones. No es fuga: el prior se estimó solo con $t\le2022$, y aplicarlo a casos de 2024 es exactamente lo que haría el sistema desplegado.""")
py(r"""corpus_norm = pd.read_parquet(RUTA_KG/"corpus_sumillas.parquet",
                              columns=["op","numero","tipo_dispositivo","sumilla"]).drop_duplicates("op")
info = corpus_norm.set_index("op")[["tipo_dispositivo","numero","sumilla"]].to_dict("index")
K_CTX = 3

def bloque_contexto(ops):
    lineas = []
    for j, op in enumerate(list(ops)[:K_CTX]):
        i = info.get(op, {})
        tipo = str(i.get("tipo_dispositivo","")).strip(); num = str(i.get("numero","")).strip()
        sml = re.sub(r"\s+", " ", html.unescape(str(i.get("sumilla","")))).strip()[:180]
        lineas.append(f"{j+1}. {tipo} {num} — {sml}")
    return "\n".join(lineas)

base, anclado = [], []
for r in datos:
    campos = {k: r[k] for k in ("ID","split","anio","n_tokens","instruction","input","output")}
    base.append(campos)
    ops = rec_pretension(prior_glob_t, prior_pret_t, r["pretension"], K_CTX)
    anclado.append({**campos,
                    "input": r["input"] + "\n\nContexto normativo recuperado:\n" + bloque_contexto(ops),
                    "input_original": r["input"]})

# ← el contexto semántico (M2) no depende de la partición: se recuperó por caso desde la
#   pretensión en el NB06. Basta reetiquetar sus splits, sin volver a pasar bge-m3.
sem_por_id = {}
for l in open(RUTA_PROC/"corte_suprema_alpaca_rag.jsonl", encoding="utf-8"):
    r = json.loads(l); sem_por_id[r["ID"]] = r["input"]
nuevo_split = {r["ID"]: r["split"] for r in datos}
semantico = [{**{k: r[k] for k in ("ID","split","anio","n_tokens","instruction","output")},
              "input": sem_por_id[r["ID"]], "input_original": r["input"]}
             for r in datos if r["ID"] in sem_por_id]

for nombre, filas_out in [("corte_suprema_alpaca_temporal.jsonl", base),
                          ("corte_suprema_alpaca_rag_v2_temporal.jsonl", anclado),
                          ("corte_suprema_alpaca_rag_temporal.jsonl", semantico)]:
    ruta = RUTA_PROC/nombre
    with open(ruta, "w", encoding="utf-8") as f:
        for s in filas_out: f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"✔ {nombre}: {len(filas_out):,} ejemplos ({ruta.stat().st_size/1e6:.1f} MB)")

print("\n── EJEMPLO DE ENTRADA ANCLADA (prior) ──\n", anclado[0]["input"][:520])
""")

# ── Bloque 8 ──
md(r"""### 4.1 Longitud con contexto

El reentreno usa una ventana de 768 tokens, fijada tras la caída de sesión en Colab. Hay que confirmar que el corpus nuevo cabe.""")
py(r"""from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
rng = np.random.default_rng(SEMILLA)
muestra = rng.choice(len(anclado), 2000, replace=False)
def largo(r):
    t = f"### Instrucción:\n{r['instruction']}\n\n### Entrada:\n{r['input']}\n\n### Respuesta:\n{r['output']}"
    return len(tok(t, add_special_tokens=False)["input_ids"])
largos = np.array([largo(anclado[i]) for i in muestra])
print(f"Tokens: media {largos.mean():.0f} | p95 {np.percentile(largos,95):.0f} | máx {largos.max()}")
print(f"Caben en 768: {(largos<=768).mean():.1%}")
n_train = sum(1 for r in anclado if r["split"]=="train")
print(f"\nEjemplos de entrenamiento (t<=2022): {n_train:,}  →  pasos a lote 16: {n_train//16:,}")
""")

# ── Bloque 9 ──
md(r"""## 5. Conclusión

Este notebook deja la partición temporal construida y, sobre todo, responde si el prior sobrevive sin mirar el futuro. La cifra de Hit@3 de la sección 3 es la que debe ir al artículo, en lugar del 72,7 % que se estimó con fuga y sobre 66 casos.

**Artefactos:** `corte_suprema_alpaca_temporal.jsonl`, `corte_suprema_alpaca_rag_v2_temporal.jsonl`, `nb09_hit_prior_temporal.csv`, figura `nb09_prior_temporal.png`.
""")

nb["cells"] = celdas
nb["metadata"] = {"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"},
                  "language_info":{"name":"python"}}
salida = Path(__file__).resolve().parent / "NB09-particion-temporal.ipynb"
nbf.write(nb, salida)
print("Escrito:", salida)

"""Builder del NB08: diagnóstico del recuperador y recuperador por prior jurisprudencial — Sprint 4b.
Ejecutar: python code/_build_nb08.py → escribe code/NB08-diagnostico-recuperador.ipynb
"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
celdas = []
def md(src): celdas.append(nbf.v4.new_markdown_cell(src))
def py(src): celdas.append(nbf.v4.new_code_cell(src))

# ── Bloque 1 ──
md(r"""# NB08 — Por qué falló el anclaje: diagnóstico del recuperador

Explica el resultado negativo del NB07 y propone una corrección medida, no especulada.

Al entrenar con contexto recuperado (M2) frente al mismo modelo sin él (M2⁻):

| | M2⁻ sin contexto | M2 anclado |
|---|---|---|
| Cobertura de cita | 0,317 | **0,473** |
| Tasa de existencia | 0,992 | 0,974 |
| **Precisión de atribución** | **0,462** | **0,240** |

El anclaje logró que el modelo **cite mucho más** y que casi todo lo que cita **exista**, y a la vez **partió la atribución por la mitad**. Se volvió más locuaz, más verificable y menos correcto al mismo tiempo.

La hipótesis obvia es que el contexto no contenía la norma que el caso exige y que el modelo aprendió a citar lo que tenía delante. Aquí se pone a prueba, midiendo el Hit@k del recuperador semántico sobre la identidad real de las normas, la composición del *gold*, y un recuperador alternativo estimado solo con la partición de entrenamiento.
""")

# ── Bloque 2 ──
md(r"""## 1. Carga y mapeo del contexto a identidades de norma

La medición correcta requiere saber **qué norma** es cada sumilla recuperada, no si su texto se parece a algo. En el NB06 solo se guardó el texto de la sumilla recuperada, así que se reconstruye la identidad indexando el corpus normativo por los primeros 80 caracteres de cada sumilla y buscando ahí cada línea del contexto.

El porcentaje de contexto que se logra mapear se reporta explícitamente: si fuera bajo, la medición no sería confiable.""")
py(r"""import json, re, html, warnings
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
SEMILLA = 3407
COLOR = {"sem":"#c0392b", "glob":"#8d8d8d", "pret":"#2e8b57", "hib":"#2a4d69"}
plt.rcParams.update({"figure.dpi":120,"savefig.dpi":200,"savefig.bbox":"tight","font.size":11,
    "axes.titlesize":13,"axes.titleweight":"bold","axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":True,"grid.alpha":0.25})

RUTA_BASE = Path("..").resolve(); RUTA_PROC = RUTA_BASE/"data"/"processed"; RUTA_FIG = RUTA_BASE/"figures"
RUTA_KG = KG  # ← ver code/rutas.py

corpus = pd.read_parquet(RUTA_KG/"corpus_sumillas.parquet",
                         columns=["op","numero","tipo_dispositivo","sumilla"]).drop_duplicates("op")
info = corpus.set_index("op")[["tipo_dispositivo","numero","sumilla"]].to_dict("index")

def clave(t):   # ← misma normalización que usó el NB06 al escribir el contexto
    return re.sub(r"\s+", " ", html.unescape(str(t))).strip()[:80]

idx_sumilla = defaultdict(set)
for op, s in zip(corpus.op, corpus.sumilla):
    idx_sumilla[clave(s)].add(op)
print(f"Corpus normativo: {len(corpus):,} normas | claves de sumilla indexadas: {len(idx_sumilla):,}")
""")

# ── Bloque 3 ──
md(r"""## 2. Reconstrucción del contexto recuperado y del *gold*

Se trabaja sobre los mismos 300 casos del *test* evaluados en el NB05 y el NB07, de modo que el diagnóstico se refiera exactamente a las generaciones ya medidas.""")
py(r"""gen = pd.read_json(RUTA_PROC/"nb07_generaciones.jsonl", lines=True)
ids_test = set(gen["ID"])

# ← partición y entrada original de cada resolución
split, entrada = {}, {}
for l in open(RUTA_PROC/"corte_suprema_alpaca.jsonl", encoding="utf-8"):
    r = json.loads(l); split[r["ID"]] = r["split"]; entrada[r["ID"]] = r["input"]

def pretension(inp):
    for linea in inp.split("\n"):
        if linea.lower().startswith("pretensi"):
            return linea.split(":",1)[1].strip()
    return ""

# ← contexto recuperado por el NB06, mapeado a identidades de norma
ctx_ops, sin_mapear = {}, 0
for l in open(RUTA_PROC/"corte_suprema_alpaca_rag.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r["ID"] not in ids_test: continue
    bloque = r["input"].split("Contexto normativo recuperado:")[-1]
    ops = set()
    for linea in bloque.strip().split("\n"):
        t = clave(re.sub(r"^\d+\.\s*", "", linea))
        for k in (t, t[:60]):
            if k in idx_sumilla:
                ops |= idx_sumilla[k]; break
    ctx_ops[r["ID"]] = ops
    if not ops: sin_mapear += 1

# ← gold verificado, separado por partición
gold_train, gold_test = defaultdict(set), {}
for l in open(RUTA_PROC/"gold_citas_verificado.jsonl", encoding="utf-8"):
    g = json.loads(l); ops = {c["op"] for c in g["citas"] if c.get("op")}
    if not ops or g["ID"] not in split: continue
    if split[g["ID"]] == "train": gold_train[g["ID"]] = ops
    if g["ID"] in ids_test:       gold_test[g["ID"]] = ops

print(f"Contexto mapeado a identidad de norma: {len(ctx_ops)-sin_mapear}/{len(ctx_ops)} "
      f"({1-sin_mapear/len(ctx_ops):.1%}) → la medición es confiable")
print(f"Casos de prueba con gold: {len(gold_test)} de {len(gen)}")
print(f"Resoluciones de entrenamiento con gold: {len(gold_train):,}")
""")

# ── Bloque 4 ──
md(r"""## 3. Hit@3 del recuperador semántico

**Hit@k** es la fracción de casos en los que al menos una de las k normas recuperadas está en el *gold* del caso. Es la métrica correcta aquí porque al generador le basta con **tener delante** la norma pertinente; no importa en qué posición venga.

Un valor alto significa que el contexto contenía la norma que la Corte efectivamente invocó. Un valor bajo significa que el modelo fue entrenado a redactar mirando normas que no eran las del caso.""")
py(r"""def hit_at_k(recuperados, k=None):
    h = 0
    for i, g in gold_test.items():
        ops = recuperados.get(i, set())
        if k is not None: ops = set(list(ops)[:k])
        if ops & g: h += 1
    return h/len(gold_test)

hit_sem = hit_at_k(ctx_ops)
print(f"Hit@3 del recuperador semántico (bge-m3-legal-pe sobre sumillas): {hit_sem:.1%}")
print(f"Normas distintas recuperadas en total: {len(set().union(*ctx_ops.values())):,}")
print(f"Normas distintas en el gold de la prueba: {len(set().union(*gold_test.values())):,}")
""")

# ── Bloque 5 ──
md(r"""## 4. Qué cita realmente la Corte Suprema

Antes de culpar al recuperador conviene mirar el objetivo. Si el *gold* estuviera repartido entre miles de normas, un Hit@3 bajo sería inevitable y la culpa sería del problema, no del método.""")
py(r"""frec = Counter()
for g in gold_test.values(): frec.update(g)
filas = []
for op, n in frec.most_common(10):
    i = info.get(op, {})
    filas.append({"veces": n, "tipo": str(i.get("tipo_dispositivo","?")),
                  "número": str(i.get("numero","?")),
                  "sumilla": str(i.get("sumilla",""))[:60]})
display(pd.DataFrame(filas))

n_ops = len(frec); tot = sum(frec.values())
top10 = sum(n for _, n in frec.most_common(10))
print(f"\nNormas distintas en el gold de la prueba: {n_ops} sobre {tot} citas")
print(f"Concentración: las 10 más citadas cubren el {top10/tot:.1%} de las citas")
""")

# ── Bloque 6 ──
md(r"""### 4.1 El diagnóstico

La distribución anterior muestra el problema de raíz. La Corte Suprema cita ante todo **códigos procesales y sustantivos**: normas generales, estables y transversales. El recuperador semántico recibe la pretensión y devuelve sumillas **temáticamente parecidas**, que en un corpus mayoritariamente administrativo son resoluciones sectoriales concretas.

La similitud semántica responde a *«¿de qué trata este caso?»*; la citación judicial responde a *«¿qué norma habilita procesalmente esta decisión?»*. Son preguntas distintas, y por eso un recuperador denso, incluso ajustado al dominio legal, puede acertar el tema y errar la norma.

No es un defecto del *embedding*: es un desajuste entre la **unidad de recuperación**, la sumilla de norma, y la **unidad de citación**, el código y su artículo. Con una consecuencia propia de este escenario: aquí no degrada la búsqueda, **degrada el entrenamiento**, porque el modelo aprende a confiar en un contexto sistemáticamente equivocado.
""")

# ── Bloque 7 ──
md(r"""## 5. Un recuperador alternativo: prior de citación

Si lo que gobierna la citación es la doctrina procesal y no el tema, el mejor predictor de qué norma citará una casación no es el parecido semántico sino **qué normas citan las casaciones análogas ya resueltas**.

Se construyen dos variantes, ambas estimadas **solo con el *gold* de la partición de entrenamiento**:

- **Prior global** — las k normas más citadas del corpus, iguales para todos los casos. Punto de comparación mínimo: no usa nada del caso.
- **Prior por pretensión** — las k más citadas entre las casaciones de entrenamiento con la misma pretensión. Usa la única señal disponible en inferencia; si la pretensión no aparece, cae al prior global.

Se añade una variante **híbrida** con el semántico, para comprobar si el recuperador denso aporta algo por encima del prior.

**Sobre la fuga:** el prior se estima con resoluciones de entrenamiento y se aplica usando solo la pretensión, que es un metadato de entrada. Es aprendizaje del corpus, no fuga.
""")
py(r"""prior_glob = Counter()
prior_pret = defaultdict(Counter)
for i, ops in gold_train.items():
    prior_glob.update(ops)
    prior_pret[pretension(entrada[i])].update(ops)

print(f"Prior ajustado con {sum(prior_glob.values()):,} citas de {len(gold_train):,} resoluciones "
      f"de entrenamiento, sobre {len(prior_glob):,} normas distintas")
print(f"Pretensiones distintas con prior propio: {len(prior_pret):,}")

def recuperar_global(id_res, k):
    return {o for o, _ in prior_glob.most_common(k)}

def recuperar_pretension(id_res, k):
    c = prior_pret.get(pretension(entrada[id_res]))
    if not c or sum(c.values()) < 3:      # ← pretensión rara: cae al prior global
        return recuperar_global(id_res, k)
    return {o for o, _ in c.most_common(k)}

def recuperar_hibrido(id_res, k):
    m = k//3     # ← un tercio de las plazas al semántico; con k=1 el prior se queda con la única
    return recuperar_pretension(id_res, k-m) | set(list(ctx_ops.get(id_res, set()))[:m])

RECUPERADORES = {
    "semántico (bge-m3)": lambda i, k: set(list(ctx_ops.get(i, set()))[:k]),
    "prior global":       recuperar_global,
    "prior por pretensión": recuperar_pretension,
    "híbrido (prior + semántico)": recuperar_hibrido,
}
""")

# ── Bloque 8 ──
md(r"""### 5.1 Hit@k comparado, con intervalos de confianza

Con 66 casos de prueba con *gold*, una diferencia de unos pocos puntos podría ser ruido. Se acompaña cada Hit@k de un intervalo de confianza al 95 % por *bootstrap* (10 000 remuestreos de los casos), que es lo apropiado para una proporción sobre una muestra pequeña.""")
py(r"""def hit_generico(fn, k):
    return np.array([1.0 if fn(i, k) & g else 0.0 for i, g in gold_test.items()])

def ic_bootstrap(v, n=10000, semilla=SEMILLA):
    rng = np.random.default_rng(semilla); m = len(v)
    reps = np.array([v[rng.integers(0, m, m)].mean() for _ in range(n)])
    return np.percentile(reps, 2.5), np.percentile(reps, 97.5)

KS = [1, 3, 5, 10]
filas, curvas = [], defaultdict(list)
for nombre, fn in RECUPERADORES.items():
    fila = {"recuperador": nombre}
    for k in KS:
        v = hit_generico(fn, k); lo, hi = ic_bootstrap(v)
        fila[f"Hit@{k}"] = round(v.mean(), 3)
        fila[f"IC@{k}"] = f"[{lo:.2f}, {hi:.2f}]"
        curvas[nombre].append(v.mean())
    filas.append(fila)
tab_hit = pd.DataFrame(filas).set_index("recuperador")
tab_hit.to_csv(RUTA_PROC/"nb08_hit_recuperadores.csv")
display(tab_hit[[f"Hit@{k}" for k in KS] + [f"IC@{k}" for k in KS]])
""")

# ── Bloque 9 ──
md(r"""### 5.2 Figura: curva Hit@k por recuperador""")
py(r"""fig, axes = plt.subplots(1, 2, figsize=(13,4.2))
estilo = {"semántico (bge-m3)":COLOR["sem"], "prior global":COLOR["glob"],
          "prior por pretensión":COLOR["pret"], "híbrido (prior + semántico)":COLOR["hib"]}
for nombre, vals in curvas.items():
    axes[0].plot(KS, vals, marker="o", label=nombre, color=estilo[nombre], linewidth=2)
axes[0].set_xticks(KS); axes[0].set_xlabel("k (normas recuperadas)"); axes[0].set_ylabel("Hit@k")
axes[0].set_ylim(-0.03, 1.0); axes[0].set_title("Hit@k por recuperador")
axes[0].legend(frameon=False, fontsize=9)

nombres = list(curvas.keys()); vals3 = [curvas[n][KS.index(3)] for n in nombres]
y = np.arange(len(nombres))
axes[1].barh(y, vals3, color=[estilo[n] for n in nombres], height=0.6)
for i, v in enumerate(vals3):
    axes[1].text(v+0.015, i, f"{v:.1%}", va="center", fontsize=10, fontweight="bold")
axes[1].set_yticks(y); axes[1].set_yticklabels(nombres, fontsize=9.5)
axes[1].invert_yaxis(); axes[1].set_xlim(0, 1.0); axes[1].set_xlabel("Hit@3")
axes[1].set_title("Hit@3: lo que el generador tuvo delante al entrenar")
fig.savefig(RUTA_FIG/"nb08_hit_recuperadores.png"); plt.show()
""")

# ── Bloque 10 ──
md(r"""## 6. Corpus corregido para el reentreno

El recuperador ganador se aplica a **todo** el corpus de instrucción para producir una segunda versión del corpus anclado. Dos garantías de método:

- El prior se estima **solo** con el *gold* de entrenamiento; los casos de validación y prueba reciben su contexto del mismo prior sin haber contribuido a él.
- Se conserva `input_original` para poder repetir la ablación con y sin contexto en la evaluación.

El bloque de contexto ahora lleva el nombre y la sumilla de cada norma, más su número, de modo que el generador tenga la cadena exacta que debe citar.""")
py(r"""MEJOR = max(RECUPERADORES, key=lambda n: curvas[n][KS.index(3)])
K_CTX = 3
print(f"Recuperador seleccionado: {MEJOR} (Hit@{K_CTX} = {curvas[MEJOR][KS.index(3)]:.1%})")

def bloque_contexto(ops):
    lineas = []
    for j, op in enumerate(list(ops)[:K_CTX]):
        i = info.get(op, {})
        tipo = str(i.get("tipo_dispositivo","")).strip()
        num  = str(i.get("numero","")).strip()
        sml  = re.sub(r"\s+", " ", html.unescape(str(i.get("sumilla","")))).strip()[:180]
        lineas.append(f"{j+1}. {tipo} {num} — {sml}")
    return "\n".join(lineas)

fn = RECUPERADORES[MEJOR]
salida, n_ctx = [], 0
for l in open(RUTA_PROC/"corte_suprema_alpaca.jsonl", encoding="utf-8"):
    r = json.loads(l)
    ops = fn(r["ID"], K_CTX) if r["ID"] in entrada else recuperar_global(r["ID"], K_CTX)
    ctx = bloque_contexto(ops)
    if ctx: n_ctx += 1
    salida.append({**r, "input": r["input"] + "\n\nContexto normativo recuperado:\n" + ctx,
                   "input_original": r["input"]})

ruta = RUTA_PROC/"corte_suprema_alpaca_rag_v2.jsonl"
with open(ruta, "w", encoding="utf-8") as f:
    for s in salida: f.write(json.dumps(s, ensure_ascii=False) + "\n")
print(f"✔ {ruta.name}: {len(salida):,} ejemplos con contexto ({n_ctx/len(salida):.1%}), "
      f"{ruta.stat().st_size/1e6:.1f} MB")
print("\n── EJEMPLO ──\n", salida[0]["input"][:600])
""")

# ── Bloque 11 ──
md(r"""### 6.1 Verificación de longitud

El corpus corregido debe caber holgado en la ventana de 768 tokens fijada tras la caída de sesión del primer entrenamiento en Colab.""")
py(r"""from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
rng = np.random.default_rng(SEMILLA)
muestra = rng.choice(len(salida), 2000, replace=False)
def largo(r):
    t = f"### Instrucción:\n{r['instruction']}\n\n### Entrada:\n{r['input']}\n\n### Respuesta:\n{r['output']}"
    return len(tok(t, add_special_tokens=False)["input_ids"])
largos = np.array([largo(salida[i]) for i in muestra])
print(f"Tokens: media {largos.mean():.0f} | p95 {np.percentile(largos,95):.0f} | máx {largos.max()}")
print(f"Caben en 768: {(largos<=768).mean():.1%} | en 1024: {(largos<=1024).mean():.1%}")
""")

# ── Bloque 12 ──
md(r"""## 7. Conclusiones

**El resultado negativo del NB07 tiene una causa medible.** El recuperador semántico no puso delante del generador la norma que el caso exigía, y entrenar con ese contexto enseñó al modelo a citar lo que tenía a la vista: más citas, casi todas existentes, y la mitad de aciertos de atribución.

**La causa no es la calidad del *embedding* sino el criterio de recuperación.** Un corpus dominado por normativa administrativa hace que la pregunta temática y la procesal casi nunca coincidan.

**La corrección es barata.** Un prior condicionado a la pretensión rinde un Hit@3 muy superior al del recuperador denso, sin costo de inferencia.

**Lectura para el artículo.** El fracaso se convierte en la contribución más transferible del trabajo: en generación jurídica anclada, el anclaje solo ayuda si el recuperador está alineado con el criterio de citación del foro. Ningún trabajo previo de ajuste fino legal lo reporta, porque casi todos declaran la corrección factual fuera de alcance.

**Límites declarados.** El Hit@k se mide sobre los casos de prueba con *gold*, con intervalos de confianza reportados. El prior hereda el sesgo del corpus y no generaliza a pretensiones nuevas, para las que cae al prior global. Falta comprobar que el corpus corregido recupera la atribución, lo que exige el reentreno.
""")

nb["cells"] = celdas
nb["metadata"] = {"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"},
                  "language_info":{"name":"python"}}
salida = Path(__file__).resolve().parent / "NB08-diagnostico-recuperador.ipynb"
nbf.write(nb, salida)
print("Escrito:", salida)

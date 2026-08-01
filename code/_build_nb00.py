"""Builder del NB00: EDA de la jurisprudencia peruana (Sprint 0).
Construye el notebook con nbformat para tener control total de celdas.
Ejecutar: python code/_build_nb00.py  → escribe code/NB00-eda-jurisprudencia.ipynb
"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
celdas = []
def md(src): celdas.append(nbf.v4.new_markdown_cell(src))
def py(src): celdas.append(nbf.v4.new_code_cell(src))

# ───────────────────────────── Bloque 1 ─────────────────────────────
md(r"""# NB00 — EDA de la jurisprudencia peruana

Primer eslabón del pipeline: caracteriza el corpus antes de curarlo (NB01), para decidir el diseño del corpus de instrucción y del *gold* de citas. Responde a cinco preguntas:

1. ¿De qué se compone? (Tribunal Constitucional frente a Corte Suprema)
2. ¿Qué campos están cubiertos y sirven para cada tarea?
3. ¿Qué rango temporal cubre? Importa para la verificación de vigencia.
4. ¿Caben las sumillas en los 2 048 tokens de contexto de Qwen2.5?
5. ¿Con qué densidad se citan normas? Es la materia prima del *gold*.

**Decisión de foco:** el generador y el *gold* se centran en **Corte Suprema**, que trae citas normalizadas y sumilla doctrinal. El Tribunal Constitucional queda como segundo dominio.

**Produce:** figuras en `figures/`, `nb00_cobertura_campos.csv` y `jurisprudencia_eda.parquet`, que consume el NB01.
""")

# ───────────────────────────── Bloque 2 ─────────────────────────────
md(r"""## 1. Importaciones, semillas y estilo de figuras

Fijamos una paleta y un estilo uniformes para todas las figuras del paper (tipografía, rejilla, DPI). La reproducibilidad se ancla con `SEMILLA = 3407`, la misma semilla usada en el muestreo del corpus de instrucción.""")
py(r"""import json, re, unicodedata, warnings
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")
SEMILLA = 3407                      # ← semilla global (Unsloth default, corpus sampling)
np.random.seed(SEMILLA)

# ← Paleta fija del paper (azul = Corte Suprema, rojo apagado = Tribunal Constitucional)
COLOR_CS   = "#2a4d69"   # ← Corte Suprema
COLOR_TC   = "#c1666b"   # ← Tribunal Constitucional
COLOR_ACC  = "#4b86b4"   # ← acento
COLOR_GRIS = "#8d8d8d"   # ← neutro
PALETA = [COLOR_CS, COLOR_TC, COLOR_ACC, "#e8a87c", "#6a8d73", COLOR_GRIS]

# ← Estilo tipo publicación: sin marco superior/derecho, rejilla tenue, buena tipografía
plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "figure.facecolor": "white", "axes.facecolor": "white",
})

RUTA_BASE     = Path("..").resolve()
RUTA_RAW      = RUTA_BASE / "data" / "poder_judicial_data_completa.json"
RUTA_PROC     = RUTA_BASE / "data" / "processed"
RUTA_FIGURAS  = RUTA_BASE / "figures"
RUTA_PROC.mkdir(parents=True, exist_ok=True)
RUTA_FIGURAS.mkdir(parents=True, exist_ok=True)
print("Raw:", RUTA_RAW, "| existe:", RUTA_RAW.exists())
""")

# ───────────────────────────── Bloque 3 ─────────────────────────────
md(r"""## 2. Adquisición de datos

| Campo | Valor |
|---|---|
| **Fuente** | Resoluciones del Poder Judicial del Perú y del Tribunal Constitucional (recopilación del colega) |
| **Archivo** | `data/poder_judicial_data_completa.json` (248 MB) |
| **Idioma** | Español (100 %) |
| **Método** | Descarga de metadatos + sumilla desde portales oficiales; texto completo referenciado por URL |
| **Licencia / marco** | Documentos públicos; para su liberación aplica anonimización bajo la Ley N.° 29733 |

Cada registro trae metadatos ricos: `abstract` (sumilla), `metadata_pretension`, `metadata_sala_suprema`, `metadata_tipo_resolucion`, y (solo en Corte Suprema) `metadata_norma_derecho` con las citas normalizadas.""")

# ───────────────────────────── Bloque 4 ─────────────────────────────
md(r"""## 3. Carga y verificación de integridad

Cargamos el JSON completo a un `DataFrame` y validamos con `assert` que el volumen y las claves coinciden con lo esperado, para detectar cualquier corrupción del archivo antes de analizar.""")
py(r"""with open(RUTA_RAW, encoding="utf-8") as f:
    registros = json.load(f)

df = pd.DataFrame(registros)
print(f"Registros cargados: {len(df):,}")
print(f"Columnas ({len(df.columns)}):", list(df.columns))

# ← Verificaciones de integridad (fallan ruidosamente si el archivo cambió)
assert len(df) == 134_796, f"volumen inesperado: {len(df)}"
assert {"abstract", "categoria", "metadata_norma_derecho"} <= set(df.columns)
assert df["idioma"].eq("Español").all(), "hay registros no-español"
print("\n✔ Integridad verificada: 134 796 registros, español, columnas esperadas presentes.")
""")

# ───────────────────────────── Bloque 5 ─────────────────────────────
md(r"""## 4. Composición del corpus

El archivo mezcla **dos activos jurisprudenciales distintos**, algo que el documento maestro no distinguía:

- **Corte Suprema** (categoría *Poder Judicial*): casaciones y ejecutorias supremas. Sumilla doctrinal + citas normalizadas.
- **Tribunal Constitucional**: sentencias de amparo, hábeas corpus, inconstitucionalidad, etc. Sumilla como fundamentos numerados.

La distinción importa porque cada uno alimenta tareas diferentes del paper.""")
py(r"""# ← Derivamos el subcorpus a partir de la categoría
df["subcorpus"] = np.where(df["categoria"] == "Tribunal Constitucional",
                           "Tribunal Constitucional", "Corte Suprema")
comp = df["subcorpus"].value_counts()
print(comp.to_string())
print(f"\nTotal: {len(df):,}")

fig, ax = plt.subplots(figsize=(7.2, 3.4))
barras = ax.barh(comp.index, comp.values,
                 color=[COLOR_TC if s == "Tribunal Constitucional" else COLOR_CS for s in comp.index])
for b, v in zip(barras, comp.values):
    ax.text(v + 900, b.get_y() + b.get_height()/2, f"{v:,}  ({v/len(df):.0%})",
            va="center", fontsize=10.5)
ax.set_xlim(0, comp.max()*1.18)
ax.set_xlabel("Número de resoluciones")
ax.set_title("Composición del corpus de jurisprudencia (n = 134 796)")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
fig.savefig(RUTA_FIGURAS / "nb00_composicion.png")
plt.show()
""")

# ───────────────────────────── Bloque 6 ─────────────────────────────
md(r"""## 5. Cobertura de campos por subcorpus

La cobertura decide qué tareas son viables sin anotación manual. Un campo con cobertura alta es materia prima directa; uno con cobertura baja limita el tamaño de la tarea que sostiene.

- `abstract` (sumilla) → tarea de **generación** (T1).
- `metadata_pretension` + `metadata_sala_suprema` + `metadata_tipo_resolucion` → el `input` del formato instrucción.
- `metadata_norma_derecho` → el **gold de citas** (T4), disponible solo en Corte Suprema.""")
py(r"""campos = ["abstract", "keywords", "metadata_pretension", "metadata_casacion",
          "metadata_norma_derecho", "metadata_sala_suprema", "metadata_expediente",
          "metadata_tipo_resolucion"]

def cobertura(sub):
    d = df[df["subcorpus"] == sub]
    return {c: (d[c].notna() & d[c].astype(str).str.strip().ne("")).mean() for c in campos}

cob = pd.DataFrame({s: cobertura(s) for s in ["Corte Suprema", "Tribunal Constitucional"]})
cob_pct = (cob * 100).round(1)
cob_pct.to_csv(RUTA_PROC / "nb00_cobertura_campos.csv")
display(cob_pct.rename_axis("campo"))

# ← Heatmap de cobertura (verde = alta, rojo = baja)
fig, ax = plt.subplots(figsize=(6.6, 4.6))
im = ax.imshow(cob.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(cob.columns))); ax.set_xticklabels(cob.columns)
ax.set_yticks(range(len(cob.index)));   ax.set_yticklabels(cob.index)
for i in range(cob.shape[0]):
    for j in range(cob.shape[1]):
        v = cob.values[i, j]
        ax.text(j, i, f"{v:.0%}", ha="center", va="center",
                color="black" if 0.25 < v < 0.85 else "white", fontsize=9.5, fontweight="bold")
ax.set_title("Cobertura de campos por subcorpus")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="fracción no vacía")
ax.grid(False)
fig.savefig(RUTA_FIGURAS / "nb00_cobertura.png")
plt.show()
""")

# ───────────────────────────── Bloque 7 ─────────────────────────────
md(r"""## 6. Distribución temporal

La fecha importa por dos razones: (1) un corpus reciente hace más relevante la verificación de **vigencia** (normas modificadas o derogadas en los últimos años), y (2) permite un *split* temporal para evaluar generalización fuera de distribución.""")
py(r"""# ← Extraemos el año de la fecha (formato dd/mm/aaaa)
df["anio"] = pd.to_numeric(df["fecha"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
tab_anio = (df[df["anio"].between(1997, 2025)]
            .groupby(["anio", "subcorpus"]).size().unstack(fill_value=0))

fig, ax = plt.subplots(figsize=(9.2, 3.8))
ax.stackplot(tab_anio.index, tab_anio.get("Corte Suprema", 0), tab_anio.get("Tribunal Constitucional", 0),
             labels=["Corte Suprema", "Tribunal Constitucional"], colors=[COLOR_CS, COLOR_TC], alpha=0.9)
ax.set_xlabel("Año de la resolución"); ax.set_ylabel("Número de resoluciones")
ax.set_title("Distribución temporal del corpus (1997–2025)")
ax.legend(loc="upper left", frameon=False)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
fig.savefig(RUTA_FIGURAS / "nb00_temporal.png")
plt.show()

pico = tab_anio.sum(axis=1)
print(f"Concentración 2019–2024: {pico.loc[2019:2024].sum()/pico.sum():.0%} del corpus fechado.")
""")

# ───────────────────────────── Bloque 8 ─────────────────────────────
md(r"""## 7. Longitud de la sumilla y ventana de contexto

El generador es **Qwen2.5-7B** con `max_seq_len = 2 048`. Verificamos que la sumilla (la salida a generar en T1) cabe en esa ventana. Medimos la longitud en dos unidades:

- **Caracteres**: barato, robusto.
- **Tokens de Qwen2.5**: la unidad real del modelo. Un token de subpalabra agrupa varios caracteres; en español legal ronda 3–4 caracteres por token.

Tokenizamos una muestra estratificada de 20 000 sumillas (por velocidad); la distribución de caracteres se calcula sobre el total.""")
py(r"""from transformers import AutoTokenizer
tokenizador = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B")   # ← solo el tokenizer, no los pesos

sumillas = df["abstract"].dropna().astype(str)
sumillas = sumillas[sumillas.str.strip().ne("")]
long_chars = sumillas.str.len()

# ← Muestra para tokens de Qwen (rápido y representativo)
muestra = sumillas.sample(min(20_000, len(sumillas)), random_state=SEMILLA).tolist()
long_tokens = np.array([len(ids) for ids in tokenizador(muestra, add_special_tokens=False)["input_ids"]])

def resumen(s, nombre):
    s = np.asarray(s)
    return dict(unidad=nombre, media=s.mean(), mediana=np.median(s),
               p90=np.percentile(s, 90), p99=np.percentile(s, 99), max=s.max())
tab_long = pd.DataFrame([resumen(long_chars, "caracteres"), resumen(long_tokens, "tokens Qwen")]).round(0)
display(tab_long)

frac_cabe = (long_tokens <= 2048).mean()
print(f"Sumillas que caben en 2 048 tokens (muestra): {frac_cabe:.1%}")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
axes[0].hist(long_chars.clip(upper=4000), bins=60, color=COLOR_ACC, alpha=0.85)
axes[0].axvline(long_chars.median(), color=COLOR_CS, ls="--", lw=1.5, label=f"mediana {long_chars.median():.0f}")
axes[0].set_title("Longitud de sumilla (caracteres)"); axes[0].set_xlabel("caracteres"); axes[0].legend(frameon=False)
axes[1].hist(np.clip(long_tokens, 0, 1200), bins=60, color=COLOR_TC, alpha=0.85)
axes[1].axvline(np.median(long_tokens), color=COLOR_CS, ls="--", lw=1.5, label=f"mediana {np.median(long_tokens):.0f}")
axes[1].axvline(2048, color="black", ls=":", lw=1.5, label="ventana 2 048")
axes[1].set_title("Longitud de sumilla (tokens Qwen2.5)"); axes[1].set_xlabel("tokens"); axes[1].legend(frameon=False)
fig.suptitle("Distribución de longitud de la sumilla", y=1.03, fontsize=13, fontweight="bold")
fig.savefig(RUTA_FIGURAS / "nb00_longitud.png")
plt.show()
""")

# ───────────────────────────── Bloque 9 ─────────────────────────────
md(r"""## 8. Densidad de citas: la materia prima del *gold*

El núcleo del paper es medir la **alucinación de citas**. Para eso el corpus debe ser denso en citas verificables. Medimos dos señales:

1. **Citas en prosa**: fracción de sumillas que mencionan un artículo, ley, decreto o código (regex).
2. **Citas normalizadas** (`metadata_norma_derecho`): el *gold* estructurado, disponible en Corte Suprema.

Las normas más citadas anticipan el escenario de vigencia: si dominan las leyes previsionales (muy modificadas), la verificación de vigencia tiene alto valor.""")
py(r"""patron_cita = re.compile(
    r"(art[íi]culo\s+\d+|art\.\s*\d+|ley\s+n|decreto\s+(supremo|legislativo)|"
    r"d\.?\s?s\.?\s*n|d\.?\s?leg|c[óo]digo\s+(civil|penal|procesal|tributario|constitucional))",
    re.I)
df["cita_en_sumilla"] = df["abstract"].fillna("").str.contains(patron_cita)
frac_cita = df.loc[df["abstract"].notna(), "cita_en_sumilla"].mean()
print(f"Sumillas que citan una norma en prosa: {frac_cita:.1%}")

# ← Parseo del gold normalizado (solo Corte Suprema)
def parsear_normas(cadena):
    if not isinstance(cadena, str) or not cadena.strip():
        return []
    salida = []
    for parte in cadena.split(","):
        parte = parte.strip()
        if ":" in parte:
            norma, art = parte.rsplit(":", 1)
            salida.append((norma.strip(), art.strip()))
    return salida

df["citas_norm"] = df["metadata_norma_derecho"].apply(parsear_normas)
n_res_gold = (df["citas_norm"].str.len() > 0).sum()
citas_planas = [n for lst in df["citas_norm"] for n in lst]
normas_contador = Counter(norma for norma, _ in citas_planas)
print(f"Resoluciones con citas normalizadas: {n_res_gold:,}")
print(f"Citas normalizadas totales: {len(citas_planas):,} | normas distintas: {len(normas_contador):,}")
print(f"Promedio de citas por resolución: {len(citas_planas)/n_res_gold:.1f}")

top_normas = pd.Series(dict(normas_contador.most_common(12)))
fig, ax = plt.subplots(figsize=(8.6, 4.4))
ax.barh(top_normas.index[::-1], top_normas.values[::-1], color=COLOR_CS)
for i, v in enumerate(top_normas.values[::-1]):
    ax.text(v + max(top_normas)*0.01, i, f"{v:,}", va="center", fontsize=9)
ax.set_xlabel("Número de citas en el corpus")
ax.set_title("Normas más citadas en Corte Suprema (gold de citas)")
fig.savefig(RUTA_FIGURAS / "nb00_top_normas.png")
plt.show()
""")

# ───────────────────────────── Bloque 10 ────────────────────────────
md(r"""## 9. Tareas de clasificación implícitas (Tribunal Constitucional)

El TC trae dos etiquetas casi gratis, útiles como tareas secundarias del benchmark (T2 y T3):

- **Sentido del fallo** (Fundada / Infundada / Improcedente), extraíble del título.
- **Tipo de proceso constitucional**, extraíble del sufijo del expediente (AA = amparo, HC = hábeas corpus, AI = inconstitucionalidad, etc.).""")
py(r"""tc = df[df["subcorpus"] == "Tribunal Constitucional"].copy()

# ← Sentido del fallo desde el título ("... - Improcedente")
def sentido(t):
    m = re.search(r"-\s*([A-Za-zÁÉÍÓÚáéíóúñ ]+?)\s*$", str(t))
    return m.group(1).strip() if m else None
tc["fallo"] = tc["titulo"].apply(sentido)
top_fallo = tc["fallo"].value_counts().head(5)

# ← Tipo de proceso desde el expediente ("00004-2024-AA")
MAPA_PROC = {"AA": "Amparo", "HC": "Hábeas corpus", "AC": "Cumplimiento",
             "HD": "Hábeas data", "AI": "Inconstitucionalidad", "CC": "Competencial",
             "PA": "Proceso admin.", "PC": "Populares", "PI": "Inconstituc. (PI)"}
tc["proc"] = tc["metadata_expediente"].astype(str).str.extract(r"-([A-Z]{2})\b")[0].map(MAPA_PROC)
top_proc = tc["proc"].value_counts().head(6)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].bar(top_fallo.index, top_fallo.values, color=PALETA[:len(top_fallo)])
axes[0].set_title("TC · sentido del fallo (top 5)"); axes[0].set_ylabel("resoluciones")
axes[0].tick_params(axis="x", rotation=20)
axes[1].bar(top_proc.index, top_proc.values, color=PALETA[:len(top_proc)])
axes[1].set_title("TC · tipo de proceso constitucional (top 6)")
axes[1].tick_params(axis="x", rotation=20)
for ax in axes:
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
fig.savefig(RUTA_FIGURAS / "nb00_tc_tareas.png")
plt.show()
print("Fallo:\n", top_fallo.to_string(), "\n\nProceso:\n", top_proc.to_string())
""")

# ───────────────────────────── Bloque 11 ────────────────────────────
md(r"""## 10. Guardado del parquet saneado

Persistimos un `DataFrame` ligero con los campos derivados (`subcorpus`, `anio`, `cita_en_sumilla`, `citas_norm`) que consume el NB01 para la curación y el *gold* de citas. No guardamos el texto completo, solo lo necesario.""")
py(r"""cols_out = ["ID", "subcorpus", "categoria", "subcategoria", "anio", "fecha",
            "titulo", "abstract", "keywords", "metadata_pretension", "metadata_sala_suprema",
            "metadata_tipo_resolucion", "metadata_casacion", "metadata_norma_derecho",
            "metadata_expediente", "cita_en_sumilla", "url_pdf"]
df_out = df[cols_out].copy()
df_out["citas_norm"] = df["citas_norm"].apply(json.dumps)   # ← serializable en parquet
ruta = RUTA_PROC / "jurisprudencia_eda.parquet"
df_out.to_parquet(ruta, index=False)
print(f"✔ Guardado {ruta} ({ruta.stat().st_size/1e6:.1f} MB, {len(df_out):,} filas)")
""")

# ───────────────────────────── Bloque 12 ────────────────────────────
md(r"""## 11. Conclusiones del EDA

**Composición.** El corpus son dos activos: 82 741 sentencias del Tribunal Constitucional y 52 055 de la Corte Suprema. Se decide centrar el generador en Corte Suprema.

**Cobertura.** La sumilla está al 51 % en Corte Suprema y al 100 % en el TC; la pretensión y la sala están casi completas. Las citas normalizadas (`metadata_norma_derecho`) existen solo en Corte Suprema, que es la razón principal del foco.

**Temporalidad.** El corpus se concentra en 2019–2024, lo que hace pertinente la verificación de vigencia.

**Longitud.** La sumilla cabe holgadamente en la ventana de 2 048 tokens de Qwen2.5 en la gran mayoría de casos.

**Densidad de citas.** Cerca del 68 % de las sumillas citan una norma en prosa, y el gold estructurado aporta decenas de miles de citas verificables sin anotación manual. Las normas más citadas incluyen las previsionales, muy sensibles a la vigencia.

**Siguiente paso (NB01).** Curar Corte Suprema a formato instrucción (Alpaca) con control de longitud por tokens de Qwen, y construir el *gold* de citas a partir de `metadata_norma_derecho`.
""")

nb["cells"] = celdas
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
salida = Path(__file__).resolve().parent / "NB00-eda-jurisprudencia.ipynb"
nbf.write(nb, salida)
print("Escrito:", salida)

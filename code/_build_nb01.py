"""Builder del NB01: curación de Corte Suprema a formato instrucción + gold de citas (Sprint 0).
Ejecutar: python code/_build_nb01.py → escribe code/NB01-curacion-y-gold-citas.ipynb
"""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
celdas = []
def md(src): celdas.append(nbf.v4.new_markdown_cell(src))
def py(src): celdas.append(nbf.v4.new_code_cell(src))

# ───────────────────────────── Bloque 1 ─────────────────────────────
md(r"""# NB01 — Curación de Corte Suprema a formato instrucción y *gold* de citas (Sprint 0)

**Notebook:** segundo eslabón del Sprint 0. Toma la salida saneada del NB00 y produce los dos artefactos de datos del paper.
## Objetivo
1. Curar las casaciones de **Corte Suprema** al formato de instrucción **Alpaca** (`instruction` / `input` / `output`), con control de longitud por tokens de **Qwen2.5**.
2. Construir el **gold de citas** a partir del campo `metadata_norma_derecho`, con normalización de los nombres de norma y una primera señal de sensibilidad a la vigencia.

## Qué produce
- `data/processed/corte_suprema_alpaca.jsonl` — corpus de instrucción completo, con partición train/val/test.
- `data/processed/corte_suprema_alpaca_muestra5000.jsonl` — muestra reproducible (semilla 3407) para iterar en hardware restringido.
- `data/processed/gold_citas_corte_suprema.jsonl` — gold de citas normalizadas por resolución.
- Figuras en `figures/` (200 DPI) y tablas de estadísticas.

## Por qué Corte Suprema
Es el único subcorpus con `metadata_norma_derecho` (citas normalizadas), que es el gold de citas sin anotación manual. Su sumilla es doctrinal, ideal como objetivo de generación.
""")

# ───────────────────────────── Bloque 2 ─────────────────────────────
md(r"""## 1. Importaciones y estilo""")
py(r"""import json, re, html, unicodedata, warnings
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")
SEMILLA = 3407
np.random.seed(SEMILLA)

COLOR_CS, COLOR_TC, COLOR_ACC, COLOR_GRIS = "#2a4d69", "#c1666b", "#4b86b4", "#8d8d8d"
PALETA = [COLOR_CS, COLOR_ACC, "#6a8d73", "#e8a87c", COLOR_TC, COLOR_GRIS]
plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.labelsize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "figure.facecolor": "white", "axes.facecolor": "white",
})

RUTA_BASE = Path("..").resolve()
RUTA_PROC = RUTA_BASE / "data" / "processed"
RUTA_FIG  = RUTA_BASE / "figures"
""")

# ───────────────────────────── Bloque 3 ─────────────────────────────
md(r"""## 2. Carga del corpus saneado (NB00), limpieza y filtro a Corte Suprema

Partimos del parquet del NB00. Antes de curar, limpiamos la sumilla: el 6,1 % de las sumillas de Corte Suprema traen entidades HTML sin decodificar (`&quot;`, `&amp;`, `&nbsp;`) y algunas están envueltas en comillas espurias. Aplicamos `html.unescape`, quitamos comillas de envoltura y colapsamos espacios. Nos quedamos con Corte Suprema y con sumilla no trivial (≥ 40 caracteres).""")
py(r"""df = pd.read_parquet(RUTA_PROC / "jurisprudencia_eda.parquet")
df["citas_norm"] = df["citas_norm"].apply(json.loads)   # ← des-serializa la lista guardada como JSON
cs = df[df["subcorpus"] == "Corte Suprema"].copy()
print(f"Corte Suprema (bruto): {len(cs):,}")

def limpiar_texto(t):
    if not isinstance(t, str):
        return ""
    t = html.unescape(t)                    # ← &quot; → "  ,  &amp; → &
    t = t.strip().strip('"\'«»“”').strip()  # ← quita comillas de envoltura espurias
    return re.sub(r"\s+", " ", t)           # ← colapsa espacios y saltos de línea

n_html = cs["abstract"].fillna("").str.contains(r"&(quot|amp|nbsp|#\d+);").sum()
cs["sumilla"] = cs["abstract"].apply(limpiar_texto)
cs = cs[cs["sumilla"].str.len() >= 40]     # ← descarta sumillas vacías o triviales (<40 chars)
print(f"Sumillas con entidades HTML corregidas: {n_html:,}")
print(f"Con sumilla útil (≥40 chars): {len(cs):,}")
""")

# ───────────────────────────── Bloque 4 ─────────────────────────────
md(r"""## 3. Formato de instrucción (Alpaca) y ajuste supervisado

El ajuste por instrucción (SFT) entrena al modelo a producir una salida dado un prompt estructurado. Usamos la plantilla **Alpaca**, la misma de Valerio et al. (2024) para comparabilidad:

| Campo | Contenido | Origen |
|---|---|---|
| `instruction` | Rol del modelo + tarea | fijo |
| `input` | Pretensión + Sala + tipo de recurso + tipo de resolución | metadatos |
| `output` | Sumilla doctrinal | `abstract` |

**Nota sobre la pérdida (loss).** En SFT solo los tokens del `output` contribuyen a la función de pérdida; el prompt (`instruction` + `input`) se enmascara. Así el modelo aprende a *generar* la sumilla, no a repetir el prompt.

**Hiperparámetro de longitud.** `max_seq_len = 2 048`. Filtramos los ejemplos cuyo prompt completo (instruction + input + output) exceda esa ventana, porque se truncarían y perderían la sumilla objetivo.""")
py(r"""INSTRUCCION = ("Eres un asistente jurídico experto en jurisprudencia de la Corte Suprema del Perú. "
               "Redacta la sumilla doctrinal de la resolución descrita, en el estilo formal de una casación.")

def construir_input(fila):
    partes = []
    if isinstance(fila["metadata_pretension"], str) and fila["metadata_pretension"].strip():
        partes.append(f"Pretensión: {fila['metadata_pretension'].strip()}")
    if isinstance(fila["metadata_sala_suprema"], str) and fila["metadata_sala_suprema"].strip():
        partes.append(f"Sala: {fila['metadata_sala_suprema'].strip()}")
    if isinstance(fila["metadata_casacion"], str) and fila["metadata_casacion"].strip():
        partes.append(f"Tipo de recurso: {fila['metadata_casacion'].strip()}")
    if isinstance(fila["metadata_tipo_resolucion"], str) and fila["metadata_tipo_resolucion"].strip():
        partes.append(f"Tipo de resolución: {fila['metadata_tipo_resolucion'].strip()}")
    return "\n".join(partes)

cs["instruction"] = INSTRUCCION
cs["input"] = cs.apply(construir_input, axis=1)
cs["output"] = cs["sumilla"]
cs = cs[cs["input"].str.len() > 0]     # ← exige al menos un metadato en el input
print(f"Con input no vacío: {len(cs):,}")
print("\n── Ejemplo de registro Alpaca ──")
ej = cs.iloc[0]
print("instruction:", ej['instruction'][:90], "...")
print("input:\n", ej['input'])
print("output:", ej['output'][:200], "...")
""")

# ───────────────────────────── Bloque 5 ─────────────────────────────
md(r"""## 4. Control de longitud por tokens de Qwen2.5

Formateamos el prompt completo y medimos su longitud en tokens de Qwen2.5. Descartamos los que exceden 2 048. Reportamos el embudo de retención (cuántos ejemplos sobreviven cada filtro), que es una tabla estándar en papers de recursos.""")
py(r"""from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B")

PLANTILLA = "### Instrucción:\n{instruction}\n\n### Entrada:\n{input}\n\n### Respuesta:\n{output}"
def formatear(f):
    return PLANTILLA.format(instruction=f["instruction"], input=f["input"], output=f["output"])

cs["texto_completo"] = cs.apply(formatear, axis=1)
# ← Tokenización por lotes (rápida, tokenizer Rust)
long_tok = np.array([len(ids) for ids in tok(cs["texto_completo"].tolist(), add_special_tokens=False)["input_ids"]])
cs["n_tokens"] = long_tok

MAX_TOK = 2048
antes = len(cs)
cs_final = cs[cs["n_tokens"] <= MAX_TOK].copy()
print(f"Longitud de prompt completo (tokens Qwen): media {long_tok.mean():.0f}, "
      f"mediana {np.median(long_tok):.0f}, p95 {np.percentile(long_tok,95):.0f}, max {long_tok.max():,}")
print(f"Descartados por exceder {MAX_TOK} tokens: {antes-len(cs_final):,} ({(antes-len(cs_final))/antes:.1%})")
print(f"Corpus de instrucción final: {len(cs_final):,}")
""")

# ───────────────────────────── Bloque 6 ─────────────────────────────
md(r"""### 4.1 Embudo de retención (figura)""")
py(r"""etapas = ["Corte Suprema\n(bruto)", "Sumilla útil\n(≥40)", "Input no vacío",
          f"≤ {MAX_TOK} tokens\n(final)"]
valores = [len(df[df.subcorpus=="Corte Suprema"]),
           (df[df.subcorpus=="Corte Suprema"]["abstract"].fillna("").str.strip().str.len() >= 40).sum(),
           len(cs), len(cs_final)]
fig, ax = plt.subplots(figsize=(8.4, 3.8))
barras = ax.bar(etapas, valores, color=[COLOR_GRIS, COLOR_ACC, COLOR_ACC, COLOR_CS])
for b, v in zip(barras, valores):
    ax.text(b.get_x()+b.get_width()/2, v+400, f"{v:,}", ha="center", fontsize=10)
ax.set_ylabel("Número de resoluciones")
ax.set_title("Embudo de curación del corpus de instrucción (Corte Suprema)")
ax.set_ylim(0, max(valores)*1.15)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
fig.savefig(RUTA_FIG / "nb01_embudo.png")
plt.show()
""")

# ───────────────────────────── Bloque 7 ─────────────────────────────
md(r"""## 5. Partición train / val / test

Partición 80 / 10 / 10 con semilla fija, **estratificada por presencia de citas normalizadas** para que los ejemplos con *gold* de citas queden balanceados entre particiones. Se registra también el año, por si se prefiere un *split* temporal (train ≤ 2022, test 2024–2025) en experimentos de generalización fuera de distribución.""")
py(r"""from sklearn.model_selection import train_test_split
cs_final["tiene_gold"] = cs_final["citas_norm"].str.len() > 0

tmp, test = train_test_split(cs_final, test_size=0.10, random_state=SEMILLA, stratify=cs_final["tiene_gold"])
train, val = train_test_split(tmp, test_size=1/9, random_state=SEMILLA, stratify=tmp["tiene_gold"])
for nombre, part in [("train", train), ("val", val), ("test", test)]:
    part_ = part.copy(); part_["split"] = nombre
    if nombre == "train": partes = [part_]
    else: partes.append(part_)
cs_split = pd.concat(partes)
print(cs_split["split"].value_counts().reindex(["train","val","test"]).to_string())
print(f"\nProporción con gold de citas por split:")
print((cs_split.groupby("split")["tiene_gold"].mean()*100).round(1).to_string())
""")

# ───────────────────────────── Bloque 8 ─────────────────────────────
md(r"""## 6. Exportación del corpus de instrucción

Guardamos el JSONL con los campos Alpaca más metadatos de trazabilidad (ID, split, año, n_tokens). Además una muestra reproducible de 5 000 ejemplos (semilla 3407) para iterar rápido.""")
py(r"""COLS = ["ID", "split", "anio", "n_tokens", "instruction", "input", "output"]
ruta_full = RUTA_PROC / "corte_suprema_alpaca.jsonl"
cs_split[COLS].to_json(ruta_full, orient="records", lines=True, force_ascii=False)
print(f"✔ {ruta_full.name}: {len(cs_split):,} ejemplos ({ruta_full.stat().st_size/1e6:.1f} MB)")

muestra = cs_split[cs_split.split=="train"].sample(min(5000, (cs_split.split=="train").sum()), random_state=SEMILLA)
ruta_m = RUTA_PROC / "corte_suprema_alpaca_muestra5000.jsonl"
muestra[COLS].to_json(ruta_m, orient="records", lines=True, force_ascii=False)
print(f"✔ {ruta_m.name}: {len(muestra):,} ejemplos (iteración rápida)")
""")

# ───────────────────────────── Bloque 9 ─────────────────────────────
md(r"""## 7. Gold de citas

El campo `metadata_norma_derecho` trae las citas de cada resolución como `"Nombre de norma (dispositivo) : artículo"`. Ya lo parseamos en el NB00 a tuplas `(norma, artículo)`. Ahora:

1. **Normalizamos** el nombre de la norma a una clave canónica (paso ligero; el Sprint 1 usará el normalizador completo de `vigencia.py` y el grafo).
2. **Marcamos** las normas sensibles a la vigencia (previsionales y otras muy modificadas), que son el escenario de mayor valor para la verificación.
3. **Estructuramos** el gold por resolución.""")
py(r"""# ← Normalización ligera de nombres de norma (canónica para cruce futuro con el KG)
ABREV = {
    r"\bd\.?\s*sup\.?\b": "DECRETO SUPREMO", r"\bd\.?\s*s\.?\b": "DECRETO SUPREMO",
    r"\bd\.?\s*leg\.?\b": "DECRETO LEGISLATIVO", r"\bd\.?\s*ley\b": "DECRETO LEY",
    r"\bd\.?\s*urg\.?\b": "DECRETO DE URGENCIA", r"\br\.?\s*m\.?\b": "RESOLUCION MINISTERIAL",
    r"\bley\b": "LEY", r"\bc[óo]digo\b": "CODIGO", r"\bconstituci[óo]n\b": "CONSTITUCION",
}
def normalizar(nombre):
    t = unicodedata.normalize("NFKC", str(nombre)).upper().strip()
    t = re.sub(r"\s+", " ", t)
    for pat, rep in ABREV.items():
        t = re.sub(pat, rep, t, flags=re.I)
    return t.strip()

# ← Normas sensibles a vigencia (previsionales / laborales muy modificadas)
VIGENCIA_SENSIBLE = {"19990","25967","23908","25009","18846","26790","20530","24041","728","892"}
def es_sensible(nombre):
    return bool(re.search(r"\b(" + "|".join(VIGENCIA_SENSIBLE) + r")\b", str(nombre)))

gold = []
for _, fila in cs_split.iterrows():
    citas = fila["citas_norm"]
    if not citas:
        continue
    gold.append({
        "ID": fila["ID"], "split": fila["split"], "anio": int(fila["anio"]) if pd.notna(fila["anio"]) else None,
        "n_citas": len(citas),
        "citas": [{"norma_original": n, "norma_norm": normalizar(n), "articulo": a,
                   "vigencia_sensible": es_sensible(n)} for n, a in citas],
    })
print(f"Resoluciones con gold de citas: {len(gold):,}")
tot_citas = sum(g["n_citas"] for g in gold)
sensibles = sum(1 for g in gold for c in g["citas"] if c["vigencia_sensible"])
print(f"Citas totales: {tot_citas:,} | promedio {tot_citas/len(gold):.1f} por resolución")
print(f"Citas sensibles a vigencia: {sensibles:,} ({sensibles/tot_citas:.1%})")
""")

# ───────────────────────────── Bloque 10 ────────────────────────────
md(r"""### 7.1 Distribución del gold y guardado""")
py(r"""normas_norm = Counter(normalizar(n) for g in gold for c in g["citas"] for n in [c["norma_original"]])
print(f"Normas distintas (normalizadas): {len(normas_norm):,}")

# ← Distribución del número de citas por resolución
n_citas_por_res = [g["n_citas"] for g in gold]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].hist(np.clip(n_citas_por_res, 0, 8), bins=range(1,10), color=COLOR_CS, align="left", rwidth=0.85)
axes[0].set_title("Citas por resolución (gold)"); axes[0].set_xlabel("nº de citas"); axes[0].set_ylabel("resoluciones")
top = pd.Series(dict(normas_norm.most_common(10)))
axes[1].barh(top.index[::-1], top.values[::-1], color=COLOR_ACC)
axes[1].set_title("Normas más citadas (gold normalizado)"); axes[1].set_xlabel("nº de citas")
fig.savefig(RUTA_FIG / "nb01_gold_dist.png")
plt.show()

ruta_gold = RUTA_PROC / "gold_citas_corte_suprema.jsonl"
with open(ruta_gold, "w", encoding="utf-8") as f:
    for g in gold:
        f.write(json.dumps(g, ensure_ascii=False) + "\n")
print(f"✔ {ruta_gold.name}: {len(gold):,} resoluciones con gold ({ruta_gold.stat().st_size/1e6:.1f} MB)")
""")

# ───────────────────────────── Bloque 11 ────────────────────────────
md(r"""## 8. Solape prosa ↔ gold: validación cruzada de la señal

Comprobamos cuántas resoluciones con gold normalizado también citan la norma en la prosa de la sumilla. Un solape alto valida que el gold es coherente con lo que el modelo verá al generar, y sostiene la tarea de extracción de citas (T4).""")
py(r"""idx_gold = set(g["ID"] for g in gold)
con_gold = cs_split[cs_split["ID"].isin(idx_gold)]
solape = con_gold["cita_en_sumilla"].mean()
print(f"Resoluciones con gold que además citan en prosa la sumilla: {solape:.1%}")

resumen = pd.DataFrame({
    "métrica": ["Corpus instrucción (final)", "  train", "  val", "  test",
                "Resoluciones con gold de citas", "Citas totales (gold)",
                "Normas distintas", "Citas sensibles a vigencia", "Solape prosa↔gold"],
    "valor": [f"{len(cs_split):,}", f"{(cs_split.split=='train').sum():,}",
              f"{(cs_split.split=='val').sum():,}", f"{(cs_split.split=='test').sum():,}",
              f"{len(gold):,}", f"{tot_citas:,}", f"{len(normas_norm):,}",
              f"{sensibles:,} ({sensibles/tot_citas:.1%})", f"{solape:.1%}"],
})
display(resumen)
resumen.to_csv(RUTA_PROC / "nb01_resumen_sprint0.csv", index=False)
""")

# ───────────────────────────── Bloque 12 ────────────────────────────
md(r"""## 9. Conclusiones del Sprint 0

**Corpus de instrucción.** Corte Suprema entrega un corpus de instrucción en formato Alpaca, con control de longitud por tokens de Qwen2.5, partición estratificada y una muestra rápida de 5 000. Es la materia prima de la tarea de generación (T1) y del ajuste QLoRA (Sprint 2).

**Gold de citas.** El campo `metadata_norma_derecho` produce un gold de citas por resolución, normalizado y con marca de sensibilidad a la vigencia, sin anotación manual. Es la verdad de referencia de la tarea de extracción y verificación de citas (T4) y el núcleo de la medición de alucinación.

**Lo que sigue.**
- **Sprint 1:** portar `vigencia.py` y cruzar cada norma del gold con el grafo nacional para resolver existencia y estado de vigencia (la capa 3).
- **Sprint 2:** ajuste QLoRA de Qwen2.5-7B y Llama-3.2-1B sobre este corpus.

Todos los artefactos quedan en `data/processed/` y las figuras en `figures/`.
""")

nb["cells"] = celdas
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
salida = Path(__file__).resolve().parent / "NB01-curacion-y-gold-citas.ipynb"
nbf.write(nb, salida)
print("Escrito:", salida)

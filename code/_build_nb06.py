"""Builder del NB06: aumento del corpus con contexto normativo recuperado (RAG training data).
Ejecutar: python code/_build_nb06.py → escribe code/NB06-rag-augment.ipynb
"""
import nbformat as nbf
from pathlib import Path
nb = nbf.v4.new_notebook(); celdas=[]
def md(s): celdas.append(nbf.v4.new_markdown_cell(s))
def py(s): celdas.append(nbf.v4.new_code_cell(s))

md(r"""# NB06 — Aumento del corpus con contexto normativo recuperado

El `input` original (pretensión, sala y tipo) está subespecificado, y de ahí el techo bajo en métricas de forma. Anclando la entrada en normas reales recuperadas, el modelo pasa de adivinar a redactar con contexto. Es lo que lleva la normativa, hasta ahora solo presente en la verificación, también a la generación.

**Entradas:** `corte_suprema_alpaca.jsonl` (NB01) · colección ChromaDB de sumillas normativas embebidas con `bge-m3-legal-pe` · el propio embedding para codificar las consultas.

**Produce:** `corte_suprema_alpaca_rag.jsonl`, el mismo corpus con el `input` enriquecido.

**Nota honesta.** El corpus normativo es mayoritariamente administrativo. La recuperación funciona en materias administrativas y tributarias, y es más débil en civil y familia, regidas por códigos que no siempre figuran como norma individual. Se reporta como limitación.
""")

md(r"""## 1. Cargar embedding y colección normativa""")
py(r"""import json, warnings, time
from pathlib import Path
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
warnings.filterwarnings("ignore")

RUTA_PROC = Path("..").resolve()/"data"/"processed"
RUTA_KG_OLD = Path("{KG_BASE}/old")
EMB = str(RUTA_KG_OLD/"models"/"bge-m3-legal-pe-merged")

emb = SentenceTransformer(EMB, device="cuda")
col = chromadb.PersistentClient(path=str(RUTA_KG_OLD/"data"/"vectordb")).get_collection("sumillas_512k_ft")
print(f"Embedding legal cargado | colección normativa: {col.count():,} sumillas")
""")

md(r"""## 2. Cargar el corpus y construir las consultas

La consulta de recuperación es la **pretensión** (el reclamo jurídico), que es lo disponible tanto en entrenamiento como en inferencia. Evita fuga de información (no se usa la sumilla objetivo para recuperar).""")
py(r"""datos = [json.loads(l) for l in open(RUTA_PROC/"corte_suprema_alpaca.jsonl", encoding="utf-8")]
print(f"Ejemplos: {len(datos):,}")

def consulta_de(r):
    # ← extrae la pretensión del input; si no hay, usa el input completo
    for linea in r["input"].split("\n"):
        if linea.lower().startswith("pretensión"):
            return linea.split(":",1)[1].strip()
    return r["input"].replace("\n", " ")
consultas = [consulta_de(r) for r in datos]
print("Ejemplo de consulta:", consultas[0])
""")

md(r"""## 3. Recuperar top-3 normas por casación

Encodeamos todas las consultas por lotes y consultamos ChromaDB. Deduplicamos las sumillas repetidas.""")
py(r"""TOP_K = 3
t0 = time.time()
vec = emb.encode(consultas, normalize_embeddings=True, batch_size=128, show_progress_bar=False)
print(f"Consultas encodeadas en {time.time()-t0:.0f}s")

recuperados = []
LOTE = 500
for i in range(0, len(vec), LOTE):
    res = col.query(query_embeddings=vec[i:i+LOTE].tolist(), n_results=TOP_K+2)
    for docs in res["documents"]:
        vistos, top = set(), []
        for d in docs:                       # ← dedup por texto
            k = d[:80]
            if k not in vistos:
                vistos.add(k); top.append(d.strip())
            if len(top) == TOP_K: break
        recuperados.append(top)
print(f"Recuperación completa en {time.time()-t0:.0f}s | {len(recuperados):,} casaciones")
""")

md(r"""## 4. Construir el input enriquecido y guardar

El nuevo `input` conserva los metadatos y añade el bloque de contexto normativo recuperado. El `output` (la sumilla) no cambia.""")
py(r"""import html, re
def limpiar(t):
    return re.sub(r"\s+", " ", html.unescape(str(t))).strip()   # ← &ordm; → º, colapsa espacios
def input_enriquecido(r, normas):
    ctx = "\n".join(f"{i+1}. {limpiar(n)[:220]}" for i, n in enumerate(normas))
    return (r["input"] + "\n\nContexto normativo recuperado:\n" + ctx)

salida = []
for r, normas in zip(datos, recuperados):
    salida.append({**r, "input": input_enriquecido(r, normas), "input_original": r["input"]})

ruta = RUTA_PROC/"corte_suprema_alpaca_rag.jsonl"
with open(ruta, "w", encoding="utf-8") as f:
    for s in salida:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")
print(f"✔ {ruta.name}: {len(salida):,} ejemplos ({ruta.stat().st_size/1e6:.1f} MB)")

# ← Ejemplo antes/después
ej = salida[0]
print("\n── INPUT ORIGINAL ──\n", ej["input_original"])
print("\n── INPUT ENRIQUECIDO ──\n", ej["input"][:700])
""")

md(r"""## 5. Estadística de longitud (verificar que cabe en la ventana)""")
py(r"""from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
import numpy as np
def largo(r):
    t = f"### Instrucción:\n{r['instruction']}\n\n### Entrada:\n{r['input']}\n\n### Respuesta:\n{r['output']}"
    return len(tok(t, add_special_tokens=False)["input_ids"])
muestra = np.random.default_rng(3407).choice(len(salida), 2000, replace=False)
largos = [largo(salida[i]) for i in muestra]
print(f"Longitud con contexto (tokens): media {np.mean(largos):.0f}, p95 {np.percentile(largos,95):.0f}, max {np.max(largos)}")
print(f"Caben en 2048: {np.mean(np.array(largos)<=2048):.1%}")
""")

md(r"""## 6. Conclusión

El corpus aumentado `corte_suprema_alpaca_rag.jsonl` trae, por cada casación, contexto normativo recuperado de las 606 K normas del ejecutivo/legislativo. Es el insumo de la generación anclada (RAG).

**Para Colab:** subir únicamente `corte_suprema_alpaca_rag.jsonl`. El notebook `COLAB-reentreno-rag.ipynb` lo entrena.
""")

nb["cells"]=celdas
nb["metadata"]={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"},"language_info":{"name":"python"}}
p=Path(__file__).resolve().parent/"NB06-rag-augment.ipynb"; nbf.write(nb,p); print("Escrito:",p)

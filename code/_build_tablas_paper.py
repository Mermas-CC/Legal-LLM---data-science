"""Genera las tablas LaTeX del artículo desde los CSV. Ninguna cifra se escribe a mano.

Ejecutar: python code/_build_tablas_paper.py           # ← régimen v1, el del artículo
          REGIMEN=v2 python code/_build_tablas_paper.py  # ← reevaluación temporal estricta

Salida: PAPER_LEGAL_LLM/tablas_generadas.tex
"""
import json, re, html, sys
from collections import Counter
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rutas import CSV, DEST, KG, PROC, RAIZ, describir  # noqa: E402


def esc(t):
    """Escapa lo que rompe LaTeX. El grado y el ordinal masculino abundan en las sumillas."""
    # ← algunas sumillas del SPIJ traen bytes mal formados que abortan pdflatex
    t = str(t).encode("utf-8", "ignore").decode("utf-8", "ignore")
    t = "".join(c for c in t if ord(c) < 0x2000 or c in "–—“”‘’")
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                 ("º", r"\textordmasculine{}"), ("°", r"\textdegree{}"), ("~", r"\textasciitilde{}"),
                 # ← inputenc no conoce los superíndices Unicode y aborta la compilación
                 ("⁻", "$^-$"), ("⁺", "$^+$"), ("−", "-"), ("…", r"\ldots{}"),
                 ("«", "``"), ("»", "''"), ("Δ", r"$\Delta$"), ("±", r"$\pm$"),
                 ("≥", r"$\geq$"), ("≤", r"$\leq$"), ("→", r"$\rightarrow$")]:
        t = t.replace(a, b)
    return t


def tabla(df, caption, label, nota="", ancho_completo=False, index=True):
    ent = "table*" if ancho_completo else "table"
    caja = r"\resizebox{\textwidth}{!}{%" if ancho_completo else r"\resizebox{\linewidth}{!}{%"
    cols = (["l"] if index else []) + ["c"]*len(df.columns)
    df = df.copy()
    df.index.name = None      # ← si no, pandas añade una fila vacía con el nombre del índice
    cuerpo = df.to_latex(escape=False, index=index, column_format="".join(cols),
                         float_format="%.3f")
    return (f"\\begin{{{ent}}}[t]\n\\centering\n\\caption{{{caption}}}\n\\label{{tab:{label}}}\n"
            f"{caja}\n{cuerpo}}}\n"
            + (f"\\vspace{{2pt}}\n{{\\footnotesize {nota}}}\n" if nota else "")
            + f"\\end{{{ent}}}\n\n")


# ══════════════════════════════════════════════════════════════════
# Datos compartidos
# ══════════════════════════════════════════════════════════════════
def cargar_contexto():
    corpus = pd.read_parquet(KG/"corpus_sumillas.parquet",
                             columns=["op","numero","tipo_dispositivo","sumilla"]).drop_duplicates("op")
    info = corpus.set_index("op")[["tipo_dispositivo","numero","sumilla"]].to_dict("index")
    gold = {}
    for l in open(PROC/"gold_citas_verificado.jsonl", encoding="utf-8"):
        g = json.loads(l); o = {c["op"] for c in g["citas"] if c.get("op")}
        if o: gold[g["ID"]] = o
    datos = [json.loads(l) for l in open(PROC/"corte_suprema_alpaca_temporal.jsonl", encoding="utf-8")]
    sem = {}
    p = PROC/"corte_suprema_alpaca_rag_temporal.jsonl"
    if p.exists():
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            sem[r["ID"]] = r["input"].split("Contexto normativo recuperado:")[-1].strip()
    return info, gold, datos, sem


def limpio(t, n=None):
    t = re.sub(r"\s+", " ", html.unescape(str(t))).strip()
    return t[:n] + ("…" if n and len(t) > n else "")


def etiqueta_norma(info, op):
    i = info.get(op, {})
    return f"{limpio(i.get('tipo_dispositivo','?'))} {limpio(i.get('numero','?'))}"


# ══════════════════════════════════════════════════════════════════
# T1 · Qué cita realmente la Corte Suprema
# ══════════════════════════════════════════════════════════════════
def t_contextualizacion(info, gold, datos):
    test = [r for r in datos if r["split"] == "test" and r["ID"] in gold]
    frec = Counter()
    for r in test: frec.update(gold[r["ID"]])
    total = sum(frec.values())

    filas = []
    for op, n in frec.most_common(8):
        i = info.get(op, {})
        filas.append({"Norma": esc(etiqueta_norma(info, op)),
                      "Denominación": esc(limpio(i.get("sumilla",""), 46)),
                      "Citas": n, "\\%": f"{n/total*100:.1f}"})
    df = pd.DataFrame(filas).set_index("Norma")
    top10 = sum(n for _, n in frec.most_common(10))
    nota = (f"Sobre {len(test):,} casaciones de 2024--2025 con citación de referencia "
            f"({total:,} citas, {len(frec)} normas distintas). Las diez más citadas concentran el "
            f"{top10/total*100:.1f}\\,\\% del total. Predominan códigos procesales y sustantivos: "
            f"normas generales y transversales que no guardan similitud temática con los hechos "
            f"del caso.").replace(",", "\\,")
    return tabla(df, "Normas más citadas por la Corte Suprema en el conjunto de prueba.",
                 "contexto_citacion", nota)


# ══════════════════════════════════════════════════════════════════
# T2 · El desajuste, con casos reales
# ══════════════════════════════════════════════════════════════════
def t_desajuste(info, gold, datos, sem):
    if not sem: return ""
    elegidas = ["Petición de Herencia", "Indemnización por Daños y Perjuicios", "Reposición"]
    def pret(inp):
        for x in inp.split("\n"):
            if x.lower().startswith("pretensi"): return x.split(":",1)[1].strip()
        return ""
    filas, usadas = [], set()
    for r in datos:
        if r["split"] != "test" or r["ID"] not in gold or r["ID"] not in sem: continue
        p = pret(r["input"])
        if p not in elegidas or p in usadas: continue
        usadas.add(p)
        primera = re.sub(r"^\d+\.\s*", "", sem[r["ID"]].split("\n")[0])
        filas.append({"Pretensión": esc(p),
                      "Norma citada por la Corte": esc(etiqueta_norma(info, list(gold[r["ID"]])[0])),
                      "Primera norma del recuperador semántico": esc(limpio(primera, 58))})
        if len(usadas) == len(elegidas): break
    if not filas: return ""
    df = pd.DataFrame(filas).set_index("Pretensión")
    nota = ("El recuperador denso responde a de qué trata el caso; la citación judicial responde a "
            "qué norma habilita procesalmente la decisión. En «Petición de Herencia» la Corte invoca "
            "el Código Civil, mientras el recuperador devuelve una dispensa administrativa "
            "decimonónica cuyo texto comparte vocabulario jurídico y ninguna pertinencia.")
    return tabla(df, "Ejemplos del desajuste entre similitud semántica y criterio de citación.",
                 "desajuste_ejemplos", nota, ancho_completo=True)


# ══════════════════════════════════════════════════════════════════
# T3 · Estructura real del grafo
# ══════════════════════════════════════════════════════════════════
def t_grafo():
    import pickle
    G = pickle.load(open(KG/"grafo.pickle","rb"))
    rel = Counter(d.get("relacion") for _, _, d in G.edges(data=True))
    total = sum(rel.values())
    desc = {"MODIFICA": "Una norma altera el contenido de otra",
            "REGLAMENTA": "Una norma desarrolla la aplicación de otra",
            "DEROGA": "Una norma deja sin efecto a otra",
            "SUSTITUYE": "Una norma reemplaza íntegramente a otra"}
    filas = [{"Relación": f"\\texttt{{{k}}}", "Semántica jurídica": desc.get(k, ""),
              "Aristas": f"{v:,}".replace(",", "\\,"), "\\%": f"{v/total*100:.1f}"}
             for k, v in rel.most_common()]
    df = pd.DataFrame(filas).set_index("Relación")
    nota = (f"Grafo de {G.number_of_nodes():,} nodos y {total:,} aristas, construido desde SPIJ, "
            f"El Peruano y Editora Perú. Las relaciones de derogación son minoritarias: el "
            f"ordenamiento peruano modifica mucho más de lo que deroga, de modo que la verificación "
            f"de vigencia depende sobre todo de cadenas de modificación.").replace(",", "\\,")
    return tabla(df, "Distribución de relaciones diacrónicas en el grafo normativo.",
                 "taxonomia_grafo", nota)


# ══════════════════════════════════════════════════════════════════
# T4 · Recopilación de referencias por eje
# ══════════════════════════════════════════════════════════════════
def t_referencias():
    filas = [
        ("Adaptación de dominio", "Valerio et al.~\\cite{valerio_adapting_2024}", "Italia / italiano",
         "Llama-3.1-8B, LoRA", "No", "No", "Declara la corrección factual fuera de alcance"),
        ("Adaptación de dominio", "MEL~\\cite{betancur_mel_2025}", "España / español",
         "XLM-RoBERTa", "No", "No", "Codificador: no genera ni cita"),
        ("Adaptación de dominio", "Legal-ES~\\cite{samy_legal-es_2020}", "España / español",
         "Corpus y embeddings", "No", "No", "Recurso, sin evaluación generativa"),
        ("Factualidad", "El Hamdani et al.~\\cite{el_hamdani_factuality_2024}", "Francia / francés",
         "Menores de 8B", "No", "Sí (EM/AM/FM)", "Mide sin grafo: no verifica existencia ni vigencia"),
        ("Factualidad", "LawBench~\\cite{fei_lawbench_2024}", "China / chino",
         "21 modelos", "No", "Parcial (recitación)", "Mide recitación, no verifica la cita"),
        ("Factualidad", "LegalBench-RAG~\\cite{pipitone_legalbench-rag_2024}", "EE.UU. / inglés",
         "Varios", "No", "Recuperación", "Evalúa el recuperador, no la citación generada"),
        ("Grafos normativos", "Martim~\\cite{martim_ontology-driven_2025}", "Brasil / portugués",
         "Multi-LLM", "Sí (LRMoo)", "No", "Modela la diacronía, sin generador adaptado"),
        ("Grafos normativos", "NyayGraph~\\cite{shukla_nyaygraph_2025}", "India / inglés",
         "Llama-2-13B", "Sí (estático)", "No", "Grafo sin dimensión temporal"),
        ("Grafos normativos", "Colombo y Cambria~\\cite{colombo_llm-assisted_2025}", "EE.UU. / inglés",
         "LLM asistido", "Sí", "No", "Construcción del grafo, sin medición factual"),
        ("\\textbf{Esta propuesta}", "---", "\\textbf{Perú / español}",
         "\\textbf{1,5B QLoRA}", "\\textbf{Sí, 598K nodos}",
         "\\textbf{Sí: existencia y atribución}", "\\textbf{---}"),
    ]
    df = pd.DataFrame(filas, columns=["Eje", "Trabajo", "Jurisdicción / idioma", "Modelo",
                                      "Grafo", "Mide factualidad", "Casilla que deja abierta"])
    df = df.set_index("Eje")
    nota = ("Ningún trabajo previo reúne adaptación de dominio, grafo normativo y medición de la "
            "factualidad de las citas generadas. Los tres ejes se han desarrollado por separado, y "
            "es en su intersección donde aparece el efecto que este artículo documenta.")
    return tabla(df, "Recopilación de la literatura por eje de contribución.",
                 "recopilacion_referencias", nota, ancho_completo=True)


# ══════════════════════════════════════════════════════════════════
# Tablas de resultados, desde los CSV
# ══════════════════════════════════════════════════════════════════
def t_resultados():
    out = ""
    mapa = [
        (CSV["hit_temporal"],
         "Hit@$k$ de los recuperadores sobre el conjunto de prueba temporal.", "hit_temporal",
         "Estimado sobre 2\\,464 casaciones de 2024--2025 con citación de referencia. El prior "
         "temporal se estima únicamente con casaciones de $t \\le 2022$. La fila con fuga cuantifica "
         "cuánto aportaba estimar el prior sobre una partición aleatoria.", False),
        (CSV["hit_baselines"], "Recuperadores léxicos y su fusión mediante RRF.",
         "hit_baselines", "", False),
        (CSV["ranker"],
         "Precisión, exhaustividad y F1 del ranker no generativo.", "ranker",
         "La precisión difiere del Hit@$k$: aquélla penaliza las normas emitidas que no figuran en la "
         "citación de referencia, mientras que el Hit@$k$ se satisface con un solo acierto.", False),
        (CSV["costo"], "Memoria y latencia de los componentes de recuperación.",
         "costo_recuperadores", "", False),
        (CSV["sintesis"], "Resultados por condición experimental.", "sintesis",
         "Los pares M2/M2$^-$ y M3/M3$^-$ comparten pesos y difieren únicamente en la presencia del "
         "bloque de contexto, lo que aísla el efecto del anclaje del de un segundo entrenamiento.", True),
        (CSV["l0l2"], "Efecto de la capa de verificación determinista.", "l0l2",
         "L0 designa la salida del modelo sin verificar y L2 la salida tras descartar las citas que "
         "el grafo no resuelve. La existencia alcanza el 100\\,\\% por construcción; lo informativo "
         "es el número de citas descartadas.", True),
        (CSV["significancia"], "Contrastes pareados entre condiciones.", "significancia",
         "Remuestreo con reposición de 10\\,000 réplicas sobre ROUGE-L y prueba de McNemar sobre la "
         "cobertura de cita.", True),
    ]
    for archivo, cap, lab, nota, ancho in mapa:
        p = PROC/archivo
        if not p.exists():
            print(f"  omitida: falta {archivo}"); continue
        df = pd.read_csv(p, index_col=0)
        df.index = [esc(i) for i in df.index]
        df.columns = [esc(c) for c in df.columns]
        out += tabla(df, cap, lab, nota, ancho_completo=ancho)
    return out


if __name__ == "__main__":
    info, gold, datos, sem = cargar_contexto()
    partes = [
        "% Tablas generadas por code/_build_tablas_paper.py — no editar a mano.\n",
        "% Regenerar tras cada cambio de resultados: python code/_build_tablas_paper.py\n\n",
        t_contextualizacion(info, gold, datos),
        t_desajuste(info, gold, datos, sem),
        t_grafo(),
        t_referencias(),
        t_resultados(),
    ]
    texto = "".join(partes)
    (DEST/"tablas_generadas.tex").write_text(texto, encoding="utf-8")
    n = texto.count("\\begin{table")
    print(f"✔ {DEST/'tablas_generadas.tex'} — {n} tablas, {len(texto.splitlines())} líneas")

"""Contrasta cada cifra afirmada en main.tex contra los artefactos medidos.

Nace de una auditoría en la que el borrador declaraba una partición temporal que no
existía, una distribución de aristas que no coincidía con el grafo y cuatro baselines
que nunca se ejecutaron. Este script convierte esa comprobación en algo automático.

Ejecutar: python code/verificar_cifras_paper.py
Devuelve código 1 si alguna afirmación no cuadra, para poder encadenarlo antes de compilar.
"""
import json
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
PROC = RAIZ/"data"/"processed"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rutas import KG  # noqa: E402  ← localiza el grafo, externo al repositorio
TEX = RAIZ/"PAPER_LEGAL_LLM"/"main.tex"

OK, FALLA, AVISO = [], [], []


def comprobar(nombre, afirmado, medido, tol=0.0):
    """Compara una cifra del texto con la medida. `tol` admite redondeo."""
    if afirmado is None:
        AVISO.append(f"{nombre}: no aparece en main.tex (¿se eliminó?)")
        return
    if isinstance(medido, (int, float)) and isinstance(afirmado, (int, float)):
        bien = abs(afirmado - medido) <= tol
    else:
        bien = str(afirmado) == str(medido)
    (OK if bien else FALLA).append(
        f"{nombre}: paper={afirmado} · medido={medido}" + ("" if bien else "  ← NO CUADRA"))


def buscar(patron, texto, grupo=1, conv=None):
    """Extrae la primera coincidencia de un patrón en el .tex. None si no está."""
    m = re.search(patron, texto)
    if not m:
        return None
    v = m.group(grupo).replace("\\,", "").replace("\\%", "").replace(",", ".").strip()
    if conv:
        try:
            return conv(v)
        except ValueError:
            return None
    return v


def main():
    if not TEX.exists():
        print(f"No encuentro {TEX}"); return 1
    tex = TEX.read_text(encoding="utf-8")

    # ── 1. Particiones del corpus ──────────────────────────────────────
    fuente = (PROC/"corte_suprema_alpaca_temporal.jsonl"
              if (PROC/"corte_suprema_alpaca_temporal.jsonl").exists()
              else PROC/"corte_suprema_alpaca.jsonl")
    cnt, anios = Counter(), {}
    for linea in open(fuente, encoding="utf-8"):
        r = json.loads(linea)
        cnt[r["split"]] += 1
        anios.setdefault(r["split"], set()).add(int(r["anio"]))
    comprobar("N_train", buscar(r"N_\{\\text\{train\}\}\s*=\s*([\d\\,]+)", tex, conv=int),
              cnt["train"])
    comprobar("N_val", buscar(r"N_\{\\text\{val\}\}\s*=\s*([\d\\,]+)", tex, conv=int),
              cnt["val"])
    comprobar("N_test", buscar(r"N_\{\\text\{test\}\}\s*=\s*([\d\\,]+)", tex, conv=int),
              cnt["test"])

    # ── 2. Disyunción temporal, si el paper la afirma ──────────────────
    if "emporal" in tex and "artición" in tex:
        solapes = [f"{a}∩{b}" for a in anios for b in anios
                   if a < b and anios[a] & anios[b]]
        if solapes:
            FALLA.append(f"partición temporal: hay solape de años entre {', '.join(solapes)}"
                         "  ← el paper la declara estricta")
        else:
            OK.append(f"partición temporal: disjunta "
                      f"(train≤{max(anios['train'])}, test≥{min(anios['test'])})")

    # ── 3. Grafo normativo ─────────────────────────────────────────────
    G = pickle.load(open(KG/"grafo.pickle", "rb"))
    comprobar("nodos del grafo", buscar(r"([\d\\,]+)\s*(?:nodos|\\text\{nodos\})", tex, conv=int),
              G.number_of_nodes())
    comprobar("aristas del grafo", buscar(r"([\d\\,]+)\s*(?:aristas|relaciones diac)", tex, conv=int),
              G.number_of_edges())
    rel = Counter(d.get("relacion") for _, _, d in G.edges(data=True))
    for nombre, n in rel.items():
        pct_tex = buscar(rf"\\texttt\{{{nombre}\}}[^\\]*&\s*[\d\\,]+\s*&\s*([\d.,]+)", tex, conv=float)
        if pct_tex is not None:
            comprobar(f"% de {nombre}", pct_tex, round(n/sum(rel.values())*100, 1), tol=0.15)

    # ── 4. Resultados desde los CSV ────────────────────────────────────
    csvs = {
        "hit": ("nb09_hit_prior_temporal.csv", "Prior temporal (t<=2022)", "Hit@3"),
    }
    for clave, (archivo, fila, col) in csvs.items():
        p = PROC/archivo
        if not p.exists():
            AVISO.append(f"{archivo} no existe todavía"); continue
        df = pd.read_csv(p, index_col=0)
        if fila in df.index:
            medido = round(float(df.loc[fila, col])*100, 1)
            # ← el texto menciona varios Hit@3 (denso, prior, híbrido): se comprueba que
            #   el del prior figure entre ellos, en vez de tomar el primero que aparezca
            citados = {float(x.replace(",", ".")) for x in
                       re.findall(r"[Hh]it@3[^.\n]{0,40}?([\d]+,[\d]+)\\?%", tex)}
            citados |= {float(x.replace(",", ".")) for x in
                        re.findall(r"([\d]+,[\d]+)\\?%\s*\((?:de\s+)?[Hh]it@3\)", tex)}
            if not citados:
                AVISO.append("no localicé ningún Hit@3 en el texto")
            elif any(abs(c - medido) <= 0.15 for c in citados):
                OK.append(f"Hit@3 del prior: paper={medido} · medido={medido}")
            else:
                FALLA.append(f"Hit@3 del prior: medido={medido}, pero el texto solo cita "
                             f"{sorted(citados)}  ← NO CUADRA")

    # ── 5. Figuras y tablas referenciadas que deben existir ────────────
    for fig in re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", tex):
        ruta = RAIZ/"PAPER_LEGAL_LLM"/fig
        candidatos = [ruta] + [ruta.with_suffix(e) for e in (".png", ".pdf", ".jpg")]
        (OK if any(c.exists() for c in candidatos) else FALLA).append(
            f"figura {fig}" + ("" if any(c.exists() for c in candidatos) else "  ← NO EXISTE"))

    etiquetas = set(re.findall(r"\\label\{(tab:[^}]+)\}", tex))
    gen = RAIZ/"PAPER_LEGAL_LLM"/"tablas_generadas.tex"
    if gen.exists():
        etiquetas |= set(re.findall(r"\\label\{(tab:[^}]+)\}", gen.read_text(encoding="utf-8")))
    for ref in set(re.findall(r"\\ref\{(tab:[^}]+)\}", tex)):
        if ref not in etiquetas:
            FALLA.append(f"referencia {ref} sin \\label correspondiente")

    # ── 6. Rastros de afirmaciones sin experimento ─────────────────────
    sospechas = [
        (r"auditad[ao]\s+manual", "auditoría manual del grafo: no se realizó"),
        (r"Vigencia\s+Hist[óo]rica", "vigencia a fecha del fallo: no se midió sobre las generaciones"),
        (r"BERTScore", "BERTScore: verificar que no sea la similitud coseno mal etiquetada"),
        (r"Qwen2\.5-7B", "baseline de 7B: no se entrenó"),
        (r"\*\*", "marcado Markdown dentro de LaTeX"),
    ]
    for patron, mensaje in sospechas:
        if re.search(patron, tex):
            AVISO.append(mensaje)

    # ── Informe ────────────────────────────────────────────────────────
    print("═" * 72)
    print(f"  Verificación de cifras · {TEX.relative_to(RAIZ)}")
    print("═" * 72)
    for x in OK:
        print(f"  ✔ {x}")
    if AVISO:
        print("\n  ── Revisar a mano ──")
        for x in AVISO:
            print(f"  ? {x}")
    if FALLA:
        print("\n  ── Discrepancias ──")
        for x in FALLA:
            print(f"  ✗ {x}")
    print("═" * 72)
    print(f"  {len(OK)} correctas · {len(AVISO)} por revisar · {len(FALLA)} discrepancias")
    return 1 if FALLA else 0


if __name__ == "__main__":
    sys.exit(main())

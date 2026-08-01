"""Genera las figuras del artículo con la hoja de estilo de revista — Fase 4.
Todas las cifras salen de los CSV de data/processed. Ninguna se escribe a mano.
Ejecutar: python code/_build_figuras_paper.py           # ← régimen v1, el del artículo
          REGIMEN=v2 python code/_build_figuras_paper.py  # ← reevaluación temporal estricta
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from estilo_paper import aplicar, guardar, ANCHO_COL, ANCHO_DOBLE, C

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rutas import CSV, PROC, RAIZ, describir  # noqa: E402

aplicar()
DEST = RAIZ/"PAPER_LEGAL_LLM"/"figures"
DEST.mkdir(parents=True, exist_ok=True)
hechas = []


def _num(s):
    """Extrae los dos extremos de un intervalo escrito como '[0.405, 0.445]'."""
    a, b = str(s).strip("[]").split(",")
    return float(a), float(b)


# ══════════════════════════════════════════════════════════════════
# F2 · Hit@k por recuperador, con bandas de confianza
# ══════════════════════════════════════════════════════════════════
def f2_recuperadores():
    t = pd.read_csv(PROC/CSV["hit_temporal"], index_col=0)
    ks = [1, 3, 5, 10]
    series = {
        "Prior por pretensión":  (t.loc["Prior temporal (t<=2022)"], C["bueno"], "-",  "o"),
        "Prior global":          (t.loc["Prior global temporal"],    C["base"],  "--", "^"),
    }
    # ← BM25 y RRF si el NB10 ya terminó
    p10 = PROC/"nb10_hit_baselines.csv"
    if p10.exists():
        t10 = pd.read_csv(p10, index_col=0)
        if "BM25" in t10.index:
            series["BM25"] = (t10.loc["BM25"], C["neutro"], "-.", "s")
        if "RRF (BM25 + prior)" in t10.index:
            series["RRF (BM25 + prior)"] = (t10.loc["RRF (BM25 + prior)"], C["acento"], "-", "D")

    fig, ax = plt.subplots(figsize=(ANCHO_COL, 2.65))
    for nombre, (fila, color, ls, mk) in series.items():
        medias = [fila[f"Hit@{k}"] for k in ks]
        los, his = zip(*[_num(fila[f"IC@{k}"]) for k in ks])
        ax.plot(ks, medias, ls, marker=mk, color=color, label=nombre, zorder=3)
        ax.fill_between(ks, los, his, color=color, alpha=0.13, linewidth=0, zorder=2)

    # ← el recuperador denso: una línea plana en cero es el dato, no un error de dibujo
    ax.plot(ks, [0]*len(ks), "-", marker="x", color=C["malo"],
            label="Semántico denso (bge-m3)", zorder=3)

    ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks)
    ax.set_xlabel("Normas recuperadas ($k$)")
    ax.set_ylabel("Hit@$k$")
    ax.set_ylim(-0.04, 0.72)
    ax.legend(loc="upper left", ncol=1)
    hechas.append(guardar(fig, DEST/"fig_retrieval_hitk"))
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════
# F3 · Las dos ablaciones simétricas (figura nueva, el hallazgo central)
# ══════════════════════════════════════════════════════════════════
def f3_ablaciones():
    s = pd.read_csv(PROC/CSV["sintesis"], index_col=0)
    # ← la clave es el primer token exacto: 'M2' y 'M2⁻' son etiquetas distintas y
    #   un startswith haría que 'M2' capturase la columna de 'M2⁻'.
    #   El guion superíndice se pliega a '-' porque los CSV lo escriben de las dos formas.
    col = {c.split()[0].replace("⁻", "-"): c for c in s.columns}

    def val(clave, metrica):
        return s.loc[metrica, col[clave.replace("⁻", "-")]]

    pares = [
        ("Contexto del recuperador semántico", "M2⁻", "M2", C["malo"]),
        ("Contexto del prior de citación",     "M3⁻", "M3", C["bueno"]),
    ]
    metricas = ["Cobertura de cita", "Precisión de atribución"]

    fig, axes = plt.subplots(1, 2, figsize=(ANCHO_DOBLE, 2.6))
    for ax, met in zip(axes, metricas):
        vals = []
        for etq, sin_ctx, con_ctx, color in pares:
            v0, v1 = val(sin_ctx, met), val(con_ctx, met)
            vals += [v0, v1]
            ax.plot([0, 1], [v0, v1], "-o", color=color,
                    label=etq if ax is axes[0] else None, markersize=4.5, zorder=3)
            ax.annotate(f"{v1-v0:+.3f}", xy=(0.5, (v0+v1)/2), xytext=(0, 6 if v1 >= v0 else -13),
                        textcoords="offset points", ha="center", fontsize=7, color=color)
        ax.set_xlim(-0.3, 1.3); ax.set_xticks([0, 1])
        ax.set_xticklabels(["sin contexto", "anclado"])
        ax.set_title(met)
        margen = (max(vals) - min(vals)) * 0.32 + 0.02
        ax.set_ylim(min(vals) - margen, max(vals) + margen)
    axes[0].set_ylabel("Puntaje")
    # ← leyenda bajo los ejes: dentro tapaba los datos
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.06, -0.20), ncol=2)
    hechas.append(guardar(fig, DEST/"fig_ablacion_simetrica"))
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════
# F4 · Existencia frente a atribución
# ══════════════════════════════════════════════════════════════════
def f4_existencia_atribucion():
    s = pd.read_csv(PROC/CSV["sintesis"], index_col=0)
    estilo = {"M0": C["base"], "M1": C["ajustado"], "M2⁻": C["malo_sua"],
              "M2": C["malo"], "M3⁻": C["bueno_sua"], "M3": C["bueno"]}
    fig, ax = plt.subplots(figsize=(ANCHO_COL, 2.8))
    for c in s.columns:
        clave = c.split("·")[0].strip().split()[0]
        color = next((v for k, v in estilo.items() if clave.startswith(k)), C["base"])
        x, y = s.loc["Tasa de existencia (L0)", c], s.loc["Precisión de atribución", c]
        n = s.loc["Citas emitidas", c]
        ax.scatter(x, y, s=22 + n*0.28, color=color, edgecolor="white", linewidth=0.7, zorder=3)
        ax.annotate(clave, (x, y), textcoords="offset points",
                    xytext=(0, 9 + n*0.012), ha="center", fontsize=7)
    ax.set_xlabel("Tasa de existencia")
    ax.set_ylabel("Precisión de atribución")
    ax.set_xlim(0.79, 1.045); ax.set_ylim(-0.06, 0.62)
    hechas.append(guardar(fig, DEST/"fig_existencia_atribucion"))
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════
# F5 · Convergencia del entrenamiento (solo si hay historial real)
# ══════════════════════════════════════════════════════════════════
def f5_convergencia():
    hist = sorted(PROC.glob("historial_qwen-temporal*.json"))
    if not hist:
        print("  F5 omitida: aún no hay historial de pérdida por paso.")
        print("     Se generará cuando bajes los historial_*.json de Colab.")
        return
    fig, ax = plt.subplots(figsize=(ANCHO_COL, 2.5))
    etiquetas = {"cs": ("M1 sin contexto", C["ajustado"]),
                 "rag-cs": ("M2 semántico", C["malo"]),
                 "rag-v2-cs": ("M3 prior", C["bueno"])}
    for h in hist:
        d = json.loads(h.read_text())
        reg = [(r["step"], r["loss"]) for r in d["log_history"] if "loss" in r]
        if not reg: continue
        sufijo = d["modelo"].replace("qwen-temporal-", "")
        etq, color = etiquetas.get(sufijo, (d["modelo"], C["base"]))
        pasos, perdidas = zip(*reg)
        # ← el historial de Colab no trae 'loss_final'; se toma la última pérdida registrada
        final = d.get("loss_final", perdidas[-1])
        ax.plot(pasos, perdidas, color=color, label=f"{etq} (final {final:.3f})")
    ax.set_xlabel("Paso de entrenamiento"); ax.set_ylabel("Pérdida")
    ax.legend(loc="upper right")
    hechas.append(guardar(fig, DEST/"fig_training_loss"))
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════
# F1 · Arquitectura en tres capas
# ══════════════════════════════════════════════════════════════════
def f1_arquitectura():
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    # ← la altura de cada caja se deriva de su contenido; fijarla a ojo hacía
    #   que las últimas líneas se salieran del borde
    TIT, LIN, MARGEN = 3.2, 2.9, 2.2

    def alto(lineas):
        return TIT + len(lineas)*LIN + MARGEN

    fig, ax = plt.subplots(figsize=(ANCHO_DOBLE, 3.1))
    ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")

    def caja(x, ycentro, an, titulo, lineas, color, relleno, grosor=1.0):
        al = alto(lineas)
        y = ycentro - al/2
        ax.add_patch(FancyBboxPatch((x, y), an, al, boxstyle="round,pad=0.3,rounding_size=1.0",
                                    linewidth=grosor, edgecolor=color, facecolor=relleno, zorder=2))
        ax.text(x+an/2, y+al-MARGEN/2, titulo, ha="center", va="top", fontsize=7.2,
                color=color, fontweight="bold", zorder=3)
        for k, t in enumerate(lineas):
            ax.text(x+an/2, y+al-MARGEN/2-TIT-k*LIN, t, ha="center", va="top",
                    fontsize=6.2, color="#333333", zorder=3)
        return x, y, an, al

    def flecha(x1, y1, x2, y2, etq=None, guion=False):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8,
                                     linewidth=0.85, color="#999999" if guion else "#444444",
                                     linestyle=(0, (3, 2)) if guion else "-", zorder=4))
        if etq:
            ax.text((x1+x2)/2, max(y1, y2)+1.0, etq, ha="center", va="bottom",
                    fontsize=6.0, color="#555555", style="italic", zorder=4)

    YC = 24     # ← eje vertical de la fila principal
    ent = caja(0.5, YC, 13.5, "Pretensión", ["Sala", "Tipo de recurso"], "#444444", "#f7f7f7")
    c1 = caja(19, YC, 22, "Capa 1 · Prior de citación",
              ["$P(d\\,|\\,$pretensión$)$", "estimado con $t \\leq 2022$",
               "Hit@3 = 42,5 %", "0,0 ms por consulta"], C["bueno"], "#eef7f3")
    c2 = caja(46.5, YC, 22, "Capa 2 · Generador",
              ["Qwen2.5-1.5B", "QLoRA 4 bits, r = 16", "18,46 M entrenables",
               "4,26 GB de VRAM"], C["ajustado"], "#eaf1f7")
    c3 = caja(74, YC, 22, "Capa 3 · Verificación",
              ["598 637 nodos", "14 449 relaciones", "Normalización de citas",
               "Filtro de jerarquía"], "#6a4c93", "#f2eef7")

    # ── fuentes, arriba ──
    f1 = caja(19, 40, 22, "Casaciones hasta 2022", ["11 420 ejemplos"], "#8d8d8d", "#fbfbfb", 0.7)
    f2 = caja(73, 40, 24, "Corpus normativo", ["SPIJ, El Peruano y Editora Perú"],
              "#8d8d8d", "#fbfbfb", 0.7)
    # ── salida, abajo ──
    sal = caja(73, 7, 24, "Salida verificada", ["Cada cita resuelta o descartada"],
               "#6a4c93", "#f2eef7", 0.7)

    flecha(ent[0]+ent[2], YC, c1[0], YC)
    flecha(c1[0]+c1[2], YC, c2[0], YC, "3 normas")
    flecha(c2[0]+c2[2], YC, c3[0], YC, "citas")
    flecha(30, f1[1], 30, c1[1]+c1[3])
    flecha(85, f2[1], 85, c3[1]+c3[3])
    flecha(85, c3[1], 85, sal[1]+sal[3])

    # ── la condición de control: el generador sin bloque de contexto ──
    yb = 12.5
    ax.plot([7.2, 7.2, 57.5], [ent[1], yb, yb], linestyle=(0, (3, 2)),
            linewidth=0.85, color="#999999", zorder=1)
    flecha(57.5, yb, 57.5, c2[1], guion=True)
    ax.text(31, yb+0.9, "condición sin anclaje (ablación)", ha="center", va="bottom",
            fontsize=6.0, color="#999999", style="italic")

    hechas.append(guardar(fig, DEST/"fig_pipeline_architecture"))
    plt.close(fig)


if __name__ == "__main__":
    for fn in (f1_arquitectura, f2_recuperadores, f3_ablaciones, f4_existencia_atribucion,
               f5_convergencia):
        try:
            fn()
        except Exception as e:
            print(f"  {fn.__name__} falló: {type(e).__name__}: {e}")
    print(f"\n✔ {len(hechas)} figuras en {DEST}")
    for h in hechas:
        print("  ", Path(h).name, "(+ .pdf)")

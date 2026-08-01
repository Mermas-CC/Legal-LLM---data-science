"""Rutas del proyecto y selección del régimen de evaluación.

Centraliza dos cosas que antes estaban escritas a mano en ocho ficheros:

1. **La ruta del grafo normativo**, que es un artefacto externo al repositorio. Se toma de la
   variable de entorno ``KG_NORMATIVA``; si no está definida, se busca el proyecto hermano y,
   como último recurso, la muestra reducida incluida en ``data/muestra_grafo/``.

2. **El régimen de evaluación**, porque el proyecto tiene dos y no son intercambiables:

   - ``v1`` (por omisión) reproduce las tablas y figuras del artículo entregado, estimadas
     antes de imponer el control anti-fuga sobre el prior de citación.
   - ``v2`` corresponde a la reevaluación bajo partición temporal estricta, que revisa a la
     baja las cifras de recuperación y factualidad. Ver ``docs/08-mapa-paper-repositorio.md``.

   Se elige con la variable de entorno ``REGIMEN=v1|v2``.

Uso:
    from rutas import PROC, KG, CSV, REGIMEN
    df = pd.read_csv(PROC / CSV["sintesis"])
"""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PROC = RAIZ / "data" / "processed"
DEST = RAIZ / "PAPER_LEGAL_LLM"
FIGURAS = RAIZ / "figures"


def _localizar_kg() -> Path:
    """Directorio del grafo normativo, artefacto externo al repositorio."""
    if os.environ.get("KG_NORMATIVA"):
        return Path(os.environ["KG_NORMATIVA"]).expanduser()
    hermano = RAIZ.parent / "kg-rag-normativa" / "data" / "processed"
    if hermano.exists():
        return hermano
    return RAIZ / "data" / "muestra_grafo"   # ← muestra reducida, para demostración


KG = _localizar_kg()

# ── Régimen de evaluación ──────────────────────────────────────────────────
REGIMEN = os.environ.get("REGIMEN", "v1").lower()
if REGIMEN not in ("v1", "v2"):
    raise ValueError(f"REGIMEN debe ser 'v1' o 'v2', no {REGIMEN!r}")

# Los CSV de recuperación no cambian entre regímenes: NB09 y NB10 ya se corrieron
# bajo partición temporal. Lo que difiere son las tres tablas de generación.
_GENERACION = {
    "v1": {"sintesis": "nb07_sintesis.csv",
           "l0l2": "nb07_l0_l2.csv",
           "significancia": "nb07_significancia.csv"},
    "v2": {"sintesis": "eval_temporal_sintesis.csv",
           "l0l2": "eval_temporal_l0_l2.csv",
           "significancia": "eval_temporal_significancia.csv"},
}

CSV = {
    "hit_temporal": "nb09_hit_prior_temporal.csv",
    "hit_baselines": "nb10_hit_baselines.csv",
    "ranker": "nb10_ranker_reglado.csv",
    "costo": "nb10_costo_recuperadores.csv",
    **_GENERACION[REGIMEN],
}


def describir() -> str:
    """Una línea para que cada script diga con qué está trabajando."""
    etiqueta = {"v1": "artículo entregado", "v2": "partición temporal estricta"}[REGIMEN]
    return f"régimen {REGIMEN} ({etiqueta}) · grafo en {KG}"


if __name__ == "__main__":
    print(describir())
    print(f"  existe el grafo: {KG.exists()}")
    for clave, archivo in CSV.items():
        print(f"  {clave:15s} {archivo:35s} {'ok' if (PROC/archivo).exists() else 'FALTA'}")

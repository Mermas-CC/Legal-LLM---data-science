"""Micro-ablación del filtro de jerarquía normativa de la Capa 3.

Mide cuántas aristas de vigencia del grafo descarta el filtro con la codificación de
rangos anterior frente a la corregida. La corrección tiene tres partes:

  1. Rango de ley (80) para decreto legislativo (Const. art. 104), decreto de urgencia
     (Const. art. 118 inc. 19) y resolución legislativa. Estaban en 75, 70 y 30.
  2. El match por contención se resuelve por clave más larga primero: antes "RESOLUCION"
     (30) capturaba "RESOLUCION LEGISLATIVA", que el diccionario declaraba en 80.
  3. Las ordenanzas no se comparan con la norma nacional: su relación se rige por
     competencia, no por jerarquía (STC 0047-2004-AI/TC, FJ 28 y 30).

Salida: data/processed/ablacion_jerarquia.csv (una fila por par de tipos rescatado) y
un resumen por consola con las cifras que cita el artículo.

Uso:  python code/medir_jerarquia.py
"""
import collections
import pickle
import sys
from pathlib import Path

import pandas as pd

RUTA_BASE = Path(__file__).resolve().parent.parent
RUTA_PROC = RUTA_BASE / "data" / "processed"
RUTA_GRAFO = RUTA_BASE.parent / "kg-rag-normativa" / "data" / "processed" / "grafo.pickle"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from verificacion_citas import TIPOS_VIGENCIA, comparables, rango  # noqa: E402

# ── Codificación anterior, tal como estaba antes de la corrección ──
JERARQUIA_PREVIA = {
    "CONSTITUCION": 100, "LEY ORGANICA": 90, "LEY": 80, "DECRETO LEY": 80,
    "DECRETO LEGISLATIVO": 75, "DECRETO DE URGENCIA": 70, "DECRETO SUPREMO": 60,
    "RESOLUCION SUPREMA": 50, "RESOLUCION MINISTERIAL": 40, "RESOLUCION VICE MINISTERIAL": 38,
    "RESOLUCION DIRECTORAL": 35, "RESOLUCION JEFATURAL": 35, "RESOLUCION ADMINISTRATIVA": 30,
    "RESOLUCION": 30, "RESOLUCION LEGISLATIVA": 80, "ORDENANZA": 40, "DIRECTIVA": 20, "ACUERDO": 20,
}


def rango_previo(tipo: str) -> int:
    """Rango con la codificación anterior, incluido su orden de inserción original."""
    t = str(tipo).strip().upper()
    for clave, peso in JERARQUIA_PREVIA.items():
        if t.startswith(clave) or clave in t:
            return peso
    return 0


def main() -> int:
    grafo = pickle.load(open(RUTA_GRAFO, "rb"))
    tipo_de = {n: d.get("tipo", "") for n, d in grafo.nodes(data=True)}

    total = 0
    filtradas_previa = filtradas_actual = 0
    rescatadas = collections.Counter()
    por_competencia = 0

    for u, v, datos in grafo.edges(data=True):
        if datos.get("relacion") not in TIPOS_VIGENCIA:
            continue
        tu, tv = tipo_de.get(u, ""), tipo_de.get(v, "")
        total += 1
        antes = rango_previo(tu) < rango_previo(tv)
        ahora = comparables(tu, tv) and rango(tu) < rango(tv)
        filtradas_previa += antes
        filtradas_actual += ahora
        if antes and not ahora:
            rescatadas[(tu, tv)] += 1
            if not comparables(tu, tv):
                por_competencia += 1

    tabla = pd.DataFrame(
        [{"tipo_origen": a, "tipo_destino": b, "aristas": n} for (a, b), n in rescatadas.most_common()]
    )
    RUTA_PROC.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(RUTA_PROC / "ablacion_jerarquia.csv", index=False)

    total_rescatadas = int(tabla["aristas"].sum()) if len(tabla) else 0
    print(f"aristas de vigencia            {total}")
    print(f"filtradas, codificación previa {filtradas_previa}  ({filtradas_previa / total:.1%})")
    print(f"filtradas, codificación actual {filtradas_actual}  ({filtradas_actual / total:.1%})")
    print(f"relaciones válidas rescatadas  {total_rescatadas}"
          f"  (de ellas {por_competencia} por ámbito, no por rango)")
    print()
    print(tabla.head(12).to_string(index=False))

    assert filtradas_actual <= filtradas_previa, "la corrección no puede filtrar más que antes"
    assert total_rescatadas == filtradas_previa - filtradas_actual
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

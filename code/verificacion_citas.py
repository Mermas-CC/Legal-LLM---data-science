"""Capa 3: verificación determinista de citas normativas contra el grafo nacional.

Adaptado de kg-rag-normativa/old/shared/normativa_core/vigencia.py, con dos cambios
por el esquema real del grafo nacional (grafo.pickle):
  - Las aristas usan el atributo 'relacion' (no 'tipo_relacion') y no traen fecha;
    la fecha de una modificación se recupera de la norma modificadora vía corpus.
  - El nodo se identifica por 'op'; el mapeo op -> (numero, tipo, sumilla, fecha)
    vive en corpus_sumillas.parquet.

Uso típico:
    from verificacion_citas import ResolverCitas
    r = ResolverCitas(grafo, corpus_df)
    op, via = r.resolver_op("Código Civil (D. Leg. 295)")
    estado = r.verificar_vigencia(op)                    # ← estado actual
    estado_fecha = r.verificar_vigencia(op, "2015-06-01") # ← estado en una fecha
"""
import re
import unicodedata
import networkx as nx
import pandas as pd

# ── Relaciones que afectan la vigencia (REGLAMENTA no cuenta) ──
TIPOS_VIGENCIA = {"MODIFICA", "DEROGA", "SUSTITUYE"}

# ── Jerarquía normativa: una norma solo puede derogar/sustituir a otra de igual o menor rango.
#    Filtra ruido del grafo (p. ej. una resolución administrativa que "deroga" una ley).
#
#    Rango de ley (80) para todo lo que la Constitución equipara a la ley: el decreto
#    legislativo se dicta por delegación de facultades (art. 104), el decreto de urgencia
#    tiene fuerza de ley (art. 118 inc. 19) y la resolución legislativa emana del propio
#    Congreso. Ponerlos por debajo de LEY descartaba relaciones jurídicamente válidas. ──
#    La ley orgánica NO es superior a la ordinaria: el TC precisa que tienen la misma
#    jerarquía y que difieren por materia y procedimiento de aprobación, no por rango
#    (STC 0047-2004-AI/TC, FJ 16). Su relación es de reserva material, no de escalón. ──
JERARQUIA = {
    "CONSTITUCION": 100,
    "LEY ORGANICA": 80, "LEY": 80, "DECRETO LEY": 80, "DECRETO LEGISLATIVO": 80,
    "DECRETO DE URGENCIA": 80, "RESOLUCION LEGISLATIVA": 80,
    "DECRETO SUPREMO": 60, "RESOLUCION SUPREMA": 55, "RESOLUCION MINISTERIAL": 50,
    "RESOLUCION VICE MINISTERIAL": 40, "RESOLUCION DIRECTORAL": 30, "RESOLUCION JEFATURAL": 30,
    "RESOLUCION ADMINISTRATIVA": 30, "RESOLUCION": 30, "DIRECTIVA": 20, "ACUERDO": 20,
    "ORDENANZA": 80,   # ← rango de ley (Const. art. 200 inc. 4); ver ambito()
}

# ── Rango prestado de los Textos Únicos Ordenados. Un TUO consolida una norma anterior
#    sin innovar ni alterar su valor (D.S. 007-2022-JUS), de modo que su fuerza no viene
#    del instrumento que lo aprueba sino de la norma originaria. Darle el rango de su
#    decreto o resolución degradaría a nivel reglamentario los cuerpos más citados del país. ──
RANGO_PRESTADO = {
    "RESOLUCION MINISTERIAL|010-93-JUS": 80,   # ← TUO del Código Procesal Civil (D.Leg. 768)
    "DECRETO SUPREMO|017-93-JUS": 80,          # ← TUO de la LOPJ (D.Leg. 767)
    "DECRETO SUPREMO|17-93-JUS": 80,
    "DECRETO SUPREMO|133-2013-EF": 80,         # ← TUO del Código Tributario (D.Leg. 816)
    "DECRETO SUPREMO|002-97-TR": 80,           # ← TUO del D.Leg. 728, Formación y Promoción Laboral
    "DECRETO SUPREMO|003-97-TR": 80,           # ← TUO del D.Leg. 728, Productividad y Competitividad
}
# ← El match es por contención, así que la clave más larga debe probarse primero: sin esto
#   "RESOLUCION" (30) capturaba "RESOLUCION LEGISLATIVA" (80) y "LEY" capturaba "DECRETO LEY".
_JERARQUIA_ORD = sorted(JERARQUIA.items(), key=lambda kv: -len(kv[0]))

# ── Ámbitos del ordenamiento. Entre ordenamientos distintos (nacional, regional, local)
#    la relación se rige por competencia y no por jerarquía: el TC lo declara expresamente
#    para la ordenanza regional (STC 0047-2004-AI/TC, FJ 28) y la municipal (FJ 30), y lo
#    generaliza en el FJ 62. Comparar rangos entre ámbitos produce un resultado sin
#    fundamento jurídico, así que la comparación se neutraliza. ──

def rango(tipo_plegado: str, numero: str = "") -> int:
    """Rango jerárquico de una norma (0 si desconocido).

    Con `numero`, resuelve además el rango prestado de los Textos Únicos Ordenados.
    """
    t = str(tipo_plegado).strip().upper()
    if numero:
        prestado = RANGO_PRESTADO.get(f"{t}|{str(numero).strip().upper()}")
        if prestado is not None:
            return prestado
    for clave, peso in _JERARQUIA_ORD:      # ← match por prefijo/contención, clave más larga primero
        if t.startswith(clave) or clave in t:
            return peso
    return 0

def ambito(tipo_plegado: str) -> str:
    """Ordenamiento al que pertenece la norma: nacional, regional o municipal."""
    t = str(tipo_plegado).strip().upper()
    if "ORDENANZA" not in t:
        return "nacional"
    if "REGIONAL" in t:
        return "regional"
    if "MUNICIPAL" in t or "DISTRITAL" in t or "PROVINCIAL" in t:
        return "municipal"
    return "subnacional"   # ← ordenanza sin ámbito explícito: no se compara con lo nacional

def comparables(tipo_a: str, tipo_b: str) -> bool:
    """True si dos tipos pertenecen al mismo ordenamiento y admiten comparación jerárquica."""
    return ambito(tipo_a) == ambito(tipo_b)

# ── Abreviaturas -> tipo canónico (plegado: sin acentos, mayúsculas) ──
ABREV_NORMA = {
    "D.S.": "DECRETO SUPREMO", "D. S.": "DECRETO SUPREMO", "DS": "DECRETO SUPREMO",
    "D.SUP.": "DECRETO SUPREMO", "D. SUP.": "DECRETO SUPREMO", "D. SUP": "DECRETO SUPREMO",
    "D.LEG.": "DECRETO LEGISLATIVO", "D. LEG.": "DECRETO LEGISLATIVO", "D. LEG": "DECRETO LEGISLATIVO",
    "DLEG": "DECRETO LEGISLATIVO",
    "D.L.": "DECRETO LEY", "D.LEY": "DECRETO LEY", "D. LEY": "DECRETO LEY", "DL": "DECRETO LEY",
    "D.U.": "DECRETO DE URGENCIA", "D. URG.": "DECRETO DE URGENCIA", "D. URG": "DECRETO DE URGENCIA",
    "D.URG.": "DECRETO DE URGENCIA",
    "R.M.": "RESOLUCION MINISTERIAL", "R. M.": "RESOLUCION MINISTERIAL", "RM": "RESOLUCION MINISTERIAL",
    "R.S.": "RESOLUCION SUPREMA", "RS": "RESOLUCION SUPREMA",
    "R.D.": "RESOLUCION DIRECTORAL", "RD": "RESOLUCION DIRECTORAL",
    "R.LEG.": "RESOLUCION LEGISLATIVA", "R. LEG.": "RESOLUCION LEGISLATIVA",
    "LEY": "LEY", "RESOLUCION LEGISLATIVA": "RESOLUCION LEGISLATIVA", "ORDENANZA": "ORDENANZA",
}

# ── Códigos y cuerpos citados por nombre -> clave canónica o marca especial ──
# __CONSTITUCION__ : norma fundacional, no es nodo del grafo de normas; se asume vigente.
# __SIN_NODO__     : cuerpo sin nodo directo en el corpus.
CODE_MAP = {
    "CONSTITUCION POLITICA DEL PERU": "__CONSTITUCION__", "CONSTITUCION": "__CONSTITUCION__",
    "CONSTITUCION POLITICA": "__CONSTITUCION__",
    "CODIGO CIVIL": "DECRETO LEGISLATIVO|295", "CODIGO PENAL": "DECRETO LEGISLATIVO|635",
    "CODIGO PROCESAL CIVIL": "DECRETO LEGISLATIVO|768", "CODIGO PROCESAL PENAL": "DECRETO LEGISLATIVO|957",
    "CODIGO DE PROCEDIMIENTOS PENALES": "LEY|9024", "CODIGO PROCESAL CONSTITUCIONAL": "LEY|28237",
    "CODIGO DE LOS NINOS Y ADOLESCENTES": "LEY|27337", "CODIGO TRIBUTARIO": "DECRETO SUPREMO|133-2013-EF",
    "CODIGO DE EJECUCION PENAL": "DECRETO LEGISLATIVO|654",
    "LEY ORGANICA DEL PODER JUDICIAL": "DECRETO SUPREMO|17-93-JUS",
    "NUEVA LEY PROCESAL DEL TRABAJO": "LEY|29497", "LEY PROCESAL DEL TRABAJO": "LEY|26636",
    "CODIGO DE COMERCIO": "__SIN_NODO__",
}


def plegar(s: str) -> str:
    """Mayúsculas sin acentos (fold), para comparación robusta."""
    s = unicodedata.normalize("NFD", str(s).upper())
    return "".join(c for c in s if unicodedata.category(c) != "Mn").strip()


# ── Extracción de citas normativas desde texto libre (salida del generador) ──
_PAT_CITAS = [
    r"C[óo]digo\s+(?:Procesal\s+)?(?:Civil|Penal|Constitucional|Tributario|de\s+los\s+Ni[ñn]os\s+y\s+Adolescentes|de\s+Comercio|de\s+Ejecuci[óo]n\s+Penal)",
    r"Constituci[óo]n(?:\s+Pol[íi]tica(?:\s+del\s+Per[úu])?)?",
    # ← [°ºo.]{0,3} y no {0,1}: la forma «N.° 29497» lleva punto Y ordinal tras la N,
    #   y con un solo carácter admitido la cita no se extraía en absoluto.
    r"Ley\s+(?:Org[áa]nica\s+del\s+Poder\s+Judicial|N?[°ºo.]{0,3}\s*\d{3,6})",
    r"Decreto\s+(?:Supremo|Legislativo|Ley|de\s+Urgencia)\s+N?[°ºo.]{0,3}\s*\d[\d\-/A-Za-z]*",  # ← exige dígito
    r"D\.?\s?(?:S|Sup|Leg|L|U|Urg)\.?\s+N?[°ºo.]{0,3}\s*\d[\d\-/A-Za-z]*",
]
_RE_CITAS = re.compile("|".join(f"(?:{p})" for p in _PAT_CITAS), re.IGNORECASE)


def extraer_citas_texto(texto: str) -> list:
    """Devuelve la lista de menciones normativas encontradas en un texto libre.
    Captura códigos, la Constitución, leyes numeradas y decretos (varias abreviaturas)."""
    if not isinstance(texto, str):
        return []
    vistos, salida = set(), []
    for m in _RE_CITAS.finditer(texto):
        cita = re.sub(r"\s+", " ", m.group(0)).strip()
        clave = plegar(cita)
        if clave not in vistos:
            vistos.add(clave)
            salida.append(cita)
    return salida


def normalizar_numero(num: str) -> str:
    """'N° 003-97-TR' -> '3-97-TR'  (quita N°, recorta ceros a la izquierda del primer campo)."""
    if not num or not isinstance(num, str):
        return ""
    num = unicodedata.normalize("NFKC", num)
    num = re.sub(r"[Nn][°ºo.]{0,3}\s*", "", num).strip()
    partes = num.split("-", 1)
    partes[0] = partes[0].lstrip("0") or "0"
    return "-".join(partes)


class ResolverCitas:
    """Resuelve una cita normativa en texto libre a un nodo del grafo y verifica su vigencia."""

    def __init__(self, grafo: nx.MultiDiGraph, corpus: pd.DataFrame):
        self.G = grafo
        # ← Índice canónico "TIPO|NUMERO" -> op  (first-wins)
        self.idx = {}
        # ← Lookup op -> (tipo, numero, fecha)
        self.op_info = {}
        for op, tipo, numero, fecha in zip(corpus["op"], corpus["tipo_dispositivo"],
                                           corpus["numero"], corpus["fecha_publicacion"]):
            clave = f"{plegar(tipo)}|{normalizar_numero(str(numero))}"
            self.idx.setdefault(clave, op)
            self.op_info[op] = {"tipo": plegar(tipo), "numero": str(numero), "fecha": str(fecha)}

    # ── Resolución texto -> op ──
    def _via_tipo_num(self, f: str):
        f = plegar(f)
        m = re.match(r"([A-Z. ]+?)\s+[N]?[°ºO.]{0,3}\s*(\d[\d\-/A-Z]*)", f)  # ← número empieza en dígito
        if not m:
            m = re.match(r"([A-Z. ]+?)\s+(\d[\d\-/A-Z]*)", f)
        if not m:
            return None
        tipo_raw, num = m.group(1).strip(), m.group(2)
        tipo = ABREV_NORMA.get(tipo_raw) or ABREV_NORMA.get(tipo_raw.rstrip(".")) or tipo_raw.rstrip(".")
        return self.idx.get(f"{tipo}|{normalizar_numero(num)}")

    def resolver_op(self, nombre: str):
        """Devuelve (op | marca_especial | None, via)."""
        f = re.sub(r"\s+", " ", plegar(nombre))
        # 1) dispositivo entre paréntesis: "CODIGO CIVIL (D. LEG. 295)"
        m = re.search(r"\(([^)]+)\)", f)
        if m:
            op = self._via_tipo_num(m.group(1))
            if op:
                return op, "parentesis"
        # 2) código citado por nombre
        base = re.sub(r"\s*\(.*?\)", "", f).strip()
        if base in CODE_MAP:
            v = CODE_MAP[base]
            if v.startswith("__"):
                return v, "especial"
            if v in self.idx:
                return self.idx[v], "codigo"
        # 3) tipo + número directo
        op = self._via_tipo_num(f)
        if op:
            return op, "directo"
        return None, "fallo"

    # ── Verificación de vigencia (adaptada al esquema del grafo nacional) ──
    def verificar_vigencia(self, op: str, fecha_ref: str = None) -> dict:
        """Estado de vigencia del nodo `op`. Si `fecha_ref` (YYYY-MM-DD) se da, estado
        considerando solo modificaciones anteriores o iguales a esa fecha."""
        if op == "__CONSTITUCION__":
            return {"estado": "VIGENTE", "en_grafo": False, "timeline": [], "nota": "norma constitucional"}
        if op is None or op.startswith("__"):
            return {"estado": "NO_RESUELTA", "en_grafo": False, "timeline": []}
        if op not in self.G:
            # ← Norma real (está en el corpus) pero sin aristas de vigencia: se asume vigente.
            return {"estado": "VIGENTE", "en_grafo": False, "timeline": [], "nota": "sin relaciones registradas"}

        info_objetivo = self.op_info.get(op, {})
        tipo_objetivo = info_objetivo.get("tipo", "")
        rango_objetivo = rango(tipo_objetivo, info_objetivo.get("numero", ""))
        eventos, vistos = [], set()
        for pred in self.G.predecessors(op):
            datos = self.G.get_edge_data(pred, op)  # ← MultiDiGraph: dict {key: {relacion}}
            rels = {d.get("relacion", "") for d in datos.values()}
            info = self.op_info.get(pred, {})
            fecha_pred, tipo_pred = info.get("fecha", ""), info.get("tipo", "")
            for rel in rels & TIPOS_VIGENCIA:
                # ← Guard de jerarquía: derogar/sustituir exige rango >= al de la norma afectada.
                #   Solo aplica dentro del mismo ámbito; entre ámbitos rige la competencia.
                if (rel in ("DEROGA", "SUSTITUYE") and rango_objetivo
                        and comparables(tipo_pred, tipo_objetivo)
                        and rango(tipo_pred, info.get("numero", "")) < rango_objetivo):
                    rel = "MODIFICA"   # ← degradar el evento ruidoso a modificación, no romper el estado
                norma_lbl = f"{tipo_pred} {info.get('numero','')}".strip()
                clave = (fecha_pred, rel, norma_lbl)          # ← deduplicación de aristas paralelas
                if clave in vistos:
                    continue
                vistos.add(clave)
                eventos.append({"tipo": rel, "fecha": fecha_pred, "norma": norma_lbl, "op": pred})

        if fecha_ref:
            eventos = [e for e in eventos if e["fecha"] and e["fecha"] <= fecha_ref]
        eventos.sort(key=lambda e: e["fecha"] or "9999")

        estado, timeline = "VIGENTE", []
        for e in eventos:
            timeline.append(e)
            if e["tipo"] in ("DEROGA", "SUSTITUYE"):
                estado = "DEROGADA" if e["tipo"] == "DEROGA" else "SUSTITUIDA"
                break
            estado = "MODIFICADA"
        return {"estado": estado, "en_grafo": True, "timeline": timeline, "n_eventos": len(eventos)}

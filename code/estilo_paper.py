"""Hoja de estilo para las figuras del artículo (formato elsarticle, dos columnas).

Criterios que sigue, y por qué:
- Tipografía serif: las figuras deben leerse como parte del texto, no como capturas pegadas.
- Sin título dentro de la figura: en revista el título va en el \\caption. Duplicarlo se ve amateur.
- Anchos exactos de columna: escalar una figura con \\includegraphics deforma la tipografía.
- Paleta segura para daltonismo (Okabe-Ito), que además sobrevive a la impresión en escala de grises.
- 600 DPI: el mínimo que piden la mayoría de las editoriales para material de mapa de bits.

Uso:
    from estilo_paper import aplicar, ANCHO_COL, ANCHO_DOBLE, C
    aplicar()
    fig, ax = plt.subplots(figsize=(ANCHO_COL, 2.6))
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

# ← anchos de elsarticle en pulgadas: una columna y ancho de página
ANCHO_COL = 3.50
ANCHO_DOBLE = 7.16

# ← paleta Okabe-Ito: distinguible con cualquier tipo de daltonismo
C = {
    "base":      "#999999",   # gris, modelo sin ajustar
    "ajustado":  "#0072B2",   # azul, ajuste de dominio
    "malo":      "#D55E00",   # naranja rojizo, anclaje desalineado
    "malo_sua":  "#F0C7B1",   # su versión suave, para la ablación
    "bueno":     "#009E73",   # verde azulado, anclaje alineado
    "bueno_sua": "#B7E4D4",   # su versión suave
    "acento":    "#CC79A7",   # rosa, para resaltar
    "neutro":    "#56B4E9",   # celeste
    "texto":     "#222222",
}

ESTADO = {"VIGENTE": "#009E73", "MODIFICADA": "#E69F00",
          "DEROGADA": "#D55E00", "SUSTITUIDA": "#CC79A7", "NO_RESUELTA": "#999999"}


def aplicar():
    """Fija los parámetros globales de matplotlib para todas las figuras del artículo."""
    mpl.rcParams.update({
        # ── tipografía ──
        "font.family": "serif",
        "font.serif": ["STIX Two Text", "DejaVu Serif", "Times New Roman", "Nimbus Roman"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,

        # ── ejes ──
        "axes.titleweight": "normal",     # ← nada de negritas: es una figura, no un cartel
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.labelpad": 3,
        "axes.grid": True,
        "grid.color": "#CCCCCC",
        "grid.linewidth": 0.4,
        "grid.alpha": 0.6,
        "axes.axisbelow": True,           # ← la rejilla nunca tapa los datos

        # ── marcas ──
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,  "ytick.major.size": 2.5,
        "xtick.direction": "out", "ytick.direction": "out",

        # ── líneas y marcadores ──
        "lines.linewidth": 1.3,
        "lines.markersize": 4,
        "lines.markeredgewidth": 0.6,

        # ── leyenda ──
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.columnspacing": 1.0,
        "legend.labelspacing": 0.35,

        # ── salida ──
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,               # ← fuentes incrustadas como TrueType, no como curvas
        "ps.fonttype": 42,
    })


def guardar(fig, ruta_sin_extension):
    """Guarda en PNG (para el PDF de revisión) y PDF vectorial (para producción)."""
    for ext in ("png", "pdf"):
        fig.savefig(f"{ruta_sin_extension}.{ext}")
    return f"{ruta_sin_extension}.png"


def banda_ic(ax, x, medias, los, his, color, etiqueta=None, **kw):
    """Dibuja una serie con su banda de confianza. Usarla en vez de barras de error
    cuando hay varias series: las barras se solapan y la banda no."""
    ax.plot(x, medias, color=color, label=etiqueta, **kw)
    ax.fill_between(x, los, his, color=color, alpha=0.15, linewidth=0)

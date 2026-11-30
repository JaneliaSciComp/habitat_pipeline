"""Shared visual style for the paper figures.

Print scale: geometry in millimetres, type in points. Colours follow the
poster's Okabe-Ito based set (``scripts/poster/poster_style.py``) so a partner
or a significance mark has the same colour in both.
"""

from __future__ import annotations

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

MM = 1 / 25.4                              # inches per millimetre
FIG_W_MM = 180.0                           # two-column width
DPI = 400

FONT = "Arial"
BASE_PT = 6.0
SMALL_PT = 5.0
TITLE_PT = 6.5
LETTER_PT = 9.0

INK = "#1d2433"
MUTED = "#5b6475"
RULE = "#c9ced8"
PAPER = "#ffffff"
PANEL_BG = "#f3f5f9"
SIG = "#d1352b"                            # significant / observed
NULL = "#aeb4bf"                           # null / not significant

# One hue per partner, fixed across every panel (rat631's two most frequent
# encounter partners), and one per housing group. Validated together with
# the dataviz palette validator (CVD separation, lightness band, chroma).
PARTNER = {"rat629": "#E69F00", "rat635": "#56B4E9"}
GROUP = {"A": "#009E73", "B": "#CC79A7"}

# Magnitude: one hue, light to dark. Polarity: two hues around a neutral.
SEQ = LinearSegmentedColormap.from_list("paper_seq", ["#f4f6fa", "#9fbfe0", "#2f6fae", "#123a63"])
DIV = LinearSegmentedColormap.from_list("paper_div", ["#2f6fae", "#9fbfe0", "#f2f2f2",
                                                      "#eda39b", "#b3261e"])


def apply_mpl_style() -> None:
    mpl.rcParams.update({
        "font.family": FONT,
        "font.size": BASE_PT,
        "axes.labelsize": BASE_PT,
        "axes.titlesize": TITLE_PT,
        "axes.titleweight": "normal",
        "axes.titlepad": 2.5,
        "axes.labelpad": 1.5,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": SMALL_PT + 0.5,
        "ytick.labelsize": SMALL_PT + 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "xtick.major.pad": 1.5,
        "ytick.major.pad": 1.5,
        "lines.linewidth": 0.9,
        "legend.fontsize": SMALL_PT,
        "legend.frameon": False,
        "text.color": INK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": PAPER,
        "figure.facecolor": PAPER,
    })

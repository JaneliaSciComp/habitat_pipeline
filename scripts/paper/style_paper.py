"""
Matplotlib style for Nature research figures.

Sizes, type, and export follow the Nature research figure guide:
https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/
https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/

The qualitative colours are the Okabe–Ito palette published in that guide
(Wong, B. Points of view: Colour blindness. Nature Methods 8, 441, 2011),
in Nature's listed order. Two extra high-contrast colours match
style_arial_okabe_ito.py and are appended after the eight guide colours.
"""

import warnings

import matplotlib.pyplot as plt
import seaborn as sns
from cycler import cycler
from matplotlib import font_manager

# Nature's colour-blind palette, then the lab's extra high-contrast colours.
NATURE_COLORS = [
    "#000000",  # black
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
    "#332288",  # indigo
    "#882255",  # wine
    "#999933",  # olive
]

MM_PER_IN = 25.4

# Printed figure widths and the tallest figure that still leaves room for a legend.
NATURE_SINGLE_COLUMN_MM = 89.0
NATURE_DOUBLE_COLUMN_MM = 183.0
NATURE_MAX_HEIGHT_MM = 170.0
# Extended Data tables use 180 mm for the two-column measure.
NATURE_EXTENDED_DATA_DOUBLE_COLUMN_MM = 180.0

# Body text is 5–7 pt. Panel letters are the one size allowed above that.
NATURE_MIN_FONT_PT = 5.0
NATURE_MAX_FONT_PT = 7.0
NATURE_PANEL_LABEL_PT = 7.0

# Main-figure raster content is kept at 450 dpi. Extended Data images cap at 300 dpi.
NATURE_IMAGE_DPI = 450
NATURE_EXTENDED_DATA_DPI = 300

# One-letter amino-acid sequences: Courier, 50 or 100 characters per line.
NATURE_SEQUENCE_FONT = "Courier"
NATURE_SEQUENCE_LINE_LENGTHS = (50, 100)

_WIDTHS_MM = {
    "single": NATURE_SINGLE_COLUMN_MM,
    "double": NATURE_DOUBLE_COLUMN_MM,
    "extended_double": NATURE_EXTENDED_DATA_DOUBLE_COLUMN_MM,
}

_nature_layout = {
    "width_mm": NATURE_SINGLE_COLUMN_MM,
    "height_mm": 65.0,
}


def mm_to_in(mm):
    return float(mm) / MM_PER_IN


def _width_mm(width):
    if isinstance(width, str):
        key = width.lower()
        if key not in _WIDTHS_MM:
            names = ", ".join(sorted(_WIDTHS_MM))
            raise ValueError(f"width must be millimetres or one of: {names}.")
        return _WIDTHS_MM[key]
    width_mm = float(width)
    if width_mm <= 0 or width_mm > NATURE_DOUBLE_COLUMN_MM + 1e-6:
        raise ValueError(
            f"Figure width must be within a double column "
            f"(0–{NATURE_DOUBLE_COLUMN_MM:.0f} mm); got {width_mm:.1f} mm."
        )
    return width_mm


def nature_figsize(width="single", height_mm=65.0):
    """
    Printed figure size in inches.

    `width` is ``'single'`` (89 mm), ``'double'`` (183 mm),
    ``'extended_double'`` (180 mm), or a width in millimetres.
    `height_mm` cannot exceed 170 mm.
    """
    width_mm = _width_mm(width)
    height = float(height_mm)
    if height <= 0 or height > NATURE_MAX_HEIGHT_MM + 1e-6:
        raise ValueError(
            f"Figure height must be within 0–{NATURE_MAX_HEIGHT_MM:.0f} mm "
            f"so the legend still fits; got {height:.1f} mm."
        )
    _nature_layout["width_mm"] = width_mm
    _nature_layout["height_mm"] = height
    return (mm_to_in(width_mm), mm_to_in(height))


def quantity_label(quantity, unit):
    """Axis label in the form Nature asks for: ``'Data (unit)'``."""
    return f"{quantity} ({unit})"


def add_panel_label(ax, label, x=-0.12, y=1.04):
    """
    Panel letter: 8 pt, bold, upright, lowercase, in black.

    Place letters in alphabetical order across the figure. `x` and `y`
    are in axes fraction coordinates, just outside the upper left.
    """
    ax.text(
        x,
        y,
        str(label).lower(),
        transform=ax.transAxes,
        fontsize=NATURE_PANEL_LABEL_PT,
        fontweight="bold",
        fontstyle="normal",
        color="black",
        ha="right",
        va="bottom",
        clip_on=False,
    )


def set_nature_style(
    font_family="Arial",
    width="single",
    height_mm=65.0,
    base_font_pt=6.0,
):
    """
    Matplotlib settings for a Nature main figure.

    Type is Arial (Helvetica if Arial is missing). Tick labels and the base
    font are `base_font_pt` (6 pt). Axis labels and titles use 7 pt, the
    maximum for text other than panel letters. Panel letters stay 8 pt via
    `add_panel_label`. The default figure is one column (89 mm) by 65 mm.

    Export is an editable vector PDF: fonts are embedded as TrueType
    (``pdf.fonttype`` 42) and are not converted to outlines. Draw scale bars
    as vector artists, and label axes as ``'Quantity (unit)'``.
    """
    if not NATURE_MIN_FONT_PT <= base_font_pt <= NATURE_MAX_FONT_PT:
        raise ValueError(
            f"Figure text must be {NATURE_MIN_FONT_PT:.0f}–{NATURE_MAX_FONT_PT:.0f} pt; "
            f"got {base_font_pt}."
        )

    available = {font.name for font in font_manager.fontManager.ttflist}
    if font_family not in available:
        if "Helvetica" in available:
            warnings.warn(
                f"{font_family} is not installed; using Helvetica.",
                stacklevel=2,
            )
            font_family = "Helvetica"
        else:
            warnings.warn(
                f"{font_family} is not installed. Nature accepts Arial or Helvetica; "
                "the PDF will fall back to another sans-serif.",
                stacklevel=2,
            )

    figsize = nature_figsize(width, height_mm)
    label_pt = NATURE_MAX_FONT_PT
    tick_pt = base_font_pt

    sns.set_palette(sns.color_palette(NATURE_COLORS))

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [font_family, "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": tick_pt,

        # Greek and math stay in Arial so the PDF text remains editable.
        "mathtext.fontset": "custom",
        "mathtext.rm": font_family,
        "mathtext.it": f"{font_family}:italic",
        "mathtext.bf": f"{font_family}:bold",
        "axes.unicode_minus": False,

        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.edgecolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",

        "axes.titlesize": label_pt,
        "axes.labelsize": label_pt,
        "axes.titleweight": "regular",
        "axes.labelweight": "regular",
        "axes.linewidth": 0.6,
        "axes.labelpad": 2,
        "axes.grid": False,
        "axes.facecolor": "white",
        "axes.axisbelow": True,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.bottom": True,
        "axes.spines.left": True,
        "axes.prop_cycle": cycler(color=NATURE_COLORS),

        "xtick.labelsize": tick_pt,
        "ytick.labelsize": tick_pt,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.bottom": True,
        "ytick.left": True,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,

        "legend.fontsize": tick_pt,
        "legend.title_fontsize": label_pt,
        "legend.frameon": False,
        "legend.labelcolor": "black",

        "figure.titlesize": label_pt,
        "figure.labelsize": label_pt,
        "figure.figsize": figsize,
        "figure.facecolor": "white",
        "figure.dpi": 150,
        "figure.constrained_layout.use": True,

        "lines.linewidth": 1.0,
        "lines.markersize": 4,
        "patch.linewidth": 0.6,

        "image.cmap": "viridis",
        "image.interpolation": "nearest",

        "savefig.dpi": NATURE_IMAGE_DPI,
        "savefig.facecolor": "white",
        "savefig.format": "pdf",
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0.0,
        # TrueType (42), not outlines (3), so production can edit the text.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    print(
        f"Nature figure style applied ({font_family}, {tick_pt:.0f}–{label_pt:.0f} pt, "
        f"panel labels {NATURE_PANEL_LABEL_PT:.0f} pt). "
        f"Figure is {_nature_layout['width_mm']:.0f} × {_nature_layout['height_mm']:.0f} mm. "
        f"Save main figures as PDF at {NATURE_IMAGE_DPI} dpi; "
        f"Extended Data images at {NATURE_EXTENDED_DATA_DPI} dpi."
    )
    return figsize


def save_nature_figure(fig, path, kind="main"):
    """
    Save a figure in a format Nature accepts.

    ``kind='main'`` writes a vector PDF with editable embedded fonts.
    Raster artists inside it are stored at 450 dpi. ``kind='extended'``
    writes RGB JPEG, TIFF, or EPS at 300 dpi. `path` supplies the suffix
    (``.pdf`` for main; ``.jpg``, ``.jpeg``, ``.tif``, ``.tiff``, or ``.eps``
    for Extended Data).
    """
    path = str(path)
    suffix = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    if kind == "main":
        if suffix != "pdf":
            raise ValueError("Main figures are saved as PDF so text and strokes stay editable.")
        fig.savefig(path, format="pdf", dpi=NATURE_IMAGE_DPI, facecolor="white")
        return path
    if kind == "extended":
        formats = {"jpg": "jpeg", "jpeg": "jpeg", "tif": "tiff", "tiff": "tiff", "eps": "eps"}
        if suffix not in formats:
            raise ValueError(
                "Extended Data figures must be .jpg, .jpeg, .tif, .tiff, or .eps."
            )
        fig.savefig(
            path,
            format=formats[suffix],
            dpi=NATURE_EXTENDED_DATA_DPI,
            facecolor="white",
        )
        return path
    raise ValueError("kind must be 'main' or 'extended'.")

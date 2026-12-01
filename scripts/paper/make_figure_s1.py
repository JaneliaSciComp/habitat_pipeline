"""Supplementary Figure S1: unit-quality metrics of the sorted clusters, cohort 7.

The unit-quality panel that opened the first version of Figure 3
(``make_figure3.py`` panel a), moved to its own figure (Misha, 2026-12-01). The
panel itself is ``make_figure_v2.panel_a``, unchanged: refractory contamination
ratio, Fano factor in 0.5-s bins, CV of the inter-spike interval and presence
ratio of every sorted cluster, quality cells in blue, rat 613 left out.

Only two of the four dashed limits were applied when quality cells were chosen
(CV ISI <= 5 and presence ratio >= 0.8, together with the rate criterion). The
panel does not say so; the legend has to.

    python scripts/paper/quality_metrics.py      # once, reads the share
    python scripts/paper/make_figure_s1.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import make_figure_v2 as v2  # noqa: E402
from make_figure_v2 import OUT, REPO, TICK_PT, plt, sp  # noqa: E402

FIG_H_MM = 38.0


def build() -> plt.Figure:
    figsize = sp.set_nature_style(width="double", height_mm=FIG_H_MM, base_font_pt=TICK_PT)
    plt.rcParams["figure.constrained_layout.use"] = False        # manual grid, as in version 2
    fig = plt.figure(figsize=figsize, layout="none")
    top_mm, bottom_mm = 9.0, 9.0                                 # legend and count line / x labels
    spec = fig.add_gridspec(1, 1, left=0.06, right=0.985, top=1 - top_mm / FIG_H_MM,
                            bottom=bottom_mm / FIG_H_MM)[0]
    v2.panel_a(fig, spec)
    # panel_a places its count line a fraction of the figure height above the panel, which
    # in this short figure puts it on the threshold notes; lift it clear of them
    count_line = fig.texts[-1]
    count_line.set_y(spec.get_position(fig).y1 + 2.2 / FIG_H_MM)
    return fig


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--name", default="figS1_unit_quality")
    args = p.parse_args(argv)
    fig = build()
    OUT.mkdir(parents=True, exist_ok=True)
    sp.save_nature_figure(fig, OUT / f"{args.name}.pdf", kind="main")
    print(f"wrote {(OUT / (args.name + '.pdf')).relative_to(REPO)}")
    for ext in ("svg", "png"):
        f = OUT / f"{args.name}.{ext}"
        fig.savefig(f, dpi=sp.NATURE_IMAGE_DPI if ext == "png" else None)
        print(f"wrote {f.relative_to(REPO)}")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

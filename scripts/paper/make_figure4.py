"""Figure 4 of the manuscript: can partner identity be read from frontal activity beyond session time?

Built for Section 2.6 of ``results/paper/MANUSCRIPT v0.13.2.md`` from the
controls this repository ran and logged (``scripts/paper/run_controls.py``, lab
notebook families 10-14). They are not the manuscript's analyses: the statistic
here is the mean over quality cells of cross-validated balanced accuracy for
the two most frequent partners, and it was run in rats 631, 630 and 4679 only.

  a  when each partner was met, the five recordings   results/paper/data/fig34/<rat>.pkl
  b  identity score under each control                results/paper/data/controls/ladder_*.pkl
  c  population decoding around encounter onset       controls/time_*.pkl
  d  where the two partners were met (631, 630)       controls/ladder_*.pkl (covariates)
  e  automatic events, other days                     controls/days_exploratory.pkl
  f  subset pass rate and label source                controls/power_*.pkl, sources_*.pkl
  g  depth of identity cells                          controls/depth.pkl

Not drawn, because the analysis is not in this repository: the bout-level
population decoder and its time-only comparison in all five rats, repeat-only
decoding, group against individual (encoding models, group decoder,
representational similarity), head-movement and call-rate controls, the
partner/place/speed subspaces and the conflict-graded axis.

    python scripts/paper/make_figure4.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import make_figure_v2 as v2  # noqa: E402
from make_figure3 import RATS, rat  # noqa: E402
from make_figure_v2 import (BLACK, GREY, NULL, ORANGE, OUT, REPO, SKY, SMALL_PT, TICK_PT,  # noqa: E402
                            _ctrl, _expect, _letter, _open, _short, _title, plt, sp)

FIG_H_MM = 139.0
FIRST, SECOND = ORANGE, SKY        # the two most frequent partners of a rat, by count
N_PARTNERS_SHOWN = 6
MIN_ENCOUNTERS = 5


# --------------------------------------------------------------------------
# a  when each partner was met
# --------------------------------------------------------------------------
def panel_a(fig, spec) -> None:
    gs = spec.subgridspec(1, len(RATS), wspace=0.42)
    tops = {}
    for k, animal in enumerate(RATS):
        d = rat(animal)
        ev = d["events"][d["events"]["type"] == "EC"]
        t = ev["ts_start_ephys"].to_numpy(float)
        partner = ev["partner"].to_numpy()
        names, counts = np.unique(partner, return_counts=True)
        order = np.argsort(-counts, kind="stable")
        names, counts = names[order], counts[order]
        keep = counts >= MIN_ENCOUNTERS
        names, counts = names[keep][:N_PARTNERS_SHOWN], counts[keep][:N_PARTNERS_SHOWN]
        tops[animal] = [str(n) for n in names[:2]]
        minutes = (t - t.min()) / 60.0
        ax = fig.add_subplot(gs[k])
        _open(ax)
        for i, p in enumerate(names):
            color = FIRST if i == 0 else SECOND if i == 1 else NULL
            ax.vlines(minutes[partner == p], i - 0.38, i + 0.38, color=color, lw=0.5)
        ax.set_yticks(range(len(names)), [_short(p) for p in names], fontsize=SMALL_PT)
        ax.set_ylim(len(names) - 0.4, -0.6)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(-2, minutes.max() + 2)
        _title(ax, f"Rat {_short(animal)}, {len(t)} encounters")
        if k == 0:
            ax.set_ylabel("Partner")
        if k == 2:
            ax.set_xlabel("Time from the first scored encounter (min)")
    _expect("two most frequent partners of rats 631 and 4679",
            (sorted(tops["rat631"]), sorted(tops["rat4679"])),
            (["rat629", "rat635"], ["rat5675", "rat5678"]))


# --------------------------------------------------------------------------
# d  where the two partners were met
# --------------------------------------------------------------------------
def panel_d(fig, spec) -> None:
    gs = spec.subgridspec(2, 1, hspace=0.62)             # the arena is wide: one rat per row
    want = {"rat631": 33, "rat630": 88}
    for k, animal in enumerate(("rat631", "rat630")):
        lad = _ctrl(f"ladder_{animal}_20251216")
        cov, labels = lad["covariates"], np.asarray(lad["labels"])
        x, y = cov["x"].to_numpy(float), cov["y"].to_numpy(float)
        names, counts = np.unique(labels, return_counts=True)
        names = names[np.argsort(-counts, kind="stable")]
        ax = fig.add_subplot(gs[k])
        for p, color in zip(names, (FIRST, SECOND)):
            sel = (labels == p) & np.isfinite(x) & np.isfinite(y)
            ax.scatter(x[sel], y[sel], s=5, color=color, lw=0, alpha=0.85,
                       label=f"with {_short(p)}")
        ax.set_aspect("equal", adjustable="box", anchor="W")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(NULL)
            s.set_linewidth(0.5)
        score = 100 * lad["covariate_only"]["observed_score"]
        _expect(f"{animal}: partner decoded from position and speed alone (%)", round(score),
                want[animal])
        _title(ax, f"Rat {_short(animal)}: position at encounter onset\n"
                   f"partner from position and speed alone, {score:.0f}%")
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.04), ncol=2, borderaxespad=0,
                  handlelength=0.6, handletextpad=0.2, columnspacing=0.8, fontsize=SMALL_PT,
                  markerscale=1.3)


def panel_legend(fig, spec) -> None:
    """Key shared by panels a and d: the two partners every test here compares."""
    box = spec.get_position(fig)
    handles = [Line2D([], [], color=FIRST, lw=1.5, label="most frequent partner"),
               Line2D([], [], color=SECOND, lw=1.5, label="second most frequent"),
               Line2D([], [], color=NULL, lw=1.5, label="other partners (not decoded)")]
    fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(box.x1, box.y1 + 0.028),
               ncol=3, borderaxespad=0, handlelength=1.0, handletextpad=0.4, columnspacing=1.2,
               fontsize=TICK_PT, frameon=False)


PANELS = {"a": panel_a, "b": v2.panel_e, "c": v2.panel_f, "d": panel_d, "e": v2.panel_g,
          "f": v2.panel_h, "g": v2.panel_i}


def build() -> plt.Figure:
    figsize = sp.set_nature_style(width="double", height_mm=FIG_H_MM, base_font_pt=TICK_PT)
    plt.rcParams["figure.constrained_layout.use"] = False        # manual grid, as in version 2
    fig = plt.figure(figsize=figsize, layout="none")
    rows = [20.0, 17.0, 38.0, 17.0, 30.0]                        # panel, spacer, panel, ...
    top_mm, bottom_mm = 8.0, 9.0
    assert abs(sum(rows) + top_mm + bottom_mm - FIG_H_MM) < 0.01, sum(rows) + top_mm + bottom_mm
    outer = fig.add_gridspec(len(rows), 1, height_ratios=rows, hspace=0.0, left=0.06, right=0.985,
                             top=1 - top_mm / FIG_H_MM, bottom=bottom_mm / FIG_H_MM)
    r2 = outer[2].subgridspec(1, 3, width_ratios=[1.5, 1.0, 1.55], wspace=0.38)
    r4 = outer[4].subgridspec(1, 3, width_ratios=[1.5, 1.5, 0.9], wspace=0.38)
    specs = {"a": outer[0], "b": r2[0], "c": r2[1], "d": r2[2], "e": r4[0], "f": r4[1],
             "g": r4[2]}
    for letter, spec in specs.items():
        _letter(fig, spec, letter, dy_mm=4.5)
        PANELS[letter](fig, spec)
    panel_legend(fig, outer[0])
    return fig


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--name", default="fig4_partner_decoding")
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

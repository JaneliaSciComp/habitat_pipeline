"""Figure 3, version 3: partner and housing-group decoding, the five rats pooled.

Third version of manuscript Figure 3 (Misha, 2026-12-01). Versions 1 and 2
(``make_figure3.py``, ``make_figure3_v2.py``) are kept as they were. Same five
merge-day recordings and the same panels as version 2, with these changes:

  b  per-cell partner decoding: one histogram of all five rats' cells; the
     fraction-significant plot per rat stays
  c  population partner decoding around onset: rat 4679 only, the controlled test
     of version 2 (time-contiguous folds, 15-min block shuffle)
  d  per-cell housing-group decoding: one histogram, as b
  e  population group decoding around onset: rat 631 only, test as c
  f  spatial control: encounters outside the matched set are open circles
  g  partner against group decoding: one scatter of all five rats' cells

Rows (Misha, 2026-12-01): a; b c (partner); d e (group, mirroring the row above);
f g. The spatial control was panel d and the group panels e and f until it moved to
the last row; the letters were then put back in reading order.

The first draft of this version drew c and f for all five rats with shuffled folds
and a free label shuffle (``run_controls.py timefree``, notebook families 16 and 17).
Misha replaced them the same day with the two single-rat panels; those results stay
cached and on the record.

What the legend has to say, because the panels do not:

* Rescored cohort-9 events (2026-12-08; families 34 and 35 supersede 12 and 15):
  panel c's rat 4679 is one of two rats that pass (with rat 5675, q = .030 each), and
  panel e's rat 631 one of three (with rats 4679 and 4678; q = .002, .002, .003).
  Misha kept one rat per panel and the panels carry the count (2026-12-09). Before the
  rescoring each was the only rat to pass, at q = .005. The other rats are in version 2,
  panels c and f. Panel e's
  family was declared after an exploratory run on rat 631 had been seen. Panel e
  pools every partner and has no position control.
* Panels a, b, d and g use the published scheme (shuffled folds, free label
  shuffle), which does not separate a partner or group signal from slow drift
  over the session; the cohort-7 partner result does not survive time controls.
* Panel f covers cohort 7 only: cohort 9 has no tracking. Filled points are the
  encounters matched on position and speed (rat 630: 5 pairs, too few to test).
* Panels b, d and g pool cells over rats; significance is q < 0.05 within each rat.
  Of the 21 cells significant for both partner and group, 8 are rat 631's, 2 rat
  4679's and 11 rat 5675's (rescored cohort-9 events, 2026-12-08).
* Panel a's cells are chosen for illustration (``make_figure3_v2.EXAMPLES``).

    python scripts/paper/fig34_data.py              # once, reads the share
    python scripts/paper/run_controls.py time grouptime   # once, reads the share
    python scripts/paper/make_figure3_v3.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import make_figure3_v2 as f3  # noqa: E402  (panels a and d, the time-course drawing, group cells)
from make_figure_v2 import (BLACK, BLUE, DASH, GREY, NULL, OUT, REPO, SIG, SMALL_PT,  # noqa: E402
                            TICK_PT, _expect, _letter, _open, _short, _title, plt, sp)
from make_figure import TARGETS, _wilson, decode_cache, refined_fdr  # noqa: E402

FIG_H_MM = 170.0
# Width (Misha, 2026-12-01: narrower, by squeezing the first row and the right column).
# The left column (b, d, f) keeps the size it had at 183 mm; only the right column
# (c, e, g) and with it the first row shrink. Change RIGHT_COL_MM to squeeze more or less.
LEFT_MARGIN_MM, RIGHT_MARGIN_MM = 11.0, 2.75
LEFT_COL_MM, GAP_MM, RIGHT_COL_MM = 87.6, 13.4, 40.25
FIG_W_MM = LEFT_MARGIN_MM + LEFT_COL_MM + GAP_MM + RIGHT_COL_MM + RIGHT_MARGIN_MM   # 155 mm
BOTH = "#000000"
BINS = np.arange(0.2, 0.9001, 0.025)
N_CELLS = 1746                                   # quality cells, the five rats


def partner_cells() -> dict:
    """Per rat: cluster ids, balanced accuracy and FDR flag of the partner decode (panel b)."""
    fdr = refined_fdr()
    out = {}
    for animal, session, _ in TARGETS:
        d = fdr[(fdr.animal_id == animal) & (fdr.session_id == session)].set_index("cluster_id")
        cells = decode_cache(animal, session)["cell_results"]
        out[animal] = {"cluster_ids": [int(c) for c in d.index],
                       "balanced_accuracy": np.array([cells[c]["balanced_accuracy"]
                                                      for c in d.index], float),
                       "significant": d.significant.to_numpy(bool)}
    return out


# --------------------------------------------------------------------------
# b, e  per-cell decoding, the five rats in one histogram
# --------------------------------------------------------------------------
def _pooled_cells(fig, spec, cells: dict, xlabel: str, expected: dict, legend: bool) -> None:
    gs = spec.subgridspec(1, 2, width_ratios=[2.1, 1.0], wspace=0.42)
    bal = np.concatenate([cells[a]["balanced_accuracy"] for a, _, _ in TARGETS])
    sig = np.concatenate([cells[a]["significant"] for a, _, _ in TARGETS])
    stats = [(a, int(cells[a]["significant"].sum()), int(cells[a]["significant"].size))
             for a, _, _ in TARGETS]
    _expect(f"{xlabel}: significant / tested per rat", {a: (k, n) for a, k, n in stats}, expected)
    _expect(f"{xlabel}: cells pooled", int(sig.size), N_CELLS)
    _expect(f"{xlabel}: accuracies inside the plotted range",
            bool(bal.min() >= BINS[0] and bal.max() <= BINS[-1]), True)
    ax = fig.add_subplot(gs[0])
    _open(ax)
    ax.hist([bal[sig], bal[~sig]], bins=BINS, stacked=True, color=[SIG, NULL])
    ax.axvline(0.5, color=BLACK, lw=0.5, ls=DASH)
    ax.set_xlim(0.2, 0.9)
    ax.set_xticks([0.3, 0.5, 0.7, 0.9])
    ax.set_ylabel("Cells")
    ax.set_xlabel(xlabel)
    _title(ax, f"{int(sig.sum())}/{sig.size:,} cells, five rats")
    if legend:
        ax.legend(handles=[Patch(color=SIG, lw=0, label="q < 0.05\n(BH within rat)"),
                           Patch(color=NULL, lw=0, label="not significant")],
                  loc="upper right", bbox_to_anchor=(1.04, 1.0), borderaxespad=0,
                  handlelength=0.9, handleheight=0.7, handletextpad=0.4, labelspacing=0.4,
                  fontsize=SMALL_PT)
    ax = fig.add_subplot(gs[1])
    _open(ax)
    for i, (animal, k_sig, n) in enumerate(stats):
        lo, hi = _wilson(k_sig, n)
        ax.plot([100 * lo, 100 * hi], [i, i], color=SIG if k_sig else NULL, lw=1.0)
        ax.scatter(100 * k_sig / n, i, s=10, color=SIG if k_sig else "white",
                   edgecolor=SIG if k_sig else GREY, lw=0.6, zorder=3)
    ax.set_yticks(range(len(stats)), [_short(s[0]) for s in stats], fontsize=SMALL_PT + 0.5)
    ax.set_ylim(len(stats) - 0.5, -0.5)
    ax.set_xlim(-0.8, 22)
    ax.set_xlabel("Cells (%, 95% CI)")
    _title(ax, "Fraction\nsignificant")


def panel_partner_cells(fig, spec) -> None:
    _pooled_cells(fig, spec, partner_cells(), "Balanced accuracy, two partners",
                  f3.PARTNER_SIG, legend=True)


def panel_group_cells(fig, spec) -> None:
    _pooled_cells(fig, spec, f3.group_cells(), "Balanced accuracy, own v other group",
                  {a: f3.GROUP_SIG[a] for a, _, _ in TARGETS}, legend=False)


# --------------------------------------------------------------------------
# c, f  population decoding around onset: one rat each, the controlled test of version 2
# --------------------------------------------------------------------------
def _one_time_course(fig, spec, animal: str, stem: str, family: str, suffix: str, title: str,
                     marked: int, q_expected: float, labels: dict | None,
                     passing_expected: list) -> None:
    """One rat's observed balanced accuracy against its 15-min block-shuffle null.

    The cached result of ``run_controls.py time`` / ``grouptime`` (time-contiguous folds,
    block shuffle, max-statistic over windows). The rat shown passes Benjamini-Hochberg
    across the five rats of its declared family; the panel says how many of the five pass.
    (Until 2026-12-08 it was the only one; on the rescored cohort-9 events it is not, and
    Misha chose to keep one rat per panel and correct the count, 2026-12-09.)
    """
    session = {a: s for a, s, _ in TARGETS}[animal]
    fam = f3._ctrl(family)
    _expect(f"{family}: tests in the declared family", fam["n_tests_for_correction"],
            len(TARGETS))
    passing = sorted(k.split("|")[0] for k, v in fam["per_test"].items() if v["significant"])
    _expect(f"{family}: rats passing across the family", passing, passing_expected)
    _expect(f"{family}: the rat shown passes", animal in passing, True)
    test = fam["per_test"][f"{animal}|{session}|{suffix}"]
    _expect(f"{animal} {suffix}: q across the five rats", round(test["q_value"], 3), q_expected)
    r = f3._ctrl(f"{stem}_{animal}_{session}")
    t = np.asarray(r["t_centers"], float)
    obs, mean = np.asarray(r["observed"], float), np.asarray(r["null_mean"], float)
    lo, hi = np.asarray(r["null_ci"], float)
    sig = np.asarray(r["p_max"], float) < 0.05
    _expect(f"{animal} {suffix}: windows marked", int(sig.sum()), marked)
    ax = fig.add_subplot(spec)
    _open(ax)
    ax.fill_between(t, 100 * lo, 100 * hi, color=NULL, alpha=0.45, lw=0)
    ax.plot(t, 100 * mean, color=GREY, lw=0.6)
    ax.plot(t, 100 * obs, color=BLACK, lw=0.9)
    for ti in t[sig]:
        ax.plot([ti - 0.125, ti + 0.125], [97, 97], color=SIG, lw=1.4, solid_capstyle="butt")
    ax.plot([0, 0], [15, 95], color=GREY, lw=0.5, ls=DASH)     # stops below the marks' label
    ax.set_xlim(-3.2, 4.2)
    ax.set_xticks([-2, 0, 2, 4])
    ax.set_ylim(15, 108)                       # room above the marks for their label
    ax.set_yticks([25, 50, 75, 100])
    ax.set_ylabel("Decoding (% bal. acc.)")
    ax.set_xlabel("Time from encounter onset (s)")
    cc = r["class_counts"]
    _title(ax, title.format(**{k.split()[0]: v for k, v in cc.items()},
                            counts=" v ".join(str(v) for v in sorted(cc.values(), reverse=True))))
    n_pass = f"{len(passing)} of {len(TARGETS)} rats " + ("passes" if len(passing) == 1 else "pass")
    ax.text(0.985, 0.03, f"{n_pass}; q = {f3.v2._p_text(test['q_value'])}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=SMALL_PT, color="#555555")
    # direct labels instead of a legend row: the panel is too narrow for one
    ax.text(float(t[sig][0]) - 0.125, 99.5, "corrected p < .05", color=SIG, fontsize=SMALL_PT,
            ha="left", va="bottom")
    if labels:
        ax.text(*labels["observed"], "observed", color=BLACK, fontsize=SMALL_PT, ha="left",
                va="bottom")
        ax.text(*labels["null"], "block-shuffle null (95%)", color="#555555", fontsize=SMALL_PT,
                ha="left", va="bottom")


def panel_partner_time(fig, spec) -> None:
    _one_time_course(fig, spec, "rat4679", "time", "family_time", "time_resolved",
                     "Rat 4679 · partners, {counts}", marked=6, q_expected=0.03,
                     passing_expected=["rat4679", "rat5675"],
                     labels={"observed": (-3.05, 71.5), "null": (0.25, 37.0)})   # below the band


def panel_group_time(fig, spec) -> None:
    _one_time_course(fig, spec, "rat631", "grouptime", "family_grouptime", "group_time_resolved",
                     "Rat 631 · own {own} v other {other}", marked=8, q_expected=0.002,
                     labels=None, passing_expected=["rat4678", "rat4679", "rat631"])


# --------------------------------------------------------------------------
# g  partner against group decoding, every cell of the five rats
# --------------------------------------------------------------------------
def panel_partner_v_group(fig, spec) -> None:
    part, grp = partner_cells(), f3.group_cells()
    xs, ys, sps, sgs, both_by_rat = [], [], [], [], {}
    for animal, _, _ in TARGETS:
        p, g = part[animal], grp[animal]
        gi = {c: i for i, c in enumerate(g["cluster_ids"])}
        _expect(f"{animal}: the same cells in both decodes",
                sorted(p["cluster_ids"]) == sorted(gi), True)
        idx = np.array([gi[c] for c in p["cluster_ids"]], int)
        xs.append(p["balanced_accuracy"])
        ys.append(g["balanced_accuracy"][idx])
        sps.append(p["significant"])
        sgs.append(np.asarray(g["significant"], bool)[idx])
        both_by_rat[animal] = int((sps[-1] & sgs[-1]).sum())
    x, y = 100 * np.concatenate(xs), 100 * np.concatenate(ys)
    s_p, s_g = np.concatenate(sps), np.concatenate(sgs)
    counts = (int((s_p & ~s_g).sum()), int((~s_p & s_g).sum()), int((s_p & s_g).sum()),
              int((~s_p & ~s_g).sum()))
    _expect("cells: partner only, group only, both, neither", counts, (128, 69, 21, 1528))
    _expect("cells significant for both, per rat", both_by_rat,
            {"rat631": 8, "rat630": 0, "rat4679": 2, "rat4678": 0, "rat5675": 11})
    ax = fig.add_subplot(spec)
    _open(ax)
    for sel, color, z in ((~s_p & ~s_g, NULL, 1), (s_p & ~s_g, SIG, 2), (~s_p & s_g, BLUE, 2),
                          (s_p & s_g, BOTH, 3)):
        ax.scatter(x[sel], y[sel], s=1.6 if z == 1 else 4, color=color, lw=0, zorder=z,
                   rasterized=True)
    ax.plot([50, 50], [30, 77], color=BLACK, lw=0.4, ls=DASH)  # stops below the key
    ax.axhline(50, color=BLACK, lw=0.4, ls=DASH)
    ax.set_xlim(22, 92)
    _expect("group accuracies below the key", bool(y.max() < 76), True)
    ax.set_ylim(30, 94)                        # the key sits above the points, inside the axes
    ax.set_xticks([30, 50, 70, 90])
    ax.set_yticks([40, 50, 60, 70])
    ax.set_xlabel("Partner (% bal. acc.)")
    ax.set_ylabel("Group (% bal. acc.)")
    _title(ax, f"{len(x):,} cells, five rats")
    handles = [Line2D([], [], ls="", marker="o", ms=2.6, color=c, label=f"{lab} ({n:,})")
               for c, lab, n in ((SIG, "partner only", counts[0]), (BLUE, "group only", counts[1]),
                                 (BOTH, "both", counts[2]), (NULL, "neither", counts[3]))]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 1.0), borderaxespad=0,
              ncol=2, handlelength=0.8, handletextpad=0.2, labelspacing=0.3, columnspacing=0.8,
              title="q < 0.05 for", title_fontsize=SMALL_PT, alignment="left",
              fontsize=SMALL_PT)


def panel_examples(fig, spec) -> None:
    before = len(fig.axes)
    f3.panel_a(fig, spec)
    # in the narrower panels the partner key reaches the onset line; give it a white ground
    for ax in fig.axes[before:]:
        leg = ax.get_legend()
        if leg is not None:
            leg.set_frame_on(True)
            leg.get_frame().set(facecolor="white", edgecolor="none", alpha=0.9)


def panel_spatial(fig, spec) -> None:
    before = len(fig.axes)
    f3.panel_d(fig, spec, open_unmatched=True)
    # the key sits on the zero line in this wider panel; lift it above the axis
    keys = [t for ax in fig.axes[before:] for t in ax.texts if t.get_text().startswith("filled")]
    _expect("spatial control: key of the dot plot found", len(keys), 1)
    keys[0].set_position((1.0, 1.035))


PANELS = {"a": panel_examples, "b": panel_partner_cells, "c": panel_partner_time,
          "d": panel_group_cells, "e": panel_group_time, "f": panel_spatial,
          "g": panel_partner_v_group}


def build() -> plt.Figure:
    figsize = sp.set_nature_style(width=FIG_W_MM, height_mm=FIG_H_MM, base_font_pt=TICK_PT)
    plt.rcParams["figure.constrained_layout.use"] = False        # manual grid, as in version 2
    fig = plt.figure(figsize=figsize, layout="none")
    # rows in millimetres: panel, spacer, panel, ...
    rows = [28.5, 15.0, 25.0, 14.0, 25.0, 14.5, 31.0]
    top_mm, bottom_mm = 8.0, 9.0
    assert abs(sum(rows) + top_mm + bottom_mm - FIG_H_MM) < 0.01, sum(rows) + top_mm + bottom_mm
    outer = fig.add_gridspec(len(rows), 1, height_ratios=rows, hspace=0.0,
                             left=LEFT_MARGIN_MM / FIG_W_MM, right=1 - RIGHT_MARGIN_MM / FIG_W_MM,
                             top=1 - top_mm / FIG_H_MM, bottom=bottom_mm / FIG_H_MM)
    # rows 2-4: left column, gap, right column, in millimetres; row 3 mirrors row 2
    cols = dict(width_ratios=[LEFT_COL_MM, GAP_MM, RIGHT_COL_MM], wspace=0.0)
    r2, r4, r6 = (outer[i].subgridspec(1, 3, **cols) for i in (2, 4, 6))
    specs = {"a": outer[0], "b": r2[0], "c": r2[2], "d": r4[0], "e": r4[2], "f": r6[0],
             "g": r6[2]}
    for letter, spec in specs.items():
        _letter(fig, spec, letter, dy_mm=4.5)
        PANELS[letter](fig, spec)
    return fig


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--name", default="fig3_v3_identity_group")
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

"""Ephys summary figure for the paper, version 2: partner-identity coding in mPFC.

Version 1 (``make_figure.py`` -> ``fig_ephys_summary.*``) is kept as it was.
Changes in version 2: the behaviour panels are gone (they belong to other
figures), the first row is unit quality, style comes from ``style_paper.py``
(Nature specifications: 183 mm wide, at most 170 mm tall, 5-7 pt type), the
example cells were re-chosen for single-trial consistency, and the control
panels are real analyses.

  a  unit-quality metrics, all cohort-7 recordings   results/paper/data/quality_metrics_cohort7.pkl
                                                     (scripts/paper/quality_metrics.py)
  b  example cells                                   spikes read once from the share, then cached
  c  per-cell decoding, every rat shown              results/event_decoding/refined_fdr_opponent.csv
  d  name-tag cells                                  results/poster/data/barcode_rat631_replication.pkl
  e-i  controls, time course, days, power, depth     results/paper/data/controls/*.pkl
                                                     (scripts/paper/run_controls.py)

Every number printed on the figure is checked against its source by
``_expect``; a mismatch stops the build.

    python scripts/paper/make_figure_v2.py
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (str(HERE), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import style_paper as sp  # noqa: E402
# data helpers shared with version 1 (no drawing, no style side effects)
from make_figure import (DATA, OUT, POSTER_DATA, TARGETS, _cached, _expect, _facts,  # noqa: E402
                         _halves, _pkl, _short, _wilson, decode_cache,
                         preferred_partner_agreement, refined_fdr)

VERSION = 2
FIG_H_MM = sp.NATURE_MAX_HEIGHT_MM          # 170 mm, the tallest that leaves room for a legend
TICK_PT = 6.0                               # style_paper base size
LABEL_PT = sp.NATURE_MAX_FONT_PT            # 7 pt
SMALL_PT = sp.NATURE_MIN_FONT_PT            # 5 pt

# Colours: style_paper's Okabe-Ito list, by role.
BLACK, ORANGE, SKY, GREEN, YELLOW, BLUE, VERMILLION, PURPLE = sp.NATURE_COLORS[:8]
GREY = "#8c8c8c"
LIGHT = "#d9d9d9"
SIG = VERMILLION                            # significant / observed
NULL = "#b3b3b3"                            # null / not significant
PARTNER = {"rat629": ORANGE, "rat635": SKY, "rat613": GREEN}
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f7f9fc", "#9cc3e0", BLUE, "#08306b"])
DIV = LinearSegmentedColormap.from_list("div_blue_verm", [BLUE, "#a6cde3", "#f2f2f2",
                                                         "#f0b08a", VERMILLION])
DASH = (0, (3, 2))

FOCAL, SESSION = "rat631", "20251216"
# rat631 cells chosen for single-trial consistency (see ``example_search``):
# two FDR-significant cells for the two most frequent partners, and one
# single-partner ("name-tag") cell for a partner from the other housing group.
EXAMPLE_CELLS = (669, 1016)
NAME_TAG_CELL, NAME_TAG_OPP = 955, "rat613"

# Quality-cell criteria applied by every analysis (DEFAULT_QUALITY_THRESHOLDS)
# and the two reference limits that are drawn but were never applied. The panel
# does not say which is which (Misha, 2026-11-30); the legend has to.
FANO_COL = "fano_factor_short"          # 0.5-s bins, the decoding bin (quality_metrics.FANO_BIN_S)
APPLIED = {"presence_ratio": 0.8, "cv_isi": 5.0}
REFERENCE = {"rpv_ratio": 0.5, FANO_COL: 5.0}
# rat613 is left out of panel a (Misha, 2026-11-30): 94% of its quality cells have
# Fano and CV ISI both near 1 on all 17 recordings, i.e. constant-rate random firing.
QUALITY_EXCLUDED = ("rat613",)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _letter(fig, spec, letter: str, dx_mm: float = -8.0, dy_mm: float = 2.0) -> None:
    box = spec.get_position(fig)
    w, h = fig.get_size_inches()
    fig.text(box.x0 + sp.mm_to_in(dx_mm) / w, box.y1 + sp.mm_to_in(dy_mm) / h, letter.lower(),
             fontsize=sp.NATURE_PANEL_LABEL_PT, fontweight="bold", color="black",
             ha="left", va="bottom")


def _open(ax) -> None:
    """Data axes: left and bottom spines only."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(which="both", top=False, right=False)


def _bare(ax) -> None:
    """Image axes: no spines, no tick marks."""
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(which="both", length=0, top=False, right=False)


def _title(ax, text: str, **kw) -> None:
    ax.set_title(text, loc="left", fontsize=TICK_PT, pad=2.5, linespacing=1.1, **kw)


def _auc(a: np.ndarray, b: np.ndarray) -> float:
    """Probability that a draw from ``a`` exceeds one from ``b`` (ties count half)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum())
                 / (len(a) * len(b)))


# --------------------------------------------------------------------------
# a  unit quality
# --------------------------------------------------------------------------
def quality_table() -> pd.DataFrame:
    f = DATA / "quality_metrics_cohort7.pkl"
    if not f.exists():
        raise FileNotFoundError(f"{f} is missing; run scripts/paper/quality_metrics.py first")
    d = _pkl(f)
    if FANO_COL not in d["table"] or d.get("fano_bin_s") != 0.5:
        raise ValueError(f"{f} has no 0.5-s Fano factor; rerun scripts/paper/quality_metrics.py")
    return d["table"]


def panel_a(fig, spec) -> None:
    full = quality_table()
    _expect("clusters before exclusion", len(full), 16911)
    t = full[~full.animal.isin(QUALITY_EXCLUDED)]
    q = t[t.quality]
    n_rec = t.groupby(["animal", "recording"]).ngroups
    _expect("clusters", len(t), 13710)
    _expect("quality cells", len(q), 9099)
    _expect("animal-recordings", n_rec, 45)
    gs = spec.subgridspec(1, 4, wspace=0.42)
    # (column, x label, bins, log x, threshold, applied?, which side passes)
    specs = [
        ("rpv_ratio", "Refractory contamination ratio", np.logspace(-3, 2, 41), True,
         REFERENCE["rpv_ratio"], False, "below"),
        (FANO_COL, "Fano factor (0.5-s bins)", np.logspace(np.log10(0.5), 2.5, 41), True,
         REFERENCE[FANO_COL], False, "below"),
        ("cv_isi", "CV of inter-spike interval", np.logspace(np.log10(0.5), 2.5, 41), True,
         APPLIED["cv_isi"], True, "below"),
        ("presence_ratio", "Presence ratio (1-min bins)", np.linspace(0, 1, 41), False,
         APPLIED["presence_ratio"], True, "above"),
    ]
    for k, (col, xlabel, bins, logx, thr, applied, side) in enumerate(specs):
        ax = fig.add_subplot(gs[k])
        _open(ax)

        def clipped(d):
            v = d[col].to_numpy(float)
            v = v[~np.isnan(v)]
            return np.clip(v, bins[0], bins[-1])          # zeros and inf land in the end bins

        ax.hist(clipped(t), bins=bins, color=LIGHT, label="all sorted clusters")
        ax.hist(clipped(q), bins=bins, color=BLUE, label="quality cells")
        if logx:
            ax.set_xscale("log")
        # linear counts, each metric on its own scale; headroom for the threshold note
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
        ax.yaxis.set_major_locator(plt.MaxNLocator(3, integer=True))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(
            lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
        ax.axvline(thr, color=BLACK, lw=0.8, ls=DASH)
        pass_all = (t[col] <= thr).mean() if side == "below" else (t[col] >= thr).mean()
        note = f"{'≤' if side == 'below' else '≥'} {thr:g}"
        frac = f"{100 * pass_all:.0f}% of clusters"      # every metric over all sorted clusters
        # the note sits on the failing side of the line, where the bars are low
        ax.text(0.99 if side == "below" else 0.02, 0.99, f"{note}\n{frac}", transform=ax.transAxes,
                ha="right" if side == "below" else "left", va="top", fontsize=SMALL_PT,
                color=BLACK, linespacing=1.1)
        ax.set_xlabel(xlabel, fontsize=TICK_PT, linespacing=1.05)
        if k == 0:
            ax.set_ylabel("Clusters")
            ax.set_xticks([1e-3, 1e-1, 1e1], ["≤0.001", "0.1", "10"])
            ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, borderaxespad=0,
                      handlelength=0.9, handleheight=0.7, columnspacing=1.2, handletextpad=0.4)
        if col in (FANO_COL, "cv_isi"):
            ax.set_xticks([1, 10, 100], ["1", "10", "100"])
    fig.text(spec.get_position(fig).x1, spec.get_position(fig).y1 + 0.008,
             f"{len(t):,} clusters, {len(q):,} quality cells; {n_rec} animal-recordings, "
             f"{t.animal.nunique()} rats, {t.date.nunique()} days",
             ha="right", va="bottom", fontsize=TICK_PT)
    _expect("clusters within each limit (%): contamination, Fano, CV ISI, presence",
            [round(100 * float((t.rpv_ratio <= REFERENCE["rpv_ratio"]).mean())),
             round(100 * float((t[FANO_COL] <= REFERENCE[FANO_COL]).mean())),
             round(100 * float((t.cv_isi <= APPLIED["cv_isi"]).mean())),
             round(100 * float((t.presence_ratio >= APPLIED["presence_ratio"]).mean()))],
            [89, 84, 87, 82])


# --------------------------------------------------------------------------
# b  example cells
# --------------------------------------------------------------------------
def load_quality_spikes() -> dict:
    """Spike times of rat631's quality cells on the merge-day morning recording."""
    from ingestion.data_paths import DataStorageManager
    from ingestion.kilosort_data_import import load_kilosort_data
    dsm = DataStorageManager(_short(FOCAL), SESSION, auto_load=True)
    ks = load_kilosort_data(dsm.get_kilosort_path())
    cids, st = ks.get_filtered_cells_spike_times()
    ids = list(ks.ks_ids)
    return {"cluster_ids": [int(c) for c in cids], "spikes": [np.asarray(s) for s in st],
            "depth": {int(c): float(ks.DV[ids.index(c)]) for c in cids}}


def _raster_peth(fig, spec, spikes, groups, title, show_y: bool, show_x: bool,
                 window=(-2.0, 3.0), bw=0.2):
    """Raster above a PETH. ``groups`` = [(label, event_times, colour)]; encounters in time order."""
    gs = spec.subgridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.07)
    axr, axp = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    lo, hi = window
    edges = np.arange(lo, hi + 1e-9, bw)
    cen = edges[:-1] + bw / 2
    row = 0
    for label, tt, color in groups:
        tt = np.sort(tt)
        counts = []
        for t0 in tt:
            s = spikes[(spikes >= t0 + lo) & (spikes < t0 + hi)] - t0
            axr.vlines(s, row, row + 0.92, color=color, lw=0.45)
            counts.append(np.histogram(s, edges)[0] / bw)
            row += 1
        counts = np.array(counts)
        m, se = counts.mean(0), counts.std(0) / np.sqrt(len(counts))
        axp.fill_between(cen, m - se, m + se, color=color, alpha=0.25, lw=0)
        axp.plot(cen, m, color=color, lw=1.0, label=f"{label} (n = {len(tt)})")
        row += 3
    for a in (axr, axp):
        a.axvline(0, color=GREY, lw=0.5, ls=DASH)
        a.set_xlim(lo, hi)
        _open(a)
    axr.set_ylim(row - 3, -1)
    axr.set_yticks([])
    axr.tick_params(labelbottom=False, length=0)
    for s in ("left", "bottom"):
        axr.spines[s].set_visible(False)
    _title(axr, title)
    axp.set_ylim(0, axp.get_ylim()[1] * 1.55)
    axp.set_xticks([-2, 0, 2])
    if show_x:
        axp.set_xlabel("Time from encounter onset (s)")
    if show_y:
        axr.set_ylabel("Encounters")
        axp.set_ylabel("Rate (Hz)")
    axp.legend(loc="upper left", borderaxespad=0.1, handlelength=0.9, labelspacing=0.15,
               fontsize=SMALL_PT, handletextpad=0.4)


def _resp(spikes, tt, lo=0.0, hi=2.0):
    return (np.searchsorted(spikes, tt + hi) - np.searchsorted(spikes, tt + lo)) / (hi - lo)


def panel_b(fig, spec) -> None:
    cells = _cached(f"spikes_{FOCAL}_{SESSION}_quality", load_quality_spikes)
    spikes = dict(zip(cells["cluster_ids"], cells["spikes"]))
    dec = _pkl(POSTER_DATA / "decode_summary.pkl")[FOCAL]
    t, lab = np.asarray(dec["event_times"]), np.asarray(dec["labels"])
    _expect("encounters with the two partners", {p: int((lab == p).sum()) for p in ("rat629", "rat635")},
            {"rat629": 57, "rat635": 55})
    fdr = refined_fdr()
    row = fdr[fdr.animal_id == FOCAL].set_index("cluster_id")
    gs = spec.subgridspec(1, 3, wspace=0.3)
    for j, cid in enumerate(EXAMPLE_CELLS):
        _expect(f"cell {cid} FDR-significant", bool(row.loc[cid, "significant"]), True)
        s = spikes[cid]
        auc = _auc(_resp(s, t[lab == "rat635"]), _resp(s, t[lab == "rat629"]))
        groups = [(f"with {_short(p)}", t[lab == p], PARTNER[p]) for p in ("rat629", "rat635")]
        _raster_peth(fig, gs[j], s, groups,
                     f"Cell {cid}\nAUC {auc:.2f}, q = {row.loc[cid, 'q_value']:.3f}",
                     show_y=(j == 0), show_x=(j == 1))
    # single-partner cell: its partner against every other scored partner
    bc = pd.read_csv(REPO / "results" / "opponent_barcode" / "barcode_opponent_cells.csv")
    r = bc[(bc.animal_id == FOCAL) & (bc.cluster_id == NAME_TAG_CELL)].iloc[0]
    dv = r[[c for c in bc.columns if c.startswith("d_")]].dropna().astype(float)
    _expect(f"cell {NAME_TAG_CELL} passes only {NAME_TAG_OPP}",
            [c[2:] for c in dv.index[dv > 0.5]], [NAME_TAG_OPP])
    ev = _pkl(POSTER_DATA / f"nametag_events_{FOCAL}.pkl")
    te, le = np.asarray(ev["t"]), np.asarray(ev["labels"])
    sel = le == NAME_TAG_OPP
    n_other = len(set(le)) - 1
    s = spikes[NAME_TAG_CELL]
    auc = _auc(_resp(s, te[sel]), _resp(s, te[~sel]))
    groups = [(f"with {_short(NAME_TAG_OPP)}", te[sel], PARTNER[NAME_TAG_OPP]),
              (f"{n_other} other partners", te[~sel], GREY)]
    _raster_peth(fig, gs[2], s, groups,
                 f"Cell {NAME_TAG_CELL}, one partner only\nAUC {auc:.2f}, "
                 f"d = {dv['d_' + NAME_TAG_OPP]:.1f}", show_y=False, show_x=False)


# --------------------------------------------------------------------------
# c  per-cell decoding, every rat shown
# --------------------------------------------------------------------------
def panel_c(fig, spec) -> None:
    facts = _facts()
    fdr = refined_fdr()
    gs = spec.subgridspec(2, 3, wspace=0.5, hspace=0.95)
    bins = np.arange(0.2, 0.9001, 0.025)
    stats, first = [], None
    for k, (animal, session, cohort) in enumerate(TARGETS):
        d = fdr[(fdr.animal_id == animal) & (fdr.session_id == session)].set_index("cluster_id")
        cells = decode_cache(animal, session)["cell_results"]
        _expect(f"{animal}: refined-FDR cells present in the cached decode",
                all(c in cells for c in d.index), True)
        bal = np.array([cells[c]["balanced_accuracy"] for c in d.index], float)
        sig = d.significant.to_numpy(bool)
        pr = facts["per_rat"][animal]
        _expect(f"{animal} significant cells", int(sig.sum()), pr["n_sig"])
        _expect(f"{animal} cells tested", int(sig.size), pr["n_cells"])
        ax = fig.add_subplot(gs[k // 3, k % 3])
        first = first or ax
        _open(ax)
        ax.hist([bal[sig], bal[~sig]], bins=bins, stacked=True, color=[SIG, NULL])
        ax.axvline(0.5, color=BLACK, lw=0.5, ls=DASH)
        ax.set_xlim(0.2, 0.9)
        ax.set_xticks([0.3, 0.5, 0.7, 0.9])
        cc = list(pr["class_counts"].values())
        _title(ax, f"{_short(animal)} · {cohort}\n{int(sig.sum())}/{sig.size} cells")
        ax.text(0.98, 0.96, f"{cc[0]}/{cc[1]}\nenc.", transform=ax.transAxes,
                ha="right", va="top", fontsize=SMALL_PT, color="#555555", linespacing=1.05)
        if k % 3 == 0:
            ax.set_ylabel("Cells")
        if k == 4:
            ax.set_xlabel("Balanced accuracy")
        stats.append((animal, int(sig.sum()), int(sig.size)))
    _expect("rat631", stats[0][1:], (21, 149))
    _expect("rat630", stats[1][1:], (5, 114))
    _expect("rat4679", stats[2][1:], (36, 576))
    first.hist([], color=SIG, label="q < 0.05 (BH within rat)")
    first.hist([], color=NULL, label="not significant")
    first.legend(loc="lower left", bbox_to_anchor=(0.0, 1.42), ncol=2, borderaxespad=0,
                 handlelength=0.9, handleheight=0.7, columnspacing=1.0, handletextpad=0.4)
    ax = fig.add_subplot(gs[1, 2])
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


# --------------------------------------------------------------------------
# d  name-tag cells
# --------------------------------------------------------------------------
def panel_d(fig, spec) -> None:
    facts = _facts()
    rep = _pkl(POSTER_DATA / "barcode_rat631_replication.pkl")
    names = [_short(n) for n in rep["names"]]
    K = len(names)
    gs = spec.subgridspec(1, 3, width_ratios=[1.1, 0.8, 1.0], wspace=0.55)

    d_odd, d_even, ok = _halves(rep)
    pref = np.argmax(d_odd, 1)
    order = [i for i in np.lexsort((-d_odd[np.arange(len(pref)), pref], pref)) if ok[i]]
    ax = fig.add_subplot(gs[0])
    _bare(ax)
    im = ax.imshow(d_even[order], cmap=DIV, vmin=-1, vmax=1, aspect="auto", interpolation="nearest")
    for b in np.flatnonzero(np.diff(pref[order])) + 0.5:
        ax.axhline(b, color=BLACK, lw=0.3)
    ax.set_xticks(range(K), [f"{n}\n{c}" for n, c in zip(names, rep["counts"])], fontsize=SMALL_PT)
    ax.set_yticks([])
    ax.set_xlabel("Partner (encounters below)")
    ax.set_ylabel(f"{len(order)} cells, grouped by preferred\npartner on odd encounters",
                  fontsize=TICK_PT)
    _title(ax, "Selectivity on even encounters")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=[-1, 0, 1])
    cb.set_label("Effect size d", fontsize=TICK_PT, labelpad=1)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=1.5, labelsize=SMALL_PT, right=True, left=False)

    m = preferred_partner_agreement(rep)
    _expect("name-tag cells entering the replication test", int(m.sum()), rep["rep_n"])
    _expect("preferred-partner replication", float(np.trace(m) / m.sum()), rep["rep"], 1e-9)
    ax = fig.add_subplot(gs[1])
    _bare(ax)
    ax.imshow(m, cmap=SEQ, vmin=0, vmax=m.max())
    for (i, j), v in np.ndenumerate(m):
        if v:
            ax.text(j, i, str(v), ha="center", va="center", fontsize=SMALL_PT - 0.5,
                    color="white" if v > 0.55 * m.max() else BLACK)
    for i in range(K):
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fc="none", ec=BLACK, lw=0.6))
    ax.set_xticks(range(K), names, rotation=90, fontsize=SMALL_PT)
    ax.set_yticks(range(K), names, fontsize=SMALL_PT)
    ax.set_xlabel("Best partner, held-out half", fontsize=TICK_PT)
    ax.set_ylabel("Preferred partner,\nselecting half", fontsize=TICK_PT)
    _title(ax, f"Same partner: {100 * rep['rep']:.0f}% (chance {100 / K:.1f}%)\n"
               f"free shuffle p = {rep['rep_p']:.3f}, n = {rep['rep_n']}")

    ax = fig.add_subplot(gs[2])
    _open(ax)
    for i, (animal, _, cohort) in enumerate(TARGETS):
        b = facts["barcode"][animal]
        ax.plot([i, i], [100 * b["null_lo"], 100 * b["null_hi"]], color=NULL, lw=4.5,
                solid_capstyle="butt", zorder=1)
        ax.plot([i - 0.24, i + 0.24], [100 * b["null_mean"]] * 2, color="#555555", lw=0.8, zorder=2)
        both = b["p_free"] < 0.05 and b["p_block"] < 0.05
        ax.scatter(i, 100 * b["obs"], s=14, zorder=3, color=SIG if both else "white",
                   edgecolor=SIG if both else BLACK, lw=0.7)
        ax.text(i, 100 * max(b["obs"], b["null_hi"]) + 2.2,
                f"{b['p_block']:.3f}".replace("0.", ".", 1), ha="center", va="bottom",
                fontsize=SMALL_PT, color=BLACK)
    ax.set_xticks(range(len(TARGETS)), [_short(a) for a, _, _ in TARGETS], fontsize=SMALL_PT + 0.5)
    ax.set_xlim(-0.6, len(TARGETS) - 0.4)
    ax.set_ylim(0, 70)
    ax.set_ylabel("Single-partner cells (%)")
    ax.set_xlabel("Rat")
    _title(ax, "Against shuffled partner labels\n(p: shuffle within 15-min blocks)")
    ax.scatter([], [], s=14, color=SIG, label="p < .05, both nulls")
    ax.scatter([], [], s=14, color="white", edgecolor=BLACK, lw=0.7, label="not significant")
    ax.add_patch(Rectangle((0, 0), 0, 0, fc=NULL, ec="none", label="shuffle null, 95%"))
    ax.legend(loc="upper right", borderaxespad=0, handletextpad=0.4, labelspacing=0.2,
              handlelength=0.9, handleheight=0.8, fontsize=SMALL_PT)
    b = facts["barcode"][FOCAL]
    _expect("rat631 single-partner cells (%)", round(100 * b["obs"], 1), 33.6)
    _expect("rat631 null mean (%)", round(100 * b["null_mean"], 1), 19.0)


# --------------------------------------------------------------------------
# e-i  controls (results/paper/data/controls, written by run_controls.py)
# --------------------------------------------------------------------------
CTRL = DATA / "controls"
ANIMAL = {"rat631": BLACK, "rat630": BLUE, "rat4679": PURPLE, "rat613": "#882255",
          "rat615": "#999933"}
LADDER = [("rat631", "20251216"), ("rat630", "20251216"), ("rat4679", "20260929")]
RUNGS = [("published", "published folds,\nfree shuffle"),
         ("block_null", "15-min block\nshuffle"),
         ("time_folds", "+ contiguous\nfolds"),
         ("baseline", "+ baseline\nsubtracted"),
         ("circular_shift", "circular\nshift null"),
         ("matched", "position/speed\nmatched")]
HELD_OUT_DAYS = (12, 15, 19, 22)
MERGE = 16


def _ctrl(name: str):
    f = CTRL / f"{name}.pkl"
    if not f.exists():
        raise FileNotFoundError(f"{f} is missing; run scripts/paper/run_controls.py first")
    return _pkl(f)


def _p_text(p: float) -> str:
    return f"{p:.3f}".replace("0.", ".", 1)


def panel_e(fig, spec) -> None:
    """Identity score minus its null mean under each control, one dot per rat."""
    ax = fig.add_subplot(spec.subgridspec(1, 2, width_ratios=[0.42, 1.0], wspace=0.0)[1])
    _open(ax)
    off = {a: d for (a, _), d in zip(LADDER, (-0.26, 0.0, 0.26))}
    xs = []
    for animal, session in LADDER:
        lad = _ctrl(f"ladder_{animal}_{session}")
        for i, (key, _) in enumerate(RUNGS):
            r = lad["rungs"].get(key)
            if r is None:
                continue
            y = i + off[animal]
            lo, hi = np.asarray(r["null_ci"], float) - r["null_mean"]
            ax.plot([100 * lo, 100 * hi], [y, y], color=NULL, lw=2.2, solid_capstyle="butt",
                    zorder=1)
            sig = r["p_population"] < 0.05
            ax.scatter(100 * r["effect"], y, s=9, zorder=3, lw=0.6,
                       color=ANIMAL[animal] if sig else "white", edgecolor=ANIMAL[animal])
            xs += [100 * r["effect"], 100 * hi, 100 * lo]
    ax.axvline(0, color=BLACK, lw=0.5, ls=DASH)
    ax.set_yticks(range(len(RUNGS)), [lab for _, lab in RUNGS], fontsize=SMALL_PT, linespacing=0.95)
    ax.set_ylim(len(RUNGS) - 0.45, -0.95)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Score − null mean (% bal. acc.)", fontsize=TICK_PT)
    for k, (animal, _) in enumerate(LADDER):
        ax.text(0.02 + 0.33 * k, 1.0, _short(animal), transform=ax.transAxes, color=ANIMAL[animal],
                fontsize=TICK_PT, va="bottom", ha="left", fontweight="bold")
    ax.set_xlim(min(xs) - 0.6, max(xs) + 4.5)          # room on the right for the note
    ax.set_xticks([-5, 0, 5])
    ax.text(1.0, 0.46, "filled: p < .05\nbar: null 95%", transform=ax.transAxes, ha="right",
            va="center", fontsize=SMALL_PT, color="#555555", linespacing=1.05)
    r631 = _ctrl("ladder_rat631_20251216")
    _expect("rat631 encounters in the ladder", r631["n_events"], 112)


def panel_f(fig, spec) -> None:
    """Population decoding around encounter onset; null band for rat631."""
    ax = fig.add_subplot(spec)
    _open(ax)
    # Each rat against its own null mean: the time structure alone gives the population
    # decoder 0.47-0.71 balanced accuracy, differently in each rat, so raw accuracy
    # against a 0.5 line would mislead.
    top, n_sig = 0.0, {}
    for k, (animal, session) in enumerate(LADDER):
        r = _ctrl(f"time_{animal}_{session}")
        t = np.asarray(r["t_centers"], float)
        eff = 100 * (np.asarray(r["observed"], float) - np.asarray(r["null_mean"], float))
        ax.plot(t, eff, color=ANIMAL[animal], lw=0.9, zorder=3 - k)
        top = max(top, eff.max())
    for k, (animal, session) in enumerate(LADDER):
        r = _ctrl(f"time_{animal}_{session}")
        t = np.asarray(r["t_centers"], float)
        sig = np.asarray(r["p_max"], float) < 0.05
        n_sig[animal] = int(sig.sum())
        y = top + 2.0 * (k + 1.5)
        for ti in t[sig]:
            ax.plot([ti - 0.125, ti + 0.125], [y, y], color=ANIMAL[animal], lw=1.2,
                    solid_capstyle="butt")
        ax.text(0.03 + 0.33 * k, 1.0, _short(animal), transform=ax.transAxes, color=ANIMAL[animal],
                fontsize=TICK_PT, va="bottom", ha="left", fontweight="bold")
    ax.axhline(0, color=BLACK, lw=0.5, ls=DASH)
    ax.axvline(0, color=GREY, lw=0.5, ls=DASH)
    ax.set_xlim(-3.2, 4.2)
    ax.set_xticks([-2, 0, 2, 4])
    ax.set_xlabel("Time from onset (s)", fontsize=TICK_PT)
    ax.set_ylabel("Population decoding\n− null mean (%)", fontsize=TICK_PT, linespacing=1.0)
    ax.text(0.03, 0.9, "bars: corrected\np < .05", transform=ax.transAxes, ha="left",
            va="top", fontsize=SMALL_PT, color="#555555", linespacing=1.05)
    _expect("windows passing the corrected test", n_sig,
            {"rat631": 0, "rat630": 0, "rat4679": 15})


def days_table() -> pd.DataFrame:
    res = _ctrl("days_exploratory")
    rows = []
    for key, r in res.items():
        animal, rec = key.split("|")
        if r.get("status") != "success":
            rows.append({"animal": animal, "recording": rec, "run": False})
            continue
        s = r["significance_population"]
        rows.append({"animal": animal, "recording": rec, "run": True, "day": int(rec[6:8]),
                     "effect": s["effect"], "lo": s["null_ci"][0] - s["null_mean"],
                     "hi": s["null_ci"][1] - s["null_mean"], "p": s["p_population"],
                     "n_events": s["n_events"], "resolvable": s.get("resolvable", True)})
    d = pd.DataFrame(rows)
    # Benjamini-Hochberg at the lab notebook's denominator for this family (declared tests
    # less those excluded by the a-priori inclusion rule), never a count made here.
    import sqlite3
    from analysis._common._stats_utils import benjamini_hochberg
    from database.lab_notebook import LabNotebook
    with sqlite3.connect(REPO / "habitat_pipeline.db") as con:
        (fam_id,) = con.execute("select id from test_families where name like "
                                "'paper fig v2, panel g:%'").fetchone()
    n_tests = LabNotebook().family_denominator(fam_id)["n_tests_for_correction"]
    p_run = d.p[d.run].to_numpy(float)
    q = benjamini_hochberg(np.concatenate([p_run, np.ones(n_tests - len(p_run))]))[:len(p_run)]
    d["q"] = np.nan
    d.loc[d.run, "q"] = q
    d.attrs["n_tests"] = int(n_tests)
    return d


def panel_g(fig, spec) -> None:
    """FERAL-labelled identity score per animal-recording and day (exploratory days)."""
    d = days_table()
    run = d[d.run]
    ax = fig.add_subplot(spec)
    _open(ax)
    animals = [a for a in ("rat613", "rat615", "rat630", "rat631") if (run.animal == a).any()]
    for h in HELD_OUT_DAYS:
        ax.axvspan(h - 0.5, h + 0.5, color="#ececec", lw=0, zorder=0)
    for a_i, a in enumerate(animals):
        sub = run[run.animal == a]
        for day, grp in sub.groupby("day"):
            for j, (_, r) in enumerate(grp.sort_values("recording").iterrows()):
                x = day + (a_i - (len(animals) - 1) / 2) * 0.2 + (j - (len(grp) - 1) / 2) * 0.06
                ax.plot([x, x], [100 * r.lo, 100 * r.hi], color=NULL, lw=0.6, zorder=1)
                ax.scatter(x, 100 * r.effect, s=6, zorder=3, lw=0.5,
                           color=ANIMAL[a] if r.q < 0.05 else "white", edgecolor=ANIMAL[a])
        ax.text(0.02 + 0.25 * a_i, 1.0, _short(a), transform=ax.transAxes, color=ANIMAL[a],
                fontsize=TICK_PT, va="bottom", ha="left", fontweight="bold")
    ax.axhline(0, color=BLACK, lw=0.5, ls=DASH)
    ax.axvline(MERGE - 0.5, color=BLACK, lw=0.6)
    ax.set_xlim(9.4, 22.6)
    ax.set_xticks([10, 12, 14, 16, 18, 20, 22])
    ax.set_xlabel("December 2025 (automatic events)", fontsize=TICK_PT)
    ax.set_ylabel("Score − null mean (%)", fontsize=TICK_PT)
    ax.text(0.09, 0.02, f"filled: q < .05\n({d.attrs['n_tests']} tests)\ngrey: held out",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=SMALL_PT, color="#555555",
            linespacing=1.05)
    _expect("animal-recordings declared / in the denominator / run / passing BH",
            (len(d), d.attrs["n_tests"], int(d.run.sum()), int((d.q < 0.05).sum())),
            (44, 35, 35, 3))


def panel_h(fig, spec) -> None:
    """Power against the number of encounters, and the three label sources on the merge day."""
    gs = spec.subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.75)
    pw = _ctrl("power_rat631_20251216")
    ax = fig.add_subplot(gs[0])
    _open(ax)
    n = np.asarray(pw["n_per_class_grid"], float)
    ax.plot(n, 100 * np.asarray(pw["power"], float), color=BLACK, lw=0.9, marker="o", ms=2.2)
    ax.axhline(5, color=BLACK, lw=0.5, ls=DASH)
    ax.set_ylim(0, 50)
    ax.set_yticks([0, 25, 50])
    ax.set_xlabel("Encounters\nper partner", fontsize=TICK_PT, linespacing=1.0)
    ax.set_ylabel("Random subsets\nwith p < .05 (%)", fontsize=TICK_PT, linespacing=1.0)
    _title(ax, f"{_short(FOCAL)} subsets")
    _expect("subsets of 40 per partner passing (%)",
            round(100 * float(np.asarray(pw["power"])[list(n).index(40)])), 32)

    ax = fig.add_subplot(gs[1])
    _open(ax)
    days = _ctrl("days_exploratory")
    labels = ["hand", "FERAL", "prox."]
    for a_i, animal in enumerate(("rat631", "rat630")):
        lad = _ctrl(f"ladder_{animal}_20251216")["rungs"]["time_folds"]
        fer = days.get(f"{animal}|20251216_094334", {})
        fer = fer.get("significance_population") if fer.get("status") == "success" else None
        prox = _ctrl(f"sources_{animal}_20251216").get("test")
        for i, r in enumerate((lad, fer, prox)):
            if r is None:
                continue
            x = i + (a_i - 0.5) * 0.3
            lo, hi = np.asarray(r["null_ci"], float) - r["null_mean"]
            ax.plot([x, x], [100 * lo, 100 * hi], color=NULL, lw=2.0, solid_capstyle="butt")
            ax.scatter(x, 100 * r["effect"], s=9, zorder=3, lw=0.6, edgecolor=ANIMAL[animal],
                       color=ANIMAL[animal] if r["p_population"] < 0.05 else "white")
        ax.text(0.04 + 0.45 * a_i, 1.0, _short(animal), transform=ax.transAxes,
                color=ANIMAL[animal], fontsize=TICK_PT, va="bottom", ha="left", fontweight="bold")
    ax.axhline(0, color=BLACK, lw=0.5, ls=DASH)
    ax.set_xticks(range(3), labels, fontsize=SMALL_PT, rotation=40, ha="right",
                  rotation_mode="anchor")
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("Score − null (%)", fontsize=TICK_PT)


def panel_i(fig, spec) -> None:
    """Distance from the probe tip of identity cells against the other quality cells."""
    dep = _ctrl("depth")
    ax = fig.add_subplot(spec)
    _open(ax)
    rng = np.random.default_rng(0)
    for i, (animal, _) in enumerate(LADDER):
        t = dep[animal]["table"]
        sig = t.significant.to_numpy(bool)
        y = t.depth.to_numpy(float) / 1000
        ax.scatter(i - 0.17 + rng.uniform(-0.1, 0.1, (~sig).sum()), y[~sig], s=1.2, color=NULL,
                   lw=0, zorder=1)
        ax.scatter(i + 0.2 + rng.uniform(-0.07, 0.07, sig.sum()), y[sig], s=4, color=SIG, lw=0,
                   zorder=2)
        ax.text(i, 1.0, _p_text(dep[animal]["p"]), transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=SMALL_PT)
    ax.set_xticks(range(len(LADDER)), [_short(a) for a, _ in LADDER], fontsize=SMALL_PT)
    ax.set_xlim(-0.5, len(LADDER) - 0.5)
    ax.set_ylabel("From probe tip (mm)", fontsize=TICK_PT)
    ax.set_xlabel("Rat", fontsize=TICK_PT)
    ax.text(0.03, 0.02, "identity\ncells", transform=ax.transAxes, color=SIG, fontsize=SMALL_PT,
            ha="left", va="bottom", linespacing=1.0)
    _expect("rat631 identity cells with a depth", dep["rat631"]["n_sig"], 21)


PANELS = {"a": panel_a, "b": panel_b, "c": panel_c, "d": panel_d, "e": panel_e, "f": panel_f,
          "g": panel_g, "h": panel_h, "i": panel_i}


def build(panels) -> plt.Figure:
    figsize = sp.set_nature_style(width="double", height_mm=FIG_H_MM, base_font_pt=TICK_PT)
    # The panels sit on a manual grid, so the style's constrained layout is switched off
    # (it also cannot solve this many nested grids).
    plt.rcParams["figure.constrained_layout.use"] = False
    fig = plt.figure(figsize=figsize, layout="none")
    # rows in millimetres: panel, spacer, panel, ... (with the margins they sum to the
    # figure height)
    rows = [16.5, 15.5, 39.0, 13.0, 28.0, 15.5, 25.5]
    top_mm, bottom_mm = 8.0, 9.0
    assert abs(sum(rows) + top_mm + bottom_mm - FIG_H_MM) < 0.01, sum(rows) + top_mm + bottom_mm
    outer = fig.add_gridspec(len(rows), 1, height_ratios=rows, hspace=0.0, left=0.06, right=0.985,
                             top=1 - top_mm / FIG_H_MM, bottom=bottom_mm / FIG_H_MM)
    r2 = outer[2].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.22)
    r4 = outer[6].subgridspec(1, 5, width_ratios=[1.45, 1.0, 1.25, 1.25, 0.8], wspace=0.55)
    specs = {"a": outer[0], "b": r2[0], "c": r2[1], "d": outer[4],
             "e": r4[0], "f": r4[1], "g": r4[2], "h": r4[3], "i": r4[4]}
    for letter, spec in specs.items():
        if letter not in PANELS:
            continue
        _letter(fig, spec, letter, dy_mm=4.5)
        if letter in panels:
            PANELS[letter](fig, spec)
    return fig


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--panels", nargs="+", default=list(PANELS), choices=list(PANELS))
    p.add_argument("--name", default=f"fig_ephys_summary_v{VERSION}")
    args = p.parse_args(argv)
    fig = build(set(args.panels))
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

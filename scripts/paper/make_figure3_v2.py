"""Figure 3, version 2: partner and housing-group decoding in the five merge-day sessions.

Second version of manuscript Figure 3 (Misha, 2026-12-01). Version 1
(``make_figure3.py`` -> ``fig3_frontal_units.*``) is kept as it was. The
unit-quality panel moved to ``make_figure_s1.py``; the waveform, response
heat-map and increase/decrease panels are dropped. Everything here is the five
merge-day recordings: rats 631 and 630 (cohort 7, 20251216) and rats 4679, 4678
and 5675 (cohort 9, 20260929).

  a  three example cells, the two decoded partners   results/paper/data/fig34/<rat>.pkl
  b  per-cell partner decoding, every rat            results/event_decoding/refined_fdr_opponent.csv
  c  population decoding around encounter onset      results/paper/data/controls/time_*.pkl
  d  spatial control, rats 631 and 630               results/paper/data/controls/ladder_*.pkl
  e  per-cell housing-group decoding, every rat      .gui_cache/all_sessions_accuracy (copied to
                                                     results/paper/data/fig3v2_group_cells.pkl)
  f  population group decoding around onset          results/paper/data/controls/grouptime_*.pkl
  g  partner against group decoding, cell by cell    b and e

Panel f was added on 2026-12-01 (Misha), which moved the cell-by-cell comparison from f to g
and narrowed panel e (its fraction-significant axis is gone; the counts are in the titles).

Rerun 2026-12-08 on the rescored cohort-9 merge-day events (20260929_behavior_event_df.csv,
409 -> 944 rows, md5 d0fb5b60; Misha). Panels c and f now read notebook families 34 and 35,
which supersede 12 and 15; the cohort-7 tests in them reproduce exactly. Every cohort-9
number in a, b, c, e, f and g moved; the cohort-7 ones did not. The values the figure was
first written for are in git history and in results/paper/data/controls/superseded_20261208/.

What the legend has to say, because the panels do not:

* Panels a, b, e and g use the published scheme (shuffled folds, free label
  shuffle). The cohort-7 partner result does not survive time-in-session
  controls (``run_controls.py``).
* Panels c and f are the controlled tests (contiguous folds, 15-min block shuffle).
  A window is marked when it passes the max-statistic correction across windows
  and its rat passes Benjamini-Hochberg across the five rats of the declared
  family. Rats 4678 and 5675 were added to panel c's family on 2026-12-01, after
  the first three results were known. Panel f's family was declared after an
  exploratory run of the same test on rat 631 had been seen, so its rat 631
  result is not a prediction. Both families were rerun on the rescored cohort-9
  events (2026-12-08) after the old-scoring results were known, with settings
  unchanged. In panel c rat 4678 has one window (1.5 s) that passes within the
  rat (p = .034) and is not marked (q = .057 across rats). In panel f rat 4678's
  marked windows include one before onset (-0.75 s, p = .016).
* Panel f pools every partner; it has no position control, and about two thirds
  of rat 631's own-group encounters are with its two most frequent partners.
* Panel d covers cohort 7 only: cohort 9 has no tracking.
* Panel a's cells are chosen for illustration (see ``EXAMPLES``).

    python scripts/paper/fig34_data.py                   # once, reads the share
    python scripts/paper/run_controls.py time grouptime  # once, reads the share
    python scripts/paper/make_figure3_v2.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import make_figure_v2 as v2  # noqa: E402  (style, colours and shared helpers)
from make_figure_v2 import (BLACK, BLUE, DASH, GREY, NULL, ORANGE, OUT, REPO, SIG, SKY,  # noqa: E402
                            SMALL_PT, TICK_PT, _ctrl, _expect, _letter, _open, _short, _title,
                            plt, sp)
from make_figure import TARGETS, _cached, _wilson, decode_cache, refined_fdr  # noqa: E402
from make_figure3 import RESPONSE, panel_f as panel_partner_cells, rat  # noqa: E402

FIG_H_MM = 170.0
FIRST, SECOND = ORANGE, SKY        # a rat's two most frequent partners, by encounter count
APT_FRAME = (4500, 2050)           # px; the tracking video the ladder's positions come from
# (rat, unit). Chosen for illustration (Misha, 2026-12-01: similar before onset, different
# after, consistent within each partner). Candidates were the FDR-significant partner cells
# of rats 631, 630 and 4679 (panel b). Each was scored on the AUC between the two partners of
# the rate in 0-1.5 s, required to keep its sign on odd and even encounters and in the first
# and second half of the session, with the two partners' rates before onset (-3 to 0 s) close.
# The three were then picked by eye from a contact sheet, at most two per rat. Rat 630's five
# cells all differ between partners before onset, so none is shown.
# The choice was made on the old cohort-9 scoring (409 rows). On the rescored events (2026-12-08)
# rat 4679 unit 760 is still FDR-significant (q = .010) but its AUC fell from 0.87 to 0.73; it is
# kept, not re-picked (re-picking is Misha's call).
EXAMPLES = [("rat631", 1119), ("rat631", 669), ("rat4679", 760)]
EXAMPLE_AUC = [0.67, 0.73, 0.73]   # preferred partner against the other, rate in 0-1.5 s

# recording behind each rat's housing-group decode (plot_all_sessions_accuracy.py)
GROUP_RECORDING = {"rat631": ("20251216_094334", None), "rat630": ("20251216_094334", None),
                   "rat4679": ("20260929_095542", "config/cohort9_paths.json"),
                   "rat4678": ("20260929_095542", "config/cohort9_paths.json"),
                   "rat5675": ("20260929_095542", "config/cohort9_paths.json")}
GROUP_SIG = {"rat631": (23, 149), "rat630": (0, 114), "rat4679": (17, 576), "rat4678": (0, 389),
             "rat5675": (50, 518)}
# panel b: partner-significant cells / cells tested (refined_fdr_opponent.csv, 2026-12-08)
PARTNER_SIG = {"rat631": (21, 149), "rat630": (5, 114), "rat4679": (88, 576), "rat4678": (4, 389),
               "rat5675": (31, 518)}


def _top2(animal: str):
    """The rat's two most frequent partners in peaceful encounters, and the encounters."""
    d = rat(animal)
    ev = d["events"][d["events"]["type"] == "EC"]
    partner = ev["partner"].to_numpy()
    names, counts = np.unique(partner, return_counts=True)
    top = [str(n) for n in names[np.argsort(-counts, kind="stable")][:2]]
    return top, ev["ts_start_ephys"].to_numpy(float), partner


# --------------------------------------------------------------------------
# a  example cells
# --------------------------------------------------------------------------
def panel_a(fig, spec) -> None:
    gs = spec.subgridspec(1, len(EXAMPLES), wspace=0.22)
    fdr = refined_fdr()
    aucs = []
    for j, (animal, unit) in enumerate(EXAMPLES):
        d = rat(animal)
        _expect(f"{animal} unit {unit} has cached spikes", unit in d["spikes"], True)
        row = fdr[(fdr.animal_id == animal) & (fdr.cluster_id == unit)].iloc[0]
        _expect(f"{animal} unit {unit} FDR-significant", bool(row.significant), True)
        s = d["spikes"][unit]
        top, t, partner = _top2(animal)
        resp = v2._resp(s, t, *RESPONSE)
        a, b = resp[partner == top[0]], resp[partner == top[1]]
        auc = v2._auc(a, b)
        auc = max(auc, 1 - auc)                       # preferred partner against the other
        aucs.append(round(auc, 2))
        groups = [(f"with {_short(p)}", t[partner == p], c) for p, c in zip(top, (FIRST, SECOND))]
        v2._raster_peth(fig, gs[j], s, groups,
                        f"Rat {_short(animal)}, unit {unit}\nAUC {auc:.2f}, q = {row.q_value:.3f}",
                        show_y=(j == 0), show_x=(j == 1))
    _expect("AUC between the two partners, rate in 0-1.5 s, the three examples", aucs,
            EXAMPLE_AUC)


# --------------------------------------------------------------------------
# c  population decoding around encounter onset
# --------------------------------------------------------------------------
def _time_course(fig, spec, stem: str, family: str, suffix: str, classes, ylabel: str):
    """Five axes of observed balanced accuracy against the block-shuffle null.

    A window is marked when its max-statistic-corrected p is below .05 and the rat's
    smallest corrected p passes Benjamini-Hochberg across the declared family (q-values
    cached from the lab notebook by ``run_controls.py``). Returns the windows marked, the
    windows passing within the rat, and each rat's q.
    """
    gs = spec.subgridspec(1, len(TARGETS), wspace=0.16)
    fam = _ctrl(family)
    _expect(f"{family}: tests in the declared family", fam["n_tests_for_correction"],
            len(TARGETS))
    n_sig, n_within, q, axes = {}, {}, {}, []
    for k, (animal, session, _) in enumerate(TARGETS):
        r = _ctrl(f"{stem}_{animal}_{session}")
        test = fam["per_test"][f"{animal}|{session}|{suffix}"]
        q[animal] = round(test["q_value"], 3)
        t = np.asarray(r["t_centers"], float)
        obs, mean = np.asarray(r["observed"], float), np.asarray(r["null_mean"], float)
        lo, hi = np.asarray(r["null_ci"], float)
        within = np.asarray(r["p_max"], float) < 0.05
        n_within[animal] = int(within.sum())
        sig = within & bool(test["significant"])
        n_sig[animal] = int(sig.sum())
        ax = fig.add_subplot(gs[k], sharey=axes[0] if axes else None)
        axes.append(ax)
        _open(ax)
        ax.fill_between(t, 100 * lo, 100 * hi, color=NULL, alpha=0.45, lw=0)
        ax.plot(t, 100 * mean, color=GREY, lw=0.6)
        ax.plot(t, 100 * obs, color=BLACK, lw=0.9)
        for ti in t[sig]:
            ax.plot([ti - 0.125, ti + 0.125], [97, 97], color=SIG, lw=1.4, solid_capstyle="butt")
        ax.axvline(0, color=GREY, lw=0.5, ls=DASH)
        ax.set_xlim(-3.2, 4.2)
        ax.set_xticks([-2, 0, 2, 4])
        cc = (sorted(r["class_counts"].values(), reverse=True) if classes is None
              else [r["class_counts"][c] for c in classes])
        if classes is None:
            _title(ax, f"{_short(animal)} · {cc[0]} v {cc[1]}")
        else:                                  # narrower axes: the counts go inside
            _title(ax, _short(animal))
            ax.text(0.5, 0.02, f"{cc[0]} v {cc[1]}", transform=ax.transAxes, ha="center",
                    va="bottom", fontsize=SMALL_PT, zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
        if k:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel(ylabel)
        if k == 2:
            ax.set_xlabel("Time from encounter onset (s)")
    axes[0].set_ylim(20, 100)
    axes[0].set_yticks([25, 50, 75, 100])
    return n_sig, n_within, q


def panel_c(fig, spec) -> None:
    n_sig, n_within, q = _time_course(fig, spec, "time", "family_time", "time_resolved", None,
                                      "Decoding (% bal. acc.)")
    _expect("partner time course: windows marked", n_sig,
            {"rat631": 0, "rat630": 0, "rat4679": 6, "rat4678": 0, "rat5675": 1})
    _expect("partner time course: windows passing within the rat", n_within,
            {"rat631": 0, "rat630": 0, "rat4679": 6, "rat4678": 1, "rat5675": 1})
    _expect("partner time course: q across the five rats", q,
            {"rat631": 0.714, "rat630": 0.106, "rat4679": 0.03, "rat4678": 0.057,
             "rat5675": 0.03})
    box = spec.get_position(fig)
    h_in = fig.get_size_inches()[1]
    handles = [Line2D([], [], color=BLACK, lw=0.9, label="observed"),
               Patch(color=NULL, alpha=0.6, lw=0, label="block-shuffle null (mean, 95%)"),
               Line2D([], [], color=SIG, lw=1.4, label="corrected p < .05")]
    fig.legend(handles=handles, loc="lower left",
               bbox_to_anchor=(box.x0, box.y1 + sp.mm_to_in(3.6) / h_in), ncol=3, borderaxespad=0,
               handlelength=1.0, handleheight=0.7, handletextpad=0.4, columnspacing=1.0,
               fontsize=SMALL_PT, frameon=False)


# --------------------------------------------------------------------------
# d  spatial control (cohort 7: the only rats with tracking)
# --------------------------------------------------------------------------
def panel_d(fig, spec, open_unmatched: bool = False) -> None:
    """``open_unmatched`` (version 3): encounters outside the matched set drawn as open circles."""
    gs = spec.subgridspec(1, 2, width_ratios=[1.0, 1.75], wspace=0.06)
    maps = gs[0].subgridspec(2, 1, hspace=0.55)
    ax = fig.add_subplot(gs[1].subgridspec(1, 2, width_ratios=[0.95, 1.0], wspace=0.0)[1])
    _open(ax)
    ticks, labels, facts = [], [], {}
    for k, animal in enumerate(("rat631", "rat630")):
        lad = _ctrl(f"ladder_{animal}_20251216")
        cov, lab = lad["covariates"], np.asarray(lad["labels"])
        x, y = cov["x"].to_numpy(float), cov["y"].to_numpy(float)
        names, counts = np.unique(lab, return_counts=True)
        names = names[np.argsort(-counts, kind="stable")]
        am = fig.add_subplot(maps[k])
        matched = np.zeros(len(lab), bool)
        matched[np.asarray(lad["match"]["index"], int)] = True
        _expect(f"{animal}: matched encounters are two per pair", int(matched.sum()),
                2 * int(lad["match"]["n_pairs"]))
        for p, color in zip(names, (FIRST, SECOND)):
            sel = (lab == p) & np.isfinite(x) & np.isfinite(y)
            if open_unmatched:
                left_out = sel & ~matched
                am.scatter(x[left_out], y[left_out], s=3.2, facecolor="none", edgecolor=color,
                           lw=0.35)
                sel = sel & matched
            am.scatter(x[sel], y[sel], s=3, color=color, lw=0, alpha=0.85)
        am.set_xlim(0, APT_FRAME[0])                  # both maps on the whole video frame
        am.set_ylim(APT_FRAME[1], 0)
        am.set_aspect("equal", adjustable="box", anchor="W")
        am.set_xticks([])
        am.set_yticks([])
        for s in am.spines.values():
            s.set_color(NULL)
            s.set_linewidth(0.5)
        _title(am, f"Rat {_short(animal)}")
        for i, (p, color) in enumerate(zip(names, (FIRST, SECOND))):
            am.annotate(f"with {_short(p)}", xy=(0, 1), xycoords="axes fraction",
                        xytext=(27 + 25 * i, 3.2), textcoords="offset points", color=color,
                        fontsize=SMALL_PT, va="bottom", ha="left", fontweight="bold")
        if k == 1:
            am.set_xlabel("Position at onset\n(open: not matched)" if open_unmatched
                          else "Position at onset", labelpad=2)

        # score minus its own null mean: cells on all encounters, cells on encounters matched
        # for position and speed, and position and speed with no cells at all
        y0 = 3.75 * k
        n_pairs = int(lad["match"]["n_pairs"])
        rows = [("cells, all encounters", lad["rungs"]["time_folds"]),
                (f"cells, matched ({n_pairs} pairs)" if "matched" in lad["rungs"]
                 else f"matched: {n_pairs} pairs,\nnot tested", lad["rungs"].get("matched")),
                ("position, speed alone", lad["covariate_only"])]
        ax.text(-0.02, y0 - 0.75, f"Rat {_short(animal)}", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=TICK_PT, fontweight="bold")
        for i, (label, r) in enumerate(rows):
            ticks.append(y0 + i)
            labels.append(label)
            if r is None:
                continue
            lo, hi = 100 * (np.asarray(r["null_ci"], float) - r["null_mean"])
            ax.plot([lo, hi], [y0 + i] * 2, color=NULL, lw=2.2, solid_capstyle="butt", zorder=1)
            sig = r["p_population"] < 0.05
            ax.scatter(100 * r["effect"], y0 + i, s=9, zorder=3, lw=0.6,
                       color=BLACK if sig else "white", edgecolor=BLACK)
            if i == 2:
                ax.text(hi + 0.8, y0 + i, f"{100 * r['observed_score']:.0f}%", va="center",
                        ha="left", fontsize=SMALL_PT)
        m = lad["rungs"].get("matched")
        facts[animal] = (n_pairs, None if m is None else round(m["p_population"], 3),
                         round(lad["rungs"]["time_folds"]["p_population"], 2),
                         round(100 * lad["covariate_only"]["observed_score"]),
                         round(100 * lad["covariate_only"]["null_mean"]))
    _expect("pairs matched, p matched, p all encounters, position alone %, its null %", facts,
            {"rat631": (41, 0.003, 0.58, 33, 31), "rat630": (5, None, 0.81, 88, 89)})
    ax.axvline(0, color=BLACK, lw=0.5, ls=DASH)
    ax.set_yticks(ticks, labels, fontsize=SMALL_PT, linespacing=0.95)
    ax.set_ylim(6.3, -1.3)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-11, 16)
    ax.set_xticks([-10, 0, 10])
    ax.set_xlabel("Score − null mean (% bal. acc.)", loc="right")
    ax.text(1.0, 1.0, "filled: p < .05; bar: null 95%", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=SMALL_PT, color="#555555")


# --------------------------------------------------------------------------
# e  per-cell housing-group decoding
# --------------------------------------------------------------------------
def load_group_cells() -> dict:
    """Per-cell own-v-other-group decode and its refined FDR table, from the GUI cache.

    Written by ``plot_all_sessions_accuracy.py --labels group --n_shuffles 100 --fdr``
    (2026-12-01). The cache keys are rebuilt from that script's own parameters.
    """
    from analysis.event_decoding import plot_all_sessions_accuracy as pas
    from analysis.event_decoding import plot_decoding_accuracy_violins as violins
    cache = REPO / ".gui_cache" / "all_sessions_accuracy"
    params = {"source": "auto", "behavior_type": "EC", "max_opponents": None,
              "time_window": [-1.0, 2.0], "time_bin_size": 0.5, "cv_folds": 5,
              "min_events_per_class": 5, "use_quality_cells": True,
              "feral_min_support": "reciprocal", "labels": "group", "groups": pas.GROUPS}
    refine = {"screen_p": 0.05, "first_stage": 1000, "growth": 10, "alpha": 0.05, "seed": 0}
    out = {"_groups": pas.GROUPS}
    for animal, (rec, cfg) in GROUP_RECORDING.items():
        f = cache / violins._cache_key(animal, rec, params)
        fr = cache / "refined" / violins._cache_key(
            animal, rec, {**params, "n_shuffles": 100, "null_mode": "per_cell", "seed": 0,
                          "refine": refine})
        for path in (f, fr):
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} is missing; run analysis/event_decoding/plot_all_sessions_accuracy.py "
                    "--labels group --n_shuffles 100 --fdr first")
        res = violins._load_result_pickle(f)
        t = pd.read_pickle(fr).set_index("cluster_id")
        cells = res["cell_results"]
        out[animal] = {
            "recording": rec, "event_source": res["_group"]["event_source"],
            "cluster_ids": [int(c) for c in t.index],
            "balanced_accuracy": np.array([cells[c]["balanced_accuracy"] for c in t.index], float),
            "q_value": t["q_value"].to_numpy(float),
            "significant": t["significant"].to_numpy(bool),
            "class_counts": {str(k): int(v) for k, v in
                             res["behavioral_summary"]["class_counts"].items()}}
    return out


def group_cells() -> dict:
    return _cached("fig3v2_group_cells", load_group_cells)


def panel_e(fig, spec) -> None:
    grp = group_cells()
    gs = spec.subgridspec(1, len(TARGETS), wspace=0.5)
    bins = np.arange(0.3, 0.8001, 0.025)
    for k, (animal, _, cohort) in enumerate(TARGETS):
        g = grp[animal]
        bal, sig = g["balanced_accuracy"], g["significant"]
        _expect(f"{animal} group-significant cells / cells tested",
                (int(sig.sum()), int(sig.size)), GROUP_SIG[animal])
        _expect(f"{animal} group accuracies inside the plotted range",
                bool(bal.min() >= 0.3 and bal.max() <= 0.8), True)
        ax = fig.add_subplot(gs[k])
        _open(ax)
        n, _, _ = ax.hist([bal[sig], bal[~sig]], bins=bins, stacked=True, color=[SIG, NULL])
        ax.axvline(0.5, color=BLACK, lw=0.5, ls=DASH)
        ax.set_xlim(0.3, 0.8)
        ax.set_xticks([0.3, 0.5, 0.7])
        ax.set_ylim(0, 1.42 * float(np.max(n)))           # room for the encounter counts
        _title(ax, f"{_short(animal)} · {cohort}\n{int(sig.sum())}/{sig.size} cells")
        cc = g["class_counts"]
        ax.text(1.0, 0.99, f"own {cc['own group']}\nother {cc['other group']}",
                transform=ax.transAxes, ha="right", va="top", fontsize=SMALL_PT, linespacing=1.1)
        if k == 0:
            ax.set_ylabel("Cells")
        if k == 2:
            ax.set_xlabel("Balanced accuracy, own v other housing group")


# --------------------------------------------------------------------------
# f  population decoding of housing group around encounter onset
# --------------------------------------------------------------------------
def panel_f(fig, spec) -> None:
    n_sig, n_within, q = _time_course(fig, spec, "grouptime", "family_grouptime",
                                      "group_time_resolved", ("own group", "other group"),
                                      "Decoding (% bal. acc.)")
    _expect("group time course: windows marked", n_sig,
            {"rat631": 8, "rat630": 0, "rat4679": 13, "rat4678": 5, "rat5675": 0})
    _expect("group time course: windows passing within the rat", n_within, n_sig)
    _expect("group time course: q across the five rats", q,
            {"rat631": 0.002, "rat630": 0.092, "rat4679": 0.002, "rat4678": 0.003,
             "rat5675": 0.117})
    box = spec.get_position(fig)
    fig.text(box.x0, box.y1 + sp.mm_to_in(4.2) / fig.get_size_inches()[1],
             "encounters: own v other group", ha="left", va="bottom",
             fontsize=SMALL_PT, color="#555555")


# --------------------------------------------------------------------------
# g  partner against group decoding, cell by cell
# --------------------------------------------------------------------------
BOTH = "#000000"
RELATION = {("own", "own"): "partners: own group", ("other", "other"): "partners: other group",
            ("other", "own"): "partners: one of each"}


def panel_g(fig, spec) -> None:
    from scipy.stats import hypergeom
    grp = group_cells()
    fdr = refined_fdr()
    gs = spec.subgridspec(1, 6, wspace=0.55)
    facts, axes = {}, []
    for k, (animal, session, _) in enumerate(TARGETS):
        d = fdr[(fdr.animal_id == animal) & (fdr.session_id == session)].set_index("cluster_id")
        cells = decode_cache(animal, session)["cell_results"]
        g = grp[animal]
        gi = {c: i for i, c in enumerate(g["cluster_ids"])}
        ids = [int(c) for c in d.index if int(c) in gi]
        _expect(f"{animal}: the same cells in both decodes", len(ids), len(d))
        x = np.array([cells[c]["balanced_accuracy"] for c in ids], float)
        y = np.array([g["balanced_accuracy"][gi[c]] for c in ids], float)
        sp_ = d.loc[ids, "significant"].to_numpy(bool)
        sg = np.array([g["significant"][gi[c]] for c in ids], bool)
        both, n = int((sp_ & sg).sum()), len(ids)
        chance = sp_.sum() * sg.sum() / n
        p = float(hypergeom.sf(both - 1, n, int(sp_.sum()), int(sg.sum()))) \
            if sp_.any() and sg.any() else None
        facts[animal] = (int(sp_.sum()), int(sg.sum()), both, round(float(chance), 1),
                         None if p is None else round(p, 3))
        ax = fig.add_subplot(gs[k], sharex=axes[0] if axes else None,
                             sharey=axes[0] if axes else None)
        axes.append(ax)
        _open(ax)
        for sel, color, z in ((~sp_ & ~sg, NULL, 1), (sp_ & ~sg, SIG, 2), (~sp_ & sg, BLUE, 2),
                              (sp_ & sg, BOTH, 3)):
            ax.scatter(100 * x[sel], 100 * y[sel], s=2.2 if z == 1 else 4, color=color, lw=0,
                       zorder=z, rasterized=True)
        ax.axvline(50, color=BLACK, lw=0.4, ls=DASH)
        ax.axhline(50, color=BLACK, lw=0.4, ls=DASH)
        # do the two decoded partners share a housing group with the recorded rat?
        cohort = "cohort9" if session.startswith("2026") else "cohort7"
        groups = grp["_groups"][cohort]
        rel = tuple(sorted("own" if groups[q] == groups[animal] else "other"
                           for q in _top2(animal)[0]))
        _title(ax, f"{_short(animal)}\n ")
        ax.text(0.0, 1.035, RELATION[rel], transform=ax.transAxes, ha="left", va="bottom",
                fontsize=SMALL_PT)
        note = f"both: {both}"
        if p is not None:
            note += f"\nchance: {chance:.1f}\n" + ("p < .001" if p < 0.001
                                                    else f"p = {v2._p_text(p)}")
        ax.text(0.99, 0.03, note, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=SMALL_PT, linespacing=1.1)
        if k:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Group (% bal. acc.)")
        if k == 2:
            ax.set_xlabel("Partner decoding (% balanced accuracy)")
    axes[0].set_xlim(22, 92)
    axes[0].set_ylim(30, 80)
    axes[0].set_xticks([30, 50, 70, 90])
    axes[0].set_yticks([40, 50, 60, 70])
    _expect("cells significant for partner, for group, for both; chance; hypergeometric p", facts,
            {"rat631": (21, 23, 8, 3.2, 0.005), "rat630": (5, 0, 0, 0.0, None),
             "rat4679": (88, 17, 2, 2.6, 0.762), "rat4678": (4, 0, 0, 0.0, None),
             "rat5675": (31, 50, 11, 3.0, 0.0)})          # rat 5675: p = 4.4e-05
    ax = fig.add_subplot(gs[5])
    ax.axis("off")
    handles = [Line2D([], [], ls="", marker="o", ms=2.6, color=c, label=lab)
               for c, lab in ((SIG, "partner only"), (BLUE, "group only"), (BOTH, "both"),
                              (NULL, "neither"))]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(-0.1, 0.5), borderaxespad=0,
              handlelength=0.8, handletextpad=0.3, labelspacing=0.35, title="q < 0.05 for",
              title_fontsize=TICK_PT, alignment="left")


PANELS = {"a": panel_a, "b": lambda fig, spec: panel_partner_cells(fig, spec, PARTNER_SIG), "c": panel_c, "d": panel_d, "e": panel_e,
          "f": panel_f, "g": panel_g}


def build() -> plt.Figure:
    figsize = sp.set_nature_style(width="double", height_mm=FIG_H_MM, base_font_pt=TICK_PT)
    plt.rcParams["figure.constrained_layout.use"] = False        # manual grid, as in version 2
    fig = plt.figure(figsize=figsize, layout="none")
    # rows in millimetres: panel, spacer, panel, ...
    rows = [25.5, 15.5, 15.0, 15.0, 22.0, 11.5, 20.0, 11.5, 17.0]
    top_mm, bottom_mm = 8.0, 9.0
    assert abs(sum(rows) + top_mm + bottom_mm - FIG_H_MM) < 0.01, sum(rows) + top_mm + bottom_mm
    outer = fig.add_gridspec(len(rows), 1, height_ratios=rows, hspace=0.0, left=0.06, right=0.985,
                             top=1 - top_mm / FIG_H_MM, bottom=bottom_mm / FIG_H_MM)
    r4 = outer[4].subgridspec(1, 2, width_ratios=[1.3, 1.0], wspace=0.13)
    r6 = outer[6].subgridspec(1, 2, width_ratios=[1.3, 1.0], wspace=0.16)
    specs = {"a": outer[0], "b": outer[2], "c": r4[0], "d": r4[1], "e": r6[0], "f": r6[1],
             "g": outer[8]}
    for letter, spec in specs.items():
        _letter(fig, spec, letter, dy_mm=4.5)
        PANELS[letter](fig, spec)
    return fig


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--name", default="fig3_v2_identity_group")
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

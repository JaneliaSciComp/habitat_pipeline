#!/usr/bin/env python3
"""Fraction of FDR-significant cells vs sample size, cohorts 7 and 9, one point per animal/recording.

    python analysis/event_decoding/plot_all_sessions_sample_size.py                 # cohorts 7 + 9
    python analysis/event_decoding/plot_all_sessions_sample_size.py --cohorts cohort7

Request (Misha, 2026-12-04): draw the meet-and-greet sample-size figure
(``scripts/meet_and_greet/run_sample_size_top2.py``) for the cohort-7 sessions, then add the
cohort-9 ones. This script reads saved results only and runs no decoding itself.

Sources (each successful animal/recording becomes one point):
- **Cohort 7**: ``ec_top2_summary_shuf100_fdr.csv`` from ``plot_all_sessions_accuracy.py
  --n_shuffles 100 --fdr``.
  - Top-2 opponents, EC events only, the published per-cell LDA.
  - Staged permutation refinement, up to ~20 m shuffles, BH within each recording.
  - **That permutation test scores plain accuracy, not balanced accuracy.**
- **Cohort 9 merge day (20260929)**: ``cohort9_top2_fdr/ec_top2_summary_shuf100_fdr.csv``.
  - The same command run with ``--cohorts cohort9`` on 2026-12-04, at Misha's request.
  - It has its own folder so the cohort-7 CSV is not overwritten.
  - Without that file, the merge day falls back to ``ec_top2_summary.csv``, which has no
    q-values, and is drawn in the balanced-accuracy panel only.
- **Cohort 9 meet-and-greet (20261022, rat4679)**: its top-2 pair (rat5675 v rat5678) from
  ``results/meet_and_greet/pairwise_top5_*_summary.json``.
  - SN+EC, 20000 shuffles scoring balanced accuracy, BH across 550 cells.

The x axis is the mean events per opponent, ``n_events / 2``, the convention of the "all
events" star in the meet-and-greet figure. Each point's opponent counts are in the output
CSV. Every point has its own n_cells, so the BH denominator varies too.

Descriptive only; nothing is logged to the lab notebook.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis._paths import results_dir  # noqa: E402

OUT = results_dir("event_decoding") / "all_sessions"
SRC = OUT / "ec_top2_summary_shuf100_fdr.csv"          # cohort 7, with staged-FDR columns
SRC_NOSHUF = OUT / "ec_top2_summary.csv"               # every cohort, no permutations
SRC_C9_FDR = OUT / "cohort9_top2_fdr" / "ec_top2_summary_shuf100_fdr.csv"  # cohort 9 merge day
SRC_MEET = results_dir("meet_and_greet") / "pairwise_top5_rat4679_20261022_155923_summary.json"
ANIMAL_STYLE = {"rat615": ("skyblue", "o"), "rat630": ("lightcoral", "s"),
                "rat631": ("mediumseagreen", "D"), "rat4678": ("orchid", "^"),
                "rat4679": ("orange", "v"), "rat5675": ("gold", "P")}
COLS = ["cohort", "animal", "recording", "kind", "event_source", "opponents", "n_cells",
        "n_events", "n_min", "n_max", "events_per_opponent", "n_q_sig", "frac_q_sig",
        "mean_balanced_accuracy", "max_n_shuffles"]


def _counts(d: pd.DataFrame) -> pd.DataFrame:
    counts = d["opponents"].map(lambda s: [int(x) for x in re.findall(r" (\d+)(?: v |$)", s)])
    if (counts.map(len) != 2).any() or (counts.map(sum) != d["n_events"]).any():
        raise ValueError("could not parse opponent counts consistently with n_events")
    d["n_min"] = counts.map(min)
    d["n_max"] = counts.map(max)
    d["events_per_opponent"] = d["n_events"] / 2
    return d


def load_cohort7(path: Path = SRC) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = _counts(d[(d["cohort"] == "cohort7") & (d["status"] == "success")].copy())
    d["kind"] = np.where(d["event_source"].str.startswith("scored"), "scored", "feral")
    return d


def load_cohort9_merge_day(path: Path = SRC_C9_FDR) -> pd.DataFrame:
    """Merge day (20260929): the staged-FDR run if present, else the untested decode."""
    tested = Path(path).exists()
    d = pd.read_csv(path if tested else SRC_NOSHUF)
    d = _counts(d[(d["cohort"] == "cohort9") & (d["status"] == "success")].copy())
    d["kind"] = "scored"
    if not tested:
        for c in ("n_q_sig", "frac_q_sig", "max_n_shuffles"):
            d[c] = np.nan
    return d


def load_meet_and_greet(path: Path = SRC_MEET) -> pd.DataFrame:
    """rat4679 meet-and-greet (20261022): its top-2 pair from the pairwise run."""
    j = json.loads(Path(path).read_text())
    top2 = sorted(j["top"][:2])
    pr = next(p for p in j["pairs"] if sorted(p["pair"]) == top2)
    cc = list(pr["class_counts"].values())
    return pd.DataFrame([{
        "cohort": "cohort9", "animal": "rat4679", "recording": "20261022_155923",
        "kind": "meet", "event_source": "scored meet-and-greet (SN+EC)",
        "opponents": " v ".join(f"{k} {v}" for k, v in pr["class_counts"].items()),
        "n_cells": pr["n_cells"], "n_events": pr["n_events"], "n_min": min(cc),
        "n_max": max(cc), "events_per_opponent": pr["n_events"] / 2,
        "n_q_sig": pr["n_significant"], "frac_q_sig": pr["n_significant"] / pr["n_cells"],
        "mean_balanced_accuracy": pr["population"]["observed_mean_balanced_accuracy"],
        "max_n_shuffles": j["n_shuffles"]}])


def load(cohorts=("cohort7", "cohort9")) -> pd.DataFrame:
    parts = []
    if "cohort7" in cohorts:
        parts.append(load_cohort7())
    if "cohort9" in cohorts:
        parts += [load_cohort9_merge_day(), load_meet_and_greet()]
    d = pd.concat(parts, ignore_index=True)
    return d.sort_values(["cohort", "animal", "recording"]).reset_index(drop=True)


def plot(d: pd.DataFrame, stem: str) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 8})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.8, 2.9), gridspec_kw={"wspace": 0.4})
    for ax, key, ylab in ((a1, "frac_q_sig", "fraction of cells significant (q < .05)"),
                          (a2, "mean_balanced_accuracy", "mean per-cell balanced accuracy")):
        for (animal, kind), g in d.groupby(["animal", "kind"]):
            g = g[np.isfinite(g[key].astype(float))]
            if g.empty:
                continue
            col, mk = ANIMAL_STYLE.get(animal, ("lightgray", "o"))
            if kind == "meet":
                kw = dict(marker="*", s=110, facecolor=col, edgecolor="navy", lw=0.7, zorder=5)
            elif kind == "scored":
                kw = dict(marker=mk, s=22, facecolor=col, edgecolor="navy", lw=0.6, zorder=4)
            else:
                kw = dict(marker=mk, s=22, facecolor="white", edgecolor=col, lw=1.2, zorder=3)
            ax.scatter(g["events_per_opponent"], g[key], clip_on=False, **kw)
        ax.set_xlabel("events per opponent (mean of top-2)")
        ax.set_ylabel(ylab)
        ax.set_xlim(0, None)
        ax.grid(True, alpha=0.3)
    # Label the scored-event points; the FERAL ones are identified in the CSV.
    labelled = d[(d["kind"] != "feral") & np.isfinite(d["frac_q_sig"].astype(float))
                 & (d["n_q_sig"] > 0)]
    y_span = np.nanmax(d["frac_q_sig"].astype(float)) or 1.0

    def _crowded_from_above(r) -> bool:
        """Another labelled point sits just above this one, so its label would collide."""
        dx = (labelled["events_per_opponent"] - r["events_per_opponent"]).abs()
        dy = labelled["frac_q_sig"].astype(float) - float(r["frac_q_sig"])
        return bool(((dx < 5) & (dy > 0) & (dy < 0.05 * y_span)).any())

    for _, r in d[d["kind"] != "feral"].iterrows():
        txt = f"{r['animal'].removeprefix('rat')} {r['recording'][4:8]}"
        if np.isfinite(float(r["frac_q_sig"])) and r["n_q_sig"] > 0:
            a1.annotate(txt, (r["events_per_opponent"], r["frac_q_sig"]),
                        xytext=(5, -8) if _crowded_from_above(r) else (5, 2),
                        textcoords="offset points", fontsize=5.5, color="dimgray")
        if r["cohort"] == "cohort9":
            a2.annotate(txt, (r["events_per_opponent"], r["mean_balanced_accuracy"]),
                        xytext=(5, 2), textcoords="offset points", fontsize=5.5,
                        color="dimgray")
    a1.set_ylim(0, 1.12 * np.nanmax(d["frac_q_sig"].astype(float)))
    a2.axhline(0.5, color="red", ls="--", alpha=0.7)
    a2.set_ylim(0.45, d["mean_balanced_accuracy"].max() + 0.012)

    present = set(d["animal"])
    handles = [Line2D([], [], ls="", marker=mk, ms=5, mfc=col, mec="navy", label=a)
               for a, (col, mk) in ANIMAL_STYLE.items() if a in present]
    handles += [Line2D([], [], ls="", marker="o", ms=5, mfc="gray", mec="navy",
                       label="scored events")]
    if (d["kind"] == "feral").any():
        handles.append(Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec="gray",
                              mew=1.2, label="FERAL reciprocal"))
    if (d["kind"] == "meet").any():
        handles.append(Line2D([], [], ls="", marker="*", ms=9, mfc="orange", mec="navy",
                              label="meet-and-greet (SN+EC)"))
    handles.append(Line2D([], [], color="red", ls="--", alpha=0.7, label="chance (0.5)"))
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=6.5, frameon=False,
               bbox_to_anchor=(0.5, -0.17))
    cohorts = " + ".join(c.replace("cohort", "cohort ") for c in sorted(set(d["cohort"])))
    fig.suptitle(f"{cohorts}: per-cell top-2 opponent decode v sample size, "
                 f"{len(d)} animal-recordings (one point each)", fontsize=8.5, x=0.08,
                 ha="left")
    lines = ["Per-cell LDA on quality cells, -1..2 s, 0.5 s "
             "bins, stratified 5-fold (published scheme). Free shuffle does not control for "
             "drift."]
    c7 = d[d["cohort"] == "cohort7"]
    if len(c7):
        lines.append(f"Cohort 7: EC events; staged label permutations (100, 1000, ~20 m, up to "
                     f"{int(c7['max_n_shuffles'].max())}) scoring plain accuracy, BH across "
                     f"cells within each recording. Rat613 excluded; held-out days not shown.")
    c9 = d[(d["cohort"] == "cohort9") & (d["kind"] == "scored")]
    if len(c9) and c9["frac_q_sig"].notna().all():
        lines.append(f"Cohort 9 merge day (0929): same EC scheme and staged test (up to "
                     f"{int(c9['max_n_shuffles'].max())}). Meet-and-greet (1022, rat5675 v "
                     f"rat5678): SN+EC, 20000 shuffles scoring balanced accuracy, BH over 550.")
    elif len(c9):
        lines.append("Cohort 9 merge day (0929, EC): no permutation test was run, so it is in "
                     "the right panel only. Meet-and-greet (1022, rat5675 v rat5678):")
        lines.append("SN+EC, 20000 shuffles scoring balanced accuracy, BH across 550 cells.")
    fig.text(0.08, -0.31, "\n".join(lines), fontsize=6, color="dimgray")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / (stem + '.png')}")
    return OUT / f"{stem}.png"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohorts", nargs="+", default=["cohort7", "cohort9"])
    args = ap.parse_args(argv)
    d = load(tuple(args.cohorts))
    stem = ("cohort7_ec_top2_sample_size" if list(args.cohorts) == ["cohort7"] else
            "_".join(sorted(args.cohorts)) + "_top2_sample_size")
    d[COLS].to_csv(OUT / f"{stem}.csv", index=False)
    print(d[COLS].drop(columns=["event_source", "opponents"]).to_string(index=False))
    ok = np.isfinite(d["frac_q_sig"].astype(float))
    r = np.corrcoef(d.loc[ok, "events_per_opponent"], d.loc[ok, "frac_q_sig"])[0, 1]
    print(f"Pearson r(events per opponent, fraction significant) = {r:.2f}, n = {ok.sum()}")
    plot(d, stem)
    return 0


if __name__ == "__main__":
    sys.exit(main())

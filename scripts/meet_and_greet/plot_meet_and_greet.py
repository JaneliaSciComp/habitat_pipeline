"""Figures for the meet-and-greet identity decode (reads run_meet_and_greet.py's pkl).

    python scripts/meet_and_greet/plot_meet_and_greet.py

Writes ``results/meet_and_greet/fig_*.png`` and ``.pdf``:

  fig_timeline   the 18 schedule slots and every decoded event, coloured by opponent
  fig_rungs      population identity score of each label-permutation rung v its null
  fig_time       time-resolved population decode (rung D), max-stat significant windows
  fig_confusion  cross-visit population confusion matrix (descriptive)
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis._paths import results_dir  # noqa: E402

OUT = results_dir("meet_and_greet")
# The validated 8-slot categorical palette (dataviz reference), in fixed order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
RUNG_TITLES = {
    "A_published": "A  published scheme\nshuffled folds, free null",
    "B_cross_visit": "B  cross-visit (primary)\nvisit folds, pairing null",
    "C_cross_visit_baseline": "C  B, baseline\n(-2, -1) s subtracted",
    "A2_top2_published": "A2  top-2 opponents\npublished scheme",
}

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})


def _save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / name}.png")


def timeline(r, colors):
    sch, t, lab, visit = r["schedule"], r["event_times"], r["labels"], r["visit"]
    hi = r["gates"]["all"]["ephys_time_range"][1]
    fig, ax = plt.subplots(figsize=(7.2, 2.0))
    for row in sch.itertuples():
        c = colors.get(row.opponent, "#cfcfcf")
        ax.axvspan(row.start_s / 60, row.end_s / 60, ymin=0.05, ymax=0.25, color=c,
                   alpha=0.9 if row.opponent in colors else 0.5, lw=0)
        ax.text((row.start_s + row.end_s) / 120, 0.15, row.opponent.removeprefix("rat"),
                ha="center", va="center", fontsize=5.5, color=INK, transform=ax.get_xaxis_transform())
    for k, c in colors.items():
        m = lab == k
        ax.vlines(t[m] / 60, 0.35, 0.95, color=c, lw=0.8, transform=ax.get_xaxis_transform())
    ax.axvline(hi / 60, color=INK2, ls="--", lw=1)
    ax.text(hi / 60, 1.0, " recording ends", fontsize=6, color=INK2, va="bottom",
            transform=ax.get_xaxis_transform())
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("time in recording (min)")
    n = len(t)
    ax.set_title(f"rat4679 meet-and-greet, 20261022: {n} SN+EC events (of 270 rows) in 18 slots;"
                 f" grey = excluded", fontsize=7.5, loc="left", color=INK, pad=12)
    _save(fig, "fig_timeline")


def rungs(r):
    keys = [k for k in RUNG_TITLES if k in r["rungs"]]
    fam = (r.get("family_fdr") or {}).get("per_test", {})
    fig, axes = plt.subplots(1, len(keys), figsize=(8.0, 2.3), sharey=False,
                             gridspec_kw={"wspace": 0.35})
    for ax, k in zip(axes, keys):
        x = r["rungs"][k]
        null = np.asarray(x["null_scores"])
        n_cls = len(x["class_counts"])
        ax.hist(null, bins=30, color="#9dc8f7", edgecolor="white", lw=0.3)
        ax.axvline(x["observed_score"], color=SERIES[0], lw=2)
        ax.axvline(1 / n_cls, color=INK2, ls=":", lw=1)
        q = next((v["q_value"] for kk, v in fam.items() if kk.endswith("|" + k)), None)
        ax.set_title(RUNG_TITLES[k], fontsize=7, loc="left", color=INK)
        txt = f"obs {x['observed_score']:.3f}\nnull {x['null_mean']:.3f}\np {x['p_population']:.4f}"
        if q is not None:
            txt += f"\nq {q:.4f}"
        ax.text(0.98, 0.97, txt, transform=ax.transAxes, ha="right", va="top", fontsize=6.5,
                color=INK)
        ax.set_xlabel("population score")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes[0].text(0.0, -0.42, "score = mean over cells of balanced accuracy. Blue line = observed; "
                 "histogram = permutation null; dotted = 1/n classes",
                 transform=axes[0].transAxes, fontsize=6, color=INK2)
    _save(fig, "fig_rungs")


def time_course(r):
    d = r["rungs"]["D_time_resolved"]
    tc, obs, ci = d["t_centers"], d["observed"], d["null_ci"]
    sig = np.asarray(d["p_max"]) < 0.05
    n_cls = len(d["class_counts"])
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    ax.fill_between(tc, ci[0], ci[1], color="#cce3fd", lw=0, label="null 95% (pairing)")
    ax.plot(tc, d["null_mean"], color="#84b9f3", lw=1)
    ax.plot(tc, obs, color=SERIES[0], lw=2, label="observed")
    ax.scatter(tc[sig], obs[sig], s=14, color=SERIES[0], zorder=3, edgecolor="white", lw=0.8,
               label="max-stat p < .05")
    ax.axhline(1 / n_cls, color=INK2, ls=":", lw=1)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_xlabel("window centre re. event onset (s)")
    ax.set_ylabel("population balanced accuracy")
    ax.set_title(f"D  cross-visit population decode ({n_cls} opponents, {d['n_events']} events)",
                 fontsize=7, loc="left", color=INK)
    ax.set_ylim(0, 0.45)
    ax.legend(fontsize=6, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    _save(fig, "fig_time")


def confusion(r):
    c = r["descriptive"]["population_confusion"]
    classes, conf = c["classes"], np.asarray(c["confusion"], float)
    frac = conf / conf.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.2, 2.9))
    im = ax.imshow(frac, cmap="Blues", vmin=0, vmax=max(0.5, frac.max()))
    names = [x.removeprefix("rat") for x in classes]
    ax.set_xticks(range(len(names)), names, rotation=45, fontsize=6)
    ax.set_yticks(range(len(names)), names, fontsize=6)
    for i in range(len(names)):
        for j in range(len(names)):
            if conf[i, j]:
                ax.text(j, i, int(conf[i, j]), ha="center", va="center", fontsize=5.5,
                        color="white" if frac[i, j] > 0.35 else INK)
    ax.set_xlabel("predicted (trained on the other visit)")
    ax.set_ylabel("true opponent")
    ax.set_title(f"population cross-visit, descriptive\nbalanced acc. "
                 f"{c['balanced_accuracy']:.3f} (chance {1 / len(names):.3f})", fontsize=7,
                 loc="left", color=INK)
    fig.colorbar(im, ax=ax, fraction=0.046, label="fraction of row")
    _save(fig, "fig_confusion")


def main():
    pkls = sorted(OUT.glob("rat*_*.pkl"))
    if not pkls:
        raise SystemExit(f"no result pkl in {OUT}; run run_meet_and_greet.py first")
    with open(pkls[-1], "rb") as fh:
        r = pickle.load(fh)
    colors = {k: SERIES[i] for i, k in enumerate(sorted(r["classes"]))}
    timeline(r, colors)
    rungs(r)
    time_course(r)
    confusion(r)


if __name__ == "__main__":
    main()

"""Raw versus drift-detrended Fano factor at 0.5, 10 and 60 s, per rat and per session.

Exploratory QA plots (Misha, 2026-12-03); not part of the stability figure.

    python -m analysis.unit_stability.run_unit_stability --stage spikes                  # cohort 7
    python -m analysis.unit_stability.run_unit_stability --stage spikes --cohort cohort9
    python -m analysis.unit_stability.plot_fano_windows
    -> results/unit_stability/fano_windows/
         fano_by_rat.{png,pdf}       per-cell distributions, pooled over each rat's recordings
         fano_by_session.{png,pdf}   per-recording median and IQR, one row per rat
         fano_by_rat.csv, fano_by_session.csv

Quality cells only. "Detrended" removes each cell's own rate drift slower than
``DETREND_S`` (10 min) with a leave-one-out centred moving average, calibrated
so an inhomogeneous Poisson train gives 1 at every window
(``unit_stability.detrended_fano``). A cell recorded on several days counts
once per recording (cells are not matched across days). Descriptive only:
no test is run.
"""

from __future__ import annotations

import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
from matplotlib.patches import Patch                             # noqa: E402

from analysis._paths import REPO_ROOT, results_dir               # noqa: E402
from analysis.unit_stability import unit_stability as us         # noqa: E402
from analysis.unit_stability.plot_unit_stability import RAT_COLORS  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "scripts" / "paper"))
import style_paper as sp                                         # noqa: E402

SRC = results_dir("unit_stability")
OUT = SRC / "fano_windows"
COHORTS = ("cohort7", "cohort9")
RATS = ["rat613", "rat615", "rat630", "rat631", "rat4678", "rat4679", "rat5675"]
INK, MUTED = "#222222", "#777777"
WHISKER = (5, 95)


def load() -> pd.DataFrame:
    frames = []
    for c in COHORTS:
        f = SRC / f"stability_spikes_{c}.pkl"
        if not f.exists():
            print(f"missing {f.name}: run --stage spikes --cohort {c}", flush=True)
            continue
        with open(f, "rb") as fh:
            t = pickle.load(fh)["table"]
        if "ff_detr_60" not in t:
            raise RuntimeError(f"{f.name} predates the Fano-window columns; rerun --stage spikes --cohort {c}")
        t = t.assign(cohort=c)
        frames.append(t[t.quality])
    if not frames:
        raise FileNotFoundError("no stability_spikes_<cohort>.pkl found")
    return pd.concat(frames, ignore_index=True)


def _cols(b: float):
    return f"ff_raw_{b:g}", f"ff_detr_{b:g}"


def _q(s: pd.Series, p: float) -> float:
    s = s.dropna()
    return float(np.percentile(s, p)) if len(s) else np.nan


def summaries(q: pd.DataFrame):
    rat_rows, ses_rows = [], []
    for (cohort, animal), g in q.groupby(["cohort", "animal"]):
        row = {"cohort": cohort, "animal": animal, "recordings": g.recording.nunique(),
               "cell_recordings": len(g)}
        for b in us.FANO_WINDOWS:
            raw, det = _cols(b)
            row[f"raw_{b:g}_median"] = _q(g[raw], 50)
            row[f"detr_{b:g}_median"] = _q(g[det], 50)
            row[f"detr_over_raw_{b:g}_median"] = _q(g[det] / g[raw], 50)
        rat_rows.append(row)
    for (cohort, animal, rec), g in q.groupby(["cohort", "animal", "recording"]):
        row = {"cohort": cohort, "animal": animal, "recording": rec, "n_cells": len(g),
               "window_s": g.window_s.iloc[0],
               "held_out_day": bool(g.held_out_day.iloc[0]) if "held_out_day" in g else False}
        for b in us.FANO_WINDOWS:
            for kind, col in zip(("raw", "detr"), _cols(b)):
                row[f"{kind}_{b:g}_median"] = _q(g[col], 50)
                row[f"{kind}_{b:g}_q25"] = _q(g[col], 25)
                row[f"{kind}_{b:g}_q75"] = _q(g[col], 75)
        ses_rows.append(row)
    rat = pd.DataFrame(rat_rows)
    rat["order"] = rat.animal.map({r: i for i, r in enumerate(RATS)})
    return rat.sort_values("order").drop(columns="order"), pd.DataFrame(ses_rows)


def _box(ax, x, vals, color, filled, width=0.34):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v) & (v > 0)]
    if not len(v):
        return
    lo, q1, med, q3, hi = np.percentile(v, [WHISKER[0], 25, 50, 75, WHISKER[1]])
    ax.add_patch(plt.Rectangle((x - width / 2, q1), width, q3 - q1, facecolor=color if filled else "white",
                               edgecolor=color, linewidth=0.9, alpha=0.85 if filled else 1, zorder=2))
    ax.plot([x - width / 2, x + width / 2], [med, med], color=INK if filled else color, lw=1.2,
            solid_capstyle="butt", zorder=3)
    ax.plot([x, x], [lo, q1], color=color, lw=0.7, zorder=1)
    ax.plot([x, x], [q3, hi], color=color, lw=0.7, zorder=1)


def _log_limits(values, pct=(1, 99)) -> tuple:
    """Log-axis limits that hold the bulk of ``values`` (and the Poisson line at 1)."""
    v = np.asarray(values, float).ravel()
    v = v[np.isfinite(v) & (v > 0)]
    if not len(v):
        return 0.5, 2.0
    lo, hi = np.percentile(v, pct)
    return min(lo, 1.0) / 1.6, max(hi, 1.0) * 1.6


def _poisson_line(ax):
    ax.axhline(1.0, color=MUTED, lw=0.6, ls="--", zorder=0)


def fig_by_rat(q: pd.DataFrame, rat: pd.DataFrame):
    sp.set_nature_style(width="double", height_mm=75)
    fig, axes = plt.subplots(1, 3, figsize=sp.nature_figsize("double", 75), constrained_layout=False)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.24, top=0.86, wspace=0.28)
    present = [r for r in RATS if r in set(q.animal)]
    xs = {}
    x = 0.0
    for r in present:
        if r == "rat4678" and xs:
            x += 0.6                                                  # gap between cohorts
        xs[r] = x
        x += 1.0
    for ax, b in zip(axes, us.FANO_WINDOWS):
        raw, det = _cols(b)
        for r in present:
            g = q[q.animal == r]
            _box(ax, xs[r] - 0.19, g[raw], RAT_COLORS[r], True)
            _box(ax, xs[r] + 0.19, g[det], RAT_COLORS[r], False)
        _poisson_line(ax)
        ax.set_yscale("log")
        n_cells = q.groupby("animal").size()
        ax.set_xticks([xs[r] for r in present])
        ax.set_xticklabels([r.replace("rat", "") + f"\n{n_cells[r]:,}" for r in present], fontsize=5)
        ax.set_xlim(-0.6, x - 0.4)
        ax.set_title(f"{b:g}-s window", color=INK)
        ax.set_xlabel("Rat")
        ax.set_ylim(*_log_limits(q[[raw, det]].to_numpy()))
        for group, name in ((RATS[:4], "cohort 7"), (RATS[4:], "cohort 9")):
            at = [xs[r] for r in present if r in group]
            if at:
                ax.text(np.mean(at), 0.97, name, transform=ax.get_xaxis_transform(),
                        ha="center", va="top", color=MUTED, fontsize=5)
    axes[0].set_ylabel("Fano factor (var / mean)")
    for ax, letter in zip(axes, "abc"):
        sp.add_panel_label(ax, letter, x=-0.16, y=1.08)
    handles = [Patch(facecolor=MUTED, edgecolor=MUTED, label="raw"),
               Patch(facecolor="white", edgecolor=MUTED, label=f"detrended ({us.DETREND_S / 60:g}-min drift removed)"),
               plt.Line2D([], [], color=MUTED, ls="--", lw=0.6, label="Poisson (1)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.04))
    fig.text(0.99, 0.0, f"quality cells; box IQR, line median, whiskers {WHISKER[0]}-{WHISKER[1]} %; "
             "number under each rat = cell-recordings (pooled over recordings); "
             "recordings shorter than ~20 min have no detrended 60-s value", ha="right", va="bottom", fontsize=4.5, color=MUTED)
    return fig


def _rec_label(rec: str, held: bool) -> str:
    lab = f"{rec[4:6]}-{rec[6:8]} {rec[9:11]}:{rec[11:13]}" if len(rec) >= 13 else rec
    return lab + (" H" if held else "")


def fig_by_session(ses: pd.DataFrame):
    present = [r for r in RATS if r in set(ses.animal)]
    h_mm = 32 * len(present) + 12
    sp.set_nature_style(width="double", height_mm=min(h_mm, 170))
    fig, axes = plt.subplots(len(present), 3, figsize=(sp.mm_to_in(183), sp.mm_to_in(h_mm)),
                             sharey="col", constrained_layout=False, squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.06, top=0.96, hspace=0.95, wspace=0.18)
    col_limits = [_log_limits(ses[[f"{k}_{b:g}_{p}" for k in ("raw", "detr") for p in ("q25", "q75")]]
                              .to_numpy(), pct=(0, 100)) for b in us.FANO_WINDOWS]
    for i, r in enumerate(present):
        s = ses[ses.animal == r].sort_values("recording").reset_index(drop=True)
        x = np.arange(len(s))
        color = RAT_COLORS[r]
        for j, b in enumerate(us.FANO_WINDOWS):
            ax = axes[i, j]
            for kind, dx, filled in (("raw", -0.17, True), ("detr", 0.17, False)):
                med, lo, hi = (s[f"{kind}_{b:g}_{k}"].to_numpy() for k in ("median", "q25", "q75"))
                ax.vlines(x + dx, lo, hi, color=color, lw=0.8, zorder=1)
                ax.scatter(x + dx, med, s=10, marker="o", zorder=2, linewidths=0.8,
                           facecolor=color if filled else "white", edgecolor=color)
            _poisson_line(ax)
            ax.set_yscale("log")
            ax.set_ylim(*col_limits[j])
            ax.set_xticks(x)
            ax.set_xticklabels([_rec_label(rc, h) for rc, h in zip(s.recording, s.held_out_day)],
                               rotation=60, ha="right", fontsize=4.5)
            ax.set_xlim(-0.6, max(len(s), 2) - 0.4)
            if i == 0:
                ax.set_title(f"{b:g}-s window", color=INK)
            if j == 0:
                ax.set_ylabel(f"{r}\nFano factor")
    handles = [plt.Line2D([], [], marker="o", ls="", markerfacecolor=MUTED, markeredgecolor=MUTED, label="raw"),
               plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=MUTED,
                          label=f"detrended ({us.DETREND_S / 60:g}-min drift removed)"),
               plt.Line2D([], [], color=MUTED, ls="--", lw=0.6, label="Poisson (1)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.99, 0.0, "median and IQR over quality cells per recording (MM-DD HH:MM start); "
             "H = held-out day, QA only", ha="right", va="bottom", fontsize=4.5, color=MUTED)
    return fig


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200 if ext == "png" else sp.NATURE_IMAGE_DPI, facecolor="white")
    plt.close(fig)


def main() -> int:
    q = load()
    rat, ses = summaries(q)
    OUT.mkdir(parents=True, exist_ok=True)
    rat.to_csv(OUT / "fano_by_rat.csv", index=False)
    ses.to_csv(OUT / "fano_by_session.csv", index=False)
    _save(fig_by_rat(q, rat), "fano_by_rat")
    _save(fig_by_session(ses), "fano_by_session")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(rat.round(2).to_string(index=False))
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

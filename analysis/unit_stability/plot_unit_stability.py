"""Recording-stability figure from ``run_unit_stability`` outputs.

    python -m analysis.unit_stability.plot_unit_stability
    -> results/unit_stability/fig_stability.{png,pdf,svg} + summary_by_rat.csv

Panels (quality cells only; rat613 drawn in grey as the stationary-noise reference):
a  Fano factor against bin size, median and IQR per rat (common-clock grid).
b  Share of the 1-s count variance that is slow (between 5-min windows).
c  Per-cell rate change, second half / first half of the recording (log2).
d  Units appearing late / vanishing early, per recording.
e  Kilosort probe-motion estimate: 1-min-smoothed range per recording.
f  Merge day: amplitude change against rate change per cell (log2, halves).
g  rat631 20251216: population rate, PC1 and Kilosort drift on one time axis
   (stacked, one y-scale each), with partner-encounter ticks.
"""

from __future__ import annotations

import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402

from analysis._paths import REPO_ROOT, results_dir               # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "scripts" / "paper"))
import style_paper as sp                                         # noqa: E402

OUT = results_dir("unit_stability")
# Fixed identity colours (Okabe-Ito, the repo's paper palette). Never re-assigned by rank.
RAT_COLORS = {"rat613": "#999999", "rat615": "#E69F00", "rat630": "#56B4E9", "rat631": "#009E73",
              "rat4678": "#0072B2", "rat4679": "#D55E00", "rat5675": "#CC79A7"}
COHORT7 = ["rat613", "rat615", "rat630", "rat631"]
MERGE = ["rat631", "rat630", "rat4678", "rat4679", "rat5675"]
LATE, EARLY = 0.1, 0.9          # first spike after 10 % / last before 90 % of the window
SMOOTH_PTS = 3                  # dshift is stored every 20 s; 3 points = 1 min


def _load():
    with open(OUT / "stability_spikes_cohort7.pkl", "rb") as fh:
        spikes = pickle.load(fh)
    deep = pd.read_csv(OUT / "stability_deep_merge_day.csv")
    conf_f = OUT / "stability_confound_20251216.pkl"
    conf = pickle.load(open(conf_f, "rb")) if conf_f.exists() else None
    return spikes, deep, conf


def _smoothed_range(trace: np.ndarray) -> float:
    if trace is None or len(trace) < SMOOTH_PTS:
        return np.nan
    from scipy.ndimage import median_filter
    return float(np.ptp(median_filter(np.asarray(trace, float), SMOOTH_PTS)))


def drift_table(spikes) -> pd.DataFrame:
    rows = []
    for (animal, rec), x in spikes["recordings"].items():
        d = x["drift"]
        s = d["summary"]
        rows.append({"animal": animal, "recording": rec, "range_um": s["range_um"],
                     "p95_step_um": s["p95_step_um"], "sd_um": s["sd_um"],
                     "range_1min_um": _smoothed_range(d.get("dshift")),
                     "drift_error": d.get("error")})
    return pd.DataFrame(rows)


def summary_by_rat(t: pd.DataFrame, drift: pd.DataFrame) -> pd.DataFrame:
    q = t[t.quality]
    g = q.groupby("animal")
    per_rec = q.groupby(["animal", "recording"]).agg(
        late=("first_frac", lambda s: np.mean(s > LATE)),
        early=("last_frac", lambda s: np.mean(s < EARLY)))
    out = pd.DataFrame({
        "recordings": g.recording.nunique(), "quality_cells": g.size(),
        "fano_05_median": g.fano_global_05.median(), "fano_local_05_median": g.fano_local_05.median(),
        "fano_1_median": g.fano_global_1.median(), "fano_local_1_median": g.fano_local_1.median(),
        "fano_60s_median": g["fano_c_60"].median(),
        "slow_frac_05_median": g.slow_frac_05.median(), "slow_frac_1_median": g.slow_frac_1.median(),
        "slow_cv_median": g.slow_cv.median(),
        "abs_log2_half_median": g.log2_half.apply(lambda s: s.abs().median()),
        "frac_cells_2fold_half_change": g.log2_half.apply(lambda s: np.mean(s.abs() > 1)),
        "frac_cells_late": g.first_frac.apply(lambda s: np.mean(s > LATE)),
        "frac_cells_early": g.last_frac.apply(lambda s: np.mean(s < EARLY)),
        "dropout_frac_median": g.dropout_frac.median(),
        "max_rec_frac_late_or_early": per_rec.max(axis=1).groupby("animal").max(),
    })
    dr = drift.groupby("animal").agg(dshift_range_median_um=("range_um", "median"),
                                     dshift_range_1min_median_um=("range_1min_um", "median"),
                                     dshift_p95_step_median_um=("p95_step_um", "median"))
    return out.join(dr)


def _strip(ax, data_by_rat, rats, ylabel, ref=None, log=False):
    for k, r in enumerate(rats):
        v = np.asarray(data_by_rat.get(r, []), float)
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        jitter = (np.random.default_rng(k).random(len(v)) - 0.5) * 0.5
        ax.scatter(k + jitter, v, s=2 if len(v) > 100 else 8, color=RAT_COLORS[r], alpha=0.35 if len(v) > 100 else 0.9,
                   linewidths=0, rasterized=len(v) > 100)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([k - 0.3, k + 0.3], [med, med], color="black", lw=1)
        ax.plot([k, k], [q1, q3], color="black", lw=0.6)
    if ref is not None:
        for r_ in np.atleast_1d(ref):
            ax.axhline(r_, color="0.5", lw=0.5, ls="--", zorder=0)
    ax.set_xticks(range(len(rats)), [r.replace("rat", "") for r in rats])
    ax.set_xlabel("Rat")
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")


def make_figure(spikes, deep, conf) -> plt.Figure:
    sp.set_nature_style(width="double", height_mm=150)
    plt.rcParams["figure.constrained_layout.use"] = False
    t = spikes["table"]
    q = t[t.quality & t.animal.isin(COHORT7)]
    drift = drift_table(spikes)
    fig = plt.figure(figsize=sp.nature_figsize("double", 150))
    gs = fig.add_gridspec(3, 4, left=0.07, right=0.98, top=0.95, bottom=0.07, hspace=0.6, wspace=0.45)

    # a  Fano vs bin size
    ax = fig.add_subplot(gs[0, 0:2])
    bins = np.asarray(spikes["fano_curve_bins"], float)
    cols = [f"fano_c_{b:g}" for b in bins]
    for r in COHORT7:
        v = q[q.animal == r][cols].to_numpy(float)
        if not len(v):
            continue
        lo, med, hi = np.nanpercentile(v, [25, 50, 75], axis=0)
        ax.fill_between(bins, lo, hi, color=RAT_COLORS[r], alpha=0.2, lw=0)
        ax.plot(bins, med, color=RAT_COLORS[r], lw=1.2, ls="--" if r == "rat613" else "-",
                label=f"{r} (n = {len(v)})")
    ax.axhline(1, color="0.5", lw=0.5, ls=":")
    ax.axvline(0.5, color="0.7", lw=0.5)
    ax.text(0.5, 1.02, "0.5-s decoding bin", transform=ax.get_xaxis_transform(), ha="center", fontsize=5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(sp.quantity_label("Count bin", "s"))
    ax.set_ylabel("Fano factor")
    ax.legend(frameon=False, fontsize=5, loc="upper left")
    sp.add_panel_label(ax, "a", x=-0.08)

    # b  slow fraction
    ax = fig.add_subplot(gs[0, 2])
    _strip(ax, {r: q[q.animal == r].slow_frac_1 for r in COHORT7}, COHORT7,
           "Slow share of 1-s count variance")
    ax.set_ylim(0, 1)
    sp.add_panel_label(ax, "b", x=-0.32)

    # c  half-to-half rate change
    ax = fig.add_subplot(gs[0, 3])
    _strip(ax, {r: q[q.animal == r].log2_half for r in COHORT7}, COHORT7,
           "Rate change, 2nd / 1st half (log2)", ref=(-1, 0, 1))
    sp.add_panel_label(ax, "c", x=-0.32)

    # d  late / early units per recording
    ax = fig.add_subplot(gs[1, 0])
    per_rec = q.groupby(["animal", "recording"]).agg(
        late=("first_frac", lambda s: 100 * np.mean(s > LATE)),
        early=("last_frac", lambda s: 100 * np.mean(s < EARLY))).reset_index()
    per_rec["either"] = per_rec[["late", "early"]].max(axis=1)
    _strip(ax, {r: per_rec[per_rec.animal == r].either for r in COHORT7}, COHORT7,
           "Quality cells appearing late\nor vanishing early (% per recording)")
    ax.set_ylim(bottom=0)
    sp.add_panel_label(ax, "d", x=-0.30)

    # e  drift range
    ax = fig.add_subplot(gs[1, 1])
    _strip(ax, {r: drift[drift.animal == r].range_1min_um for r in COHORT7}, COHORT7,
           sp.quantity_label("Kilosort drift range, 1-min median", "µm"))
    ax.set_ylim(bottom=0)
    sp.add_panel_label(ax, "e", x=-0.32)

    # f  amplitude vs rate change (merge day)
    ax = fig.add_subplot(gs[1, 2:4])
    for r in MERGE:
        d = deep[deep.animal == r]
        if len(d):
            ax.scatter(d.rate_log2_half, d.amp_log2_half, s=4, color=RAT_COLORS[r], alpha=0.6,
                       linewidths=0, label=f"{r} (n = {len(d)})")
    ax.axhline(0, color="0.5", lw=0.5); ax.axvline(0, color="0.5", lw=0.5)
    ax.set_xlabel("Rate change, 2nd / 1st half (log2)")
    ax.set_ylabel("Amplitude change, 2nd / 1st half (log2)")
    ax.legend(frameon=False, fontsize=5, loc="upper left", ncol=2, markerscale=2)
    sp.add_panel_label(ax, "f", x=-0.06)

    # g  rat631 timeline: stacked axes, one y-scale each, encounter ticks in their own row
    if conf is not None and "rat631" in conf:
        c = conf["rat631"]
        sub = gs[2, :].subgridspec(4, 1, hspace=0.12, height_ratios=[1, 1, 0.45, 1])
        axes = [fig.add_subplot(sub[i]) for i in range(4)]
        t0, t1 = c["summary"]["window"]
        hrs = lambda x: (np.asarray(x, float) - t0) / 3600.0   # noqa: E731
        axes[0].plot(hrs(c["centers"]), c["pop_rate"], color="black", lw=1)
        axes[0].set_ylabel("Pop. rate\n(Hz)")
        axes[1].plot(hrs(c["centers"]), c["pc1"], color=RAT_COLORS["rat631"], lw=1)
        axes[1].axhline(0, color="0.7", lw=0.5)
        axes[1].set_ylabel("PC1\n(a.u.)")
        partners = c["summary"]["partners"]
        for k, p in enumerate(partners):
            ev = hrs(c["event_times"][c["labels"] == p])
            axes[2].plot(ev, np.full(len(ev), k), "|", color="black", ms=4, mew=0.7)
        axes[2].set_yticks(range(len(partners)), [f"with {p}" for p in partners])
        axes[2].set_ylim(-0.7, len(partners) - 0.3)
        axes[2].tick_params(axis="y", length=0)
        dr = c["drift"]
        onset = None
        if "dshift" in dr:
            from scipy.ndimage import median_filter
            tr = np.asarray(dr["dshift"], float)
            axes[3].plot(hrs(dr["t"]), median_filter(tr, SMOOTH_PTS), color="0.3", lw=0.6)
            bad = np.abs(tr) > 30
            if bad.any():
                onset = float(np.asarray(dr["t"])[np.argmax(bad)])
        axes[3].set_ylabel("KS drift\n(µm)")
        for a in axes:
            a.set_xlim(0, hrs([t1])[0])
            if onset is not None:
                a.axvline(hrs([onset])[0], color="#D55E00", lw=0.8, ls="--")
        for a in axes[:-1]:
            a.tick_params(labelbottom=False)
        if onset is not None:
            axes[0].text(hrs([onset])[0] + 0.02, 0.92, f"drift estimate unstable from {onset:.0f} s",
                         transform=axes[0].get_xaxis_transform(), fontsize=5, color="black", va="top")
        axes[-1].set_xlabel(sp.quantity_label("Time in recording, rat631 20251216", "h"))
        sp.add_panel_label(axes[0], "g", x=-0.055, y=1.25)
    return fig


def main() -> int:
    spikes, deep, conf = _load()
    drift = drift_table(spikes)
    summ = summary_by_rat(spikes["table"], drift)
    summ.round(3).to_csv(OUT / "summary_by_rat.csv")
    drift.to_csv(OUT / "drift_by_recording.csv", index=False)
    print(summ.round(2).T.to_string())
    fig = make_figure(spikes, deep, conf)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"fig_stability.{ext}", dpi=300)
    print(f"wrote {OUT / 'fig_stability.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Figures for ``results/cell_type_network/`` (reads only the stage outputs).

fig_classification   trough-to-peak per cohort with the cut, guard band and the
                     0.4 ms reference line; class waveforms; t2p vs rate.
fig_ccg_examples     strongest E and I edges: CCG, predictor and causal window.
fig_sign_lags        sign consistency per presynaptic class, and edge lags.
fig_distance         connection probability vs distance per motif, null band.
fig_distance_reciprocal  the same for reciprocally connected pairs (FS<->FS, RS<->RS, FS<->RS).
fig_enrichment       per-rat motif enrichment (log2 obs / null) with null 95 %.
fig_chronic          per-recording enrichment across days.

Colours: RS = categorical slot 1 (blue), FS = slot 2 (orange), unclassified and
null = grey; one hue per class in every figure.

    python -m analysis.cell_type_network.plot_cell_type_network
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.cell_type_network import network as nw                       # noqa: E402
from analysis.cell_type_network.run_cell_type_network import (             # noqa: E402
    CACHE, MERGE, OUT, RATS)
from analysis.cell_type_network.waveform_features import REFERENCE_CUT_MS  # noqa: E402

RS_C, FS_C, UN_C = "#257de0", "#f47230", "#a3a3a3"
INK, MUTED, NULL_C = "#191919", "#666666", "#c8c8c8"
CLASS_C = {"RS": RS_C, "FS": FS_C, "unclassified": UN_C}
RAT_LABEL = {r: r.removeprefix("rat") for r in RATS}


def _style():
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": INK, "axes.linewidth": 0.6,
                         "svg.fonttype": "none", "pdf.fonttype": 42})


def _save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200 if ext == "png" else None,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}")


# ---------------------------------------------------------------------------

def fig_classification():
    import json
    units = pd.read_csv(OUT / "units.csv")
    fits = json.load(open(OUT / "classifier.json"))
    cohorts = sorted(units.cohort.unique())
    fig, axes = plt.subplots(len(cohorts), 3, figsize=(7.2, 2.2 * len(cohorts)))
    axes = np.atleast_2d(axes)
    bins = np.arange(0.1, 1.0, 1 / 60)
    for r, cohort in enumerate(cohorts):
        u = units[units.cohort == cohort]
        f = fits[cohort]
        ax = axes[r, 0]
        data = [u.t2p_ms[u.type == t] for t in ("FS", "unclassified", "RS")]
        ax.hist(data, bins=bins, stacked=True, color=[FS_C, UN_C, RS_C], lw=0,
                label=[f"FS (n={len(data[0])})", f"unclassified ({len(data[1])})",
                       f"RS ({len(data[2])})"])
        ax.axvspan(f["fs_max"], f["rs_min"], color=NULL_C, alpha=0.35, lw=0)
        ax.axvline(f["cut"], color=INK, lw=0.8)
        ax.axvline(REFERENCE_CUT_MS, color=INK, lw=0.8, ls=":")
        ax.text(f["cut"], ax.get_ylim()[1] * 0.97, f" cut {f['cut']:.2f}", fontsize=6,
                va="top", color=INK)
        ax.text(REFERENCE_CUT_MS, ax.get_ylim()[1] * 0.85, " 0.4 ms", fontsize=6, va="top",
                color=MUTED)
        n_rec = u.groupby(["rat", "recording"]).ngroups
        ax.set_title(f"{cohort}: {len(u)} units, {n_rec} rat-recordings", loc="left")
        ax.text(0.98, 0.62, f"GMM K = {f['k']} (BIC)", transform=ax.transAxes, ha="right",
                fontsize=6, color=MUTED)
        ax.set_xlabel("Trough to peak (ms)")
        ax.set_ylabel("Units")
        ax.set_xlim(0.05, 1.35)
        ax.legend(frameon=False, loc="upper right", fontsize=6, handlelength=1)
        # mean waveforms
        ax = axes[r, 1]
        for t in ("RS", "FS"):
            sel = u[u.type == t]
            W = _waves(sel)
            if W is None:
                continue
            W = W / np.abs(W.min(1, keepdims=True))
            x = (np.arange(W.shape[1]) - np.argmin(np.median(W, 0))) / 30.0
            med = np.median(W, 0)
            lo, hi = np.percentile(W, [25, 75], axis=0)
            ax.fill_between(x, lo, hi, color=CLASS_C[t], alpha=0.25, lw=0)
            ax.plot(x, med, color=CLASS_C[t], lw=1.5, label=t)
        ax.set_xlabel("Time from trough (ms)")
        ax.set_ylabel("Normalised template")
        ax.set_title("Median template (IQR)", loc="left")
        ax.legend(frameon=False)
        # t2p vs rate
        ax = axes[r, 2]
        for t in ("RS", "unclassified", "FS"):
            sel = u[u.type == t]
            ax.scatter(sel.t2p_ms, sel.rate_hz, s=4, color=CLASS_C[t], lw=0, alpha=0.6, label=t)
        ax.set_yscale("log")
        ax.set_xlabel("Trough to peak (ms)")
        ax.set_ylabel("Rate in window (Hz)")
        ax.set_title("Width vs firing rate", loc="left")
    fig.tight_layout()
    _save(fig, "fig_classification")


_WAVE_CACHE: dict = {}


def _waves(sel: pd.DataFrame, max_units: int = 3000):
    rows = []
    for (rat, rec), g in sel.groupby(["rat", "recording"]):
        key = (rat, rec)
        if key not in _WAVE_CACHE:
            p = CACHE / f"extract_{rat}_{rec}.pkl"
            _WAVE_CACHE[key] = pickle.load(open(p, "rb"))["waveforms"] if p.exists() else {}
        wv = _WAVE_CACHE[key]
        rows += [wv[c] for c in g.cluster_id if c in wv]
    if not rows:
        return None
    n = min(len(r) for r in rows)
    return np.array([r[:n] for r in rows[:max_units]], float)


# ---------------------------------------------------------------------------

def fig_ccg_examples(n_each: int = 4):
    from analysis.cell_type_network import ccg_core as cc
    units = pd.read_csv(OUT / "units.csv")
    picks = []
    for rat in RATS:
        p = CACHE / f"extract_{rat}_{MERGE[rat]}.pkl"
        if not p.exists():
            continue
        d = pickle.load(open(p, "rb"))
        u = units[(units.rat == rat) & (units.recording == MERGE[rat])].set_index("unit")
        op = d["pairs"]
        for sign in ("exc", "inh"):
            e = op[op.conn == sign].copy()
            e["pre_type"] = u.type.reindex(e.pre).to_numpy()
            e["post_type"] = u.type.reindex(e.post).to_numpy()
            want = ("RS", "FS") if sign == "exc" else ("FS", "RS")
            e = e[(e.pre_type == want[0]) & (e.post_type == want[1])]
            # the typical edge (median |z|), not the strongest: the top of the z
            # ranking is dominated by sharp single-bin peaks (split units)
            e = e.iloc[(e.z.abs() - e.z.abs().median()).abs().argsort()[:1]]
            for r in e.itertuples():
                picks.append((rat, sign, r, d))
    picks = sorted(picks, key=lambda x: x[1])
    if not picks:
        return
    params = picks[0][3]["params"]
    lags = params.lags * 1e3
    fig, axes = plt.subplots(2, max(1, int(np.ceil(len(picks) / 2))), figsize=(7.2, 3.8),
                             squeeze=False)
    for ax, (rat, sign, r, d) in zip(axes.ravel(), picks):
        k = np.searchsorted(d["ccg_pairs"], r.pair)
        C, P = d["ccg"][k].astype(float), d["pred"][k].astype(float)
        if r.reversed:
            C, P = C[::-1], P[::-1]
        m = np.abs(lags) <= 20
        ax.bar(lags[m], C[m], width=params.bin_s * 1e3, color=NULL_C, lw=0)
        ax.plot(lags[m], P[m], color=INK, lw=1)
        ax.axvspan(params.win[0] * 1e3, params.win[1] * 1e3, color=FS_C if sign == "inh" else RS_C,
                   alpha=0.15, lw=0)
        ax.set_title(f"{RAT_LABEL[rat]} {'RS->FS, E' if sign == 'exc' else 'FS->RS, I'}\n"
                     f"z={r.z:.1f}, {r.dist_um:.0f} um", loc="left", fontsize=6.5)
        ax.set_xlabel("Lag, post after pre (ms)")
    for ax in axes.ravel()[len(picks):]:
        ax.axis("off")
    axes[0, 0].set_ylabel("Spike pairs per 0.5 ms")
    axes[1, 0].set_ylabel("Spike pairs per 0.5 ms")
    fig.tight_layout()
    _save(fig, "fig_ccg_examples")


# ---------------------------------------------------------------------------

def fig_sign_lags():
    sc = pd.read_csv(OUT / "sign_consistency.csv")
    sc = sc[sc.variant == "main"]
    edges = pd.read_csv(OUT / "edges.csv")
    edges = edges[edges.variant == "main"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    ax = axes[0]
    statuses = ("confirmed", "mixed", "violating", "too_few")
    x = np.arange(len(RATS))
    w = 0.38
    for j, t in enumerate(("RS", "FS")):
        bottom = np.zeros(len(RATS))
        for s, alpha in zip(statuses, (1.0, 0.55, 0.3, 0.12)):
            v = np.array([((sc.rat == r) & (sc.type == t) & (sc.status == s)).sum() /
                          max(1, ((sc.rat == r) & (sc.type == t)).sum()) for r in RATS])
            ax.bar(x + (j - 0.5) * w, v, w * 0.92, bottom=bottom, color=CLASS_C[t], alpha=alpha,
                   lw=0, label=f"{t} {s}" if True else None)
            bottom += v
    ax.set_xticks(x, [RAT_LABEL[r] for r in RATS])
    ax.set_ylabel("Share of units")
    ax.set_title("Output-sign status (left RS, right FS)", loc="left")
    ax.legend(frameon=False, ncol=2, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    for ax, sign, title in ((axes[1], "exc", "E edges"), (axes[2], "inh", "I edges")):
        b = np.arange(1.0, 4.01, 0.5)
        for t in ("RS", "FS"):
            v = edges[(edges.sign == sign) & (edges.pre_type == t)].lag_ms
            if len(v):
                ax.hist(v, bins=b, histtype="step", color=CLASS_C[t], lw=1.5, density=True,
                        label=f"pre {t} (n={len(v)})")
        ax.set_xlabel("Lag of extremum (ms)")
        ax.set_title(title + ", all recordings", loc="left")
        ax.legend(frameon=False)
    axes[1].set_ylabel("Density")
    fig.tight_layout()
    _save(fig, "fig_sign_lags")


# ---------------------------------------------------------------------------

def fig_distance(tier: str = "waveform"):
    dp = pd.read_csv(OUT / "distance_profiles.csv")
    dp = dp[(dp.variant == "main") & (dp.null_mode == "main") & (dp.tier == tier)]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.0), sharey=False)
    for ax, m in zip(axes, nw.DIRECTED):
        s = dp[(dp.motif == m) & (dp.rat == "all")].sort_values("bin_lo_um")
        s = s[s.n_testable > 0]
        x = (s.bin_lo_um + s.bin_hi_um) / 2
        ax.fill_between(x, s.null_lo / s.n_testable, s.null_hi / s.n_testable, color=NULL_C,
                        lw=0, label="null 95%")
        col = CLASS_C[m.split("->")[0]]
        ax.plot(x, s.obs / s.n_testable, color=col, lw=1.5, marker="o", ms=3, label="observed")
        for rat in RATS:
            r = dp[(dp.motif == m) & (dp.rat == rat)].sort_values("bin_lo_um")
            r = r[r.n_testable > 20]
            ax.plot((r.bin_lo_um + r.bin_hi_um) / 2, r.obs / r.n_testable, color=col, lw=0.5,
                    alpha=0.35)
        ax.set_xscale("log")
        ax.set_title(m, loc="left")
        ax.set_xlabel("Peak-site distance (µm)")
    axes[0].set_ylabel("P(edge | testable pair)")
    axes[0].legend(frameon=False)
    fig.suptitle(f"Connection probability vs distance, {tier} tier (thin: single rats)",
                 x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout()
    _save(fig, f"fig_distance_{tier}")


RECIP_C = {"FS<->FS": FS_C, "RS<->RS": RS_C, "FS<->RS": INK}


def fig_distance_reciprocal(variant: str = "main"):
    """Reciprocally connected pairs per testable unordered pair vs distance, both tiers.

    Filled markers: observed outside the pooled null's 2.5-97.5 % envelope (pointwise,
    uncorrected). The null is the main (not rate-matched) chain.
    """
    p = OUT / "distance_profiles_reciprocal.csv"
    if not p.exists():
        print("  skip fig_distance_reciprocal: no distance_profiles_reciprocal.csv")
        return
    dp = pd.read_csv(p)
    dp = dp[dp.variant == variant]
    if dp.empty:
        return
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.9), sharex=True)
    for row, tier in enumerate(("waveform", "confirmed")):
        for ax, m in zip(axes[row], nw.RECIPROCAL):
            s = dp[(dp.motif == m) & (dp.rat == "all") & (dp.tier == tier)].sort_values("bin_lo_um")
            s = s[s.n_testable > 0]
            x = np.sqrt(s.bin_lo_um * s.bin_hi_um)
            col = RECIP_C[m]
            ax.fill_between(x, s.null_lo / s.n_testable, s.null_hi / s.n_testable, color=NULL_C,
                            lw=0, label="null 95%")
            ax.plot(x, s.null_mean / s.n_testable, color=MUTED, lw=0.6, ls="--", label="null mean")
            out = (s.obs < s.null_lo) | (s.obs > s.null_hi)
            ax.plot(x, s.obs / s.n_testable, color=col, lw=1.5, zorder=3, label="observed")
            ax.plot(x[out], (s.obs / s.n_testable)[out], "o", ms=3.5, color=col, zorder=4)
            ax.plot(x[~out], (s.obs / s.n_testable)[~out], "o", ms=3.5, mfc="white", mec=col,
                    mew=0.8, zorder=4)
            for rat in RATS:
                r = dp[(dp.motif == m) & (dp.rat == rat) & (dp.tier == tier)].sort_values("bin_lo_um")
                r = r[r.n_testable > 20]
                ax.plot(np.sqrt(r.bin_lo_um * r.bin_hi_um), r.obs / r.n_testable, color=col,
                        lw=0.5, alpha=0.35)
            ax.set_xscale("log")
            n_obs = int(s.obs.sum())
            ax.set_title(f"{m}, {tier}  (n = {n_obs:,} pairs)", loc="left")
            if row == 1:
                ax.set_xlabel("Peak-site distance (µm)")
        axes[row, 0].set_ylabel("P(reciprocal | testable pair)")
    axes[0, 0].legend(frameon=False, loc="upper right")
    vlabel = "" if variant == "main" else f", {variant} edges"
    fig.suptitle(f"Reciprocal connection probability vs distance{vlabel} (thin: single rats; "
                 "filled: outside null 95%)", x=0.01, ha="left", fontsize=7.5)
    fig.tight_layout()
    _save(fig, "fig_distance_reciprocal" + ("" if variant == "main" else f"_{variant}"))


# ---------------------------------------------------------------------------

def fig_enrichment(variant: str = "main"):
    # strict is not in family 22: no q_family, so fill on the uncorrected p
    er = pd.read_csv(OUT / "enrichment_by_rat.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.6), sharey=True)
    for ax, tier in zip(axes, ("waveform", "confirmed")):
        s = er[(er.variant == variant) & (er.null_mode == "main") & (er.tier == tier) &
               (er.subset == "all_recordings")]
        ylabels = []
        y = 0
        for m in nw.MOTIFS:
            for rat in RATS + ("all",):
                r = s[(s.motif == m) & (s.rat == rat)]
                if r.empty:
                    y += 1
                    ylabels.append(f"{m} {RAT_LABEL.get(rat, 'pooled')}")
                    continue
                r = r.iloc[0]
                half = 1.96 * r.log2_ratio_null_sd
                ax.plot([-half, half], [y, y], color=NULL_C, lw=3, solid_capstyle="round")
                sig = (r.q_family < 0.05) if variant == "main" else (r.p_two_sided < 0.05)
                col = INK if rat == "all" else (FS_C if m.startswith("FS") else RS_C)
                ax.plot(r.log2_ratio, y, "o", ms=4 if rat == "all" else 3,
                        mfc=col if sig or rat == "all" else "white", mec=col, mew=0.8)
                ylabels.append(f"{m}  {RAT_LABEL.get(rat, 'pooled')}")
                ax.text(1.01, y, f"{int(r.obs)}", transform=ax.get_yaxis_transform(),
                        fontsize=4.5, va="center", color=MUTED)
                y += 1
            y += 0.6
            ylabels.append("")
        ax.axvline(0, color=MUTED, lw=0.6)
        ax.set_title(f"{tier} tier{' (strict edges)' if variant == 'strict' else ''}: "
                     "log2(obs / null mean)", loc="left")
        ax.set_xlabel("log2 enrichment  (filled: "
                      + ("q_family" if variant == "main" else "uncorrected p") + " < .05)")
        ax.text(1.01, -1.2, "obs", transform=ax.get_yaxis_transform(), fontsize=4.5,
                va="center", color=MUTED)
    ticks = []
    y = 0
    for m in nw.MOTIFS:
        for rat in RATS + ("all",):
            ticks.append(y)
            y += 1
        y += 0.6
    axes[0].set_yticks(ticks, [l for l in ylabels if l != ""][:len(ticks)], fontsize=5)
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=2.5)
    _save(fig, "fig_enrichment" + ("" if variant == "main" else f"_{variant}"))


def fig_chronic(tier: str = "waveform"):
    rec = pd.read_csv(OUT / "enrichment_by_recording.csv")
    rec = rec[(rec.variant == "main") & (rec.null_mode == "main") & (rec.tier == tier)]
    motifs = ("FS->RS", "RS->FS", "FS->FS", "RS->RS", "FS<->RS")
    fig, axes = plt.subplots(len(motifs), 1, figsize=(7.2, 1.25 * len(motifs)), sharex=False)
    for ax, m in zip(axes, motifs):
        s = rec[rec.motif == m]
        x0 = 0
        ticks, labels = [], []
        for rat in RATS:
            r = s[s.rat == rat].sort_values("recording")
            x = x0 + np.arange(len(r))
            half = 1.96 * r.log2_ratio_null_sd.to_numpy()
            ax.vlines(x, -half, half, color=NULL_C, lw=3)
            col = FS_C if m.startswith("FS") else RS_C
            filled = r.p_two_sided.to_numpy() < 0.05
            ax.scatter(x[filled], r.log2_ratio.to_numpy()[filled], s=10, color=col, zorder=3)
            ax.scatter(x[~filled], r.log2_ratio.to_numpy()[~filled], s=10, facecolor="white",
                       edgecolor=col, lw=0.8, zorder=3)
            drift = r.drift_flag.to_numpy().astype(bool)
            ax.scatter(x[drift], np.full(drift.sum(), ax.get_ylim()[0]), marker="^", s=8,
                       color=MUTED, zorder=3)
            ticks += list(x)
            labels += [f"{c[4:8]}{'*' if t else ''}" for c, t in zip(r.recording, r.truncated)] \
                if "truncated" in r else [c[4:8] for c in r.recording]
            if len(r):
                ax.text(x0, 1.02, RAT_LABEL[rat], transform=ax.get_xaxis_transform(), fontsize=6.5)
            x0 += len(r) + 1.5
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_ylabel(f"{m}\nlog2 enr.")
        ax.set_xticks(ticks, labels, rotation=90, fontsize=5)
    axes[-1].set_xlabel("Recording (MMDD; filled: p < .05 two-sided per recording; "
                        "grey bar: null 95%; triangle: drift-flagged)")
    fig.tight_layout()
    _save(fig, f"fig_chronic_{tier}")


def main() -> int:
    _style()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_classification()
    fig_ccg_examples()
    fig_sign_lags()
    for tier in ("waveform", "confirmed"):
        fig_distance(tier)
        fig_chronic(tier)
    for variant in ("main", "nosplit"):
        fig_distance_reciprocal(variant)
    fig_enrichment()
    fig_enrichment("strict")
    return 0


if __name__ == "__main__":
    sys.exit(main())

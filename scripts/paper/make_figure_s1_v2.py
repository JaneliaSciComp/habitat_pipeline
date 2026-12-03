"""Supplementary Figure S1, version 2: unit quality, with isolation (L-ratio),
spike-amplitude and refractory-violation sections (Misha, 2026-12-02).
Version 1 (``make_figure_s1.py`` -> ``figS1_unit_quality.*``) is kept.

Rows (every sorted cluster of the 45 cohort-7 animal-recordings, rat613 left
out as in version 1; all clusters light grey, quality cells blue):

a-d  Isolation and firing: L-ratio (Schmitzer-Torbert et al. 2005, as in Chen
     et al. 2014 eq. 9; PCs 1-3 on the 4 nearest channels, df = 12, 5 % of
     spikes), Fano factor (0.5-s bins), CV ISI, presence ratio. Dashed limits
     as in version 1; L-ratio has no limit (the measure has no global scale).
e-h  Spike amplitude: median spike amplitude (µV) per cluster, with the three
     example units marked; amplitude against time for the quality cells with
     the lowest, median and highest amplitude cutoff (best / ok / worst
     accepted), each with its amplitude histogram on the right.
i-l  Refractory violations: Hill et al. (2011) contamination f_p per cluster
     (tau_R = 2 ms, tau_C = 0.25 ms; separate "0" and "undefined" bins), with
     the examples marked; ISI histograms of the quality cells with the lowest,
     median and highest f_p.
m-p  Amplitude stability: range of the 5-min median spike amplitude (windows
     with >= 100 spikes) as % of the unit's median; amplitude against time for
     the quality cells with the lowest, median and highest drift, window
     medians in black.

Applied when quality cells were chosen: CV ISI, presence ratio and rate only.
L-ratio, amplitude cutoff and f_p are descriptive; the legend has to say so.

    python scripts/paper/quality_metrics.py      # once (version 1's table)
    python scripts/paper/sorting_metrics.py      # once, reads the share (~30 min)
    python scripts/paper/make_figure_s1_v2.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import make_figure_v2 as v2  # noqa: E402
from make_figure_v2 import (APPLIED, BLACK, BLUE, DASH, FANO_COL, LIGHT, OUT, REPO,  # noqa: E402
                            SMALL_PT, TICK_PT, VERMILLION, _expect, _open, _pkl, plt, sp)

FIG_W = "double"
FIG_H_MM = 170.0
SORTING = REPO / "results" / "paper" / "data" / "sorting_metrics_cohort7.pkl"
RANKS = ("best", "ok", "worst")
RANK_LABEL = {"best": "best", "ok": "median", "worst": "worst accepted"}
TAU_R_MS, TAU_C_MS = 2.0, 0.25
MAX_POINTS = 40000                      # amplitude-time scatter, thinned evenly for file size
FIT_MEDIANS = False                     # version 3: the y axis also holds every window median


def _fmt_k(ax) -> None:
    ax.yaxis.set_major_locator(plt.MaxNLocator(3, integer=True))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(
        lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))


def _hist(ax, t, q, col, bins, logx=True):
    def clipped(d):
        v = d[col].to_numpy(float)
        v = v[np.isfinite(v)]
        return np.clip(v, bins[0], bins[-1])
    ax.hist(clipped(t), bins=bins, color=LIGHT, label="all sorted clusters")
    ax.hist(clipped(q), bins=bins, color=BLUE, label="quality cells")
    if logx:
        ax.set_xscale("log")
    _fmt_k(ax)


def _section(fig, spec, text):
    box = spec.get_position(fig)
    fig.text(0.008, box.y1 + 4.2 / FIG_H_MM, text, fontsize=TICK_PT, fontweight="bold",
             ha="left", va="bottom")


def _letter(fig, ax, letter, dx_mm=-7.0, dy_mm=1.2):
    v2._letter(fig, ax.get_subplotspec(), letter, dx_mm=dx_mm, dy_mm=dy_mm)


def _mark(ax, x, label, y_frac=0.86):
    """Example marker: a small down-triangle with its panel letter above."""
    ax.plot([x], [y_frac], marker="v", ms=3.2, color=BLACK, transform=ax.get_xaxis_transform(),
            clip_on=False, lw=0)
    ax.text(x, y_frac + 0.04, label, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=SMALL_PT, fontweight="bold")


def _short_id(e) -> str:
    rec = e["recording"]
    return f"{e['animal']} {rec[4:6]}-{rec[6:8]} unit {e['cluster_id']}"


# --------------------------------------------------------------------------
# row 1: isolation and firing
# --------------------------------------------------------------------------
def count_line(t, q) -> str:
    """The summary above row 1 (version 2: animal-recordings, rats, days)."""
    n_rec = t.groupby(["animal", "recording"]).ngroups
    return (f"{len(t):,} clusters, {len(q):,} quality cells; {n_rec} animal-recordings, "
            f"{t.animal.nunique()} rats, {t.date.nunique()} days")


def row_isolation(fig, spec, t, q, settings, counts=count_line) -> None:
    gs = spec.subgridspec(1, 4, wspace=0.42)
    specs = [
        ("l_ratio", f"L-ratio (df = {settings['l_ratio_df']})", np.logspace(-4, 1, 41), None, None),
        (FANO_COL, "Fano factor (0.5-s bins)", np.logspace(np.log10(0.5), 2.5, 41), v2.REFERENCE[FANO_COL], "below"),
        ("cv_isi", "CV of inter-spike interval", np.logspace(np.log10(0.5), 2.5, 41), APPLIED["cv_isi"], "below"),
        ("presence_ratio", "Presence ratio (1-min bins)", np.linspace(0, 1, 41), APPLIED["presence_ratio"], "above"),
    ]
    for k, (col, xlabel, bins, thr, side) in enumerate(specs):
        ax = fig.add_subplot(gs[k])
        _open(ax)
        _hist(ax, t, q, col, bins, logx=col != "presence_ratio")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
        if thr is not None:
            ax.axvline(thr, color=BLACK, lw=0.8, ls=DASH)
            frac = (t[col] <= thr).mean() if side == "below" else (t[col] >= thr).mean()
            ax.text(0.99 if side == "below" else 0.02, 0.99,
                    f"{'≤' if side == 'below' else '≥'} {thr:g}\n{100 * frac:.0f}% of clusters",
                    transform=ax.transAxes, ha="right" if side == "below" else "left", va="top",
                    fontsize=SMALL_PT, linespacing=1.1)
        else:
            med_q, med_t = q[col].median(), t[col].median()
            ax.text(0.99, 0.99, f"median {med_q:.2g} (quality)\n{med_t:.2g} (all)",
                    transform=ax.transAxes, ha="right", va="top", fontsize=SMALL_PT, linespacing=1.1)
            ax.set_xticks([1e-4, 1e-2, 1, 10], ["≤$10^{-4}$", "0.01", "1", "≥10"])
        ax.set_xlabel(xlabel, fontsize=TICK_PT)
        if col in (FANO_COL, "cv_isi"):
            ax.set_xticks([1, 10, 100], ["1", "10", "100"])
        if k == 0:
            ax.set_ylabel("Clusters")
            ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, borderaxespad=0,
                      handlelength=0.9, handleheight=0.7, columnspacing=1.2, handletextpad=0.4)
        _letter(fig, ax, "abcd"[k])
    box = spec.get_position(fig)
    fig.text(box.x1, box.y1 + 6.0 / FIG_H_MM, counts(t, q),
             ha="right", va="bottom", fontsize=TICK_PT)


# --------------------------------------------------------------------------
# row 2: spike amplitude
# --------------------------------------------------------------------------
def row_amplitude(fig, spec, t, q, examples) -> None:
    gs = spec.subgridspec(1, 4, wspace=0.42, width_ratios=[1.15, 1, 1, 1])
    ax = fig.add_subplot(gs[0])
    _open(ax)
    _hist(ax, t, q, "amp_median_uv", np.logspace(1, np.log10(3000), 41))
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    ax.set_xlabel(sp.quantity_label("Median spike amplitude", "µV"), fontsize=TICK_PT)
    ax.set_ylabel("Clusters")
    for rank, letter in zip(RANKS, "fgh"):
        _mark(ax, examples[rank]["metrics"]["amp_median_uv"], letter)
    _letter(fig, ax, "e")
    for k, (rank, letter) in enumerate(zip(RANKS, "fgh")):
        e = examples[rank]
        m = e["metrics"]
        _amp_time(fig, gs[k + 1], e, letter, k == 0,
                  f"{RANK_LABEL[rank]}: {_short_id(e)}\ncutoff {100 * m['amp_cutoff']:.1f}%, "
                  f"{len(e['t']):,} spikes")


def _amp_time(fig, cell, e, letter, ylabel, title, medians=False) -> None:
    """Amplitude against time (rasterized, thinned), amplitude histogram on the right.

    ``medians`` overlays the 5-min window medians that the drift metric uses.
    """
    sub = cell.subgridspec(1, 2, width_ratios=[4, 1], wspace=0.05)
    a1, a2 = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    _open(a1)
    _open(a2)
    tt = (e["t"] - e["t"][0]) / 3600.0
    amp = e["amp_uv"]
    step = max(1, len(tt) // MAX_POINTS)
    a1.scatter(tt[::step], amp[::step], s=0.15, color=BLUE, alpha=0.25, lw=0, rasterized=True)
    if medians:
        from analysis.unit_stability.unit_stability import amplitude_drift
        d = amplitude_drift(e["t"], amp)
        a1.plot((d["centers"] - e["t"][0]) / 3600.0, d["medians"], color=BLACK, lw=0.8)
    top = float(np.percentile(amp, 99.5)) * 1.15
    if medians and FIT_MEDIANS:
        top = max(top, float(np.nanmax(d["medians"])) * 1.08)
    a1.set_ylim(0, top)
    a1.set_xlim(0, tt[-1])
    a1.set_xlabel(sp.quantity_label("Time", "h"), fontsize=TICK_PT)
    if ylabel:
        a1.set_ylabel(sp.quantity_label("Amplitude", "µV"))
    a2.hist(amp, bins=np.linspace(0, top, 60), orientation="horizontal", color=BLUE)
    a2.set_ylim(0, top)
    a2.set_yticks([])
    a2.set_xticks([])
    a2.spines["bottom"].set_visible(False)
    a1.set_title(title, loc="left", fontsize=SMALL_PT, pad=2, linespacing=1.1)
    _letter(fig, a1, letter, dx_mm=-6.0)


# --------------------------------------------------------------------------
# row 4: amplitude stability (drift)
# --------------------------------------------------------------------------
def row_drift(fig, spec, t, q, examples, settings) -> None:
    gs = spec.subgridspec(1, 4, wspace=0.42, width_ratios=[1.15, 1, 1, 1])
    ax = fig.add_subplot(gs[0])
    _open(ax)
    _hist(ax, t, q, "amp_drift_pct", np.logspace(0, np.log10(300), 41))
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    ax.set_xticks([1, 10, 100], ["≤1", "10", "100"])
    ax.set_xlabel("Amplitude drift (% of median)", fontsize=TICK_PT)
    ax.set_ylabel("Clusters")
    ax.text(0.99, 0.99, f"median {q.amp_drift_pct.median():.0f}% (quality)\n"
            f"{t.amp_drift_pct.median():.0f}% (all)\n"
            f"{settings['n_quality_drift_excluded']:,} quality cells < 1 h left out",
            transform=ax.transAxes, ha="right", va="top", fontsize=SMALL_PT, linespacing=1.1)
    for rank, letter in zip(RANKS, "nop"):
        _mark(ax, examples[rank]["metrics"]["amp_drift_pct"], letter, y_frac=0.62)
    _letter(fig, ax, "m")
    for k, (rank, letter) in enumerate(zip(RANKS, "nop")):
        e = examples[rank]
        m = e["metrics"]
        _amp_time(fig, gs[k + 1], e, letter, k == 0,
                  f"{RANK_LABEL[rank]}: {_short_id(e)}\ndrift {m['amp_drift_pct']:.0f}%, "
                  f"{len(e['t']):,} spikes", medians=True)


# --------------------------------------------------------------------------
# row 3: refractory violations
# --------------------------------------------------------------------------
FP_LO, FP_HI = 1e-4, 0.5
X_ZERO, X_UNDEF = 10 ** -4.7, 10 ** 0.25          # where the "0" and "undefined" bars go


def _fp_positions(d):
    fp = d.hill_fp.to_numpy(float)
    undef = d.hill_undefined.fillna(False).to_numpy(bool)
    x = np.where(fp == 0, X_ZERO, np.clip(fp, FP_LO, FP_HI))
    x = np.where(undef, X_UNDEF, x)
    return x[np.isfinite(x)]


def row_refractory(fig, spec, t, q, examples, settings) -> None:
    gs = spec.subgridspec(1, 4, wspace=0.42, width_ratios=[1.15, 1, 1, 1])
    ax = fig.add_subplot(gs[0])
    _open(ax)
    edges = np.logspace(np.log10(FP_LO), np.log10(FP_HI), 33)
    w0 = 10 ** -4.85, 10 ** -4.55
    wu = 10 ** 0.1, 10 ** 0.4
    bins = np.concatenate([[w0[0], w0[1]], edges, [wu[0], wu[1]]])
    for d, color in ((t, LIGHT), (q, BLUE)):
        h, _ = np.histogram(_fp_positions(d), bins=bins)
        keep = np.ones(len(h), bool)
        keep[[1, len(h) - 2]] = False                  # the two gap bins stay empty
        ax.bar(bins[:-1][keep], h[keep], width=np.diff(bins)[keep], align="edge", color=color, lw=0)
    ax.set_xscale("log")
    ax.set_xlim(w0[0] * 0.9, wu[1] * 1.1)
    ax.set_xticks([np.sqrt(w0[0] * w0[1]), 1e-3, 1e-2, 1e-1, np.sqrt(wu[0] * wu[1])],
                  ["0", "$10^{-3}$", "0.01", "0.1", "undef."])
    ax.minorticks_off()
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    _fmt_k(ax)
    ax.set_xlabel("Contamination $f_p$ (Hill et al. 2011)", fontsize=TICK_PT)
    ax.set_ylabel("Clusters")
    n_und_q = int(q.hill_undefined.fillna(False).astype(bool).sum())
    ax.text(0.99, 0.99, f"undefined: {n_und_q} quality\ncells (k > 0.25)", transform=ax.transAxes,
            ha="right", va="top", fontsize=SMALL_PT, linespacing=1.1)
    for rank, letter in zip(RANKS, "jkl"):
        fp = examples[rank]["metrics"]["hill_fp"]
        _mark(ax, X_ZERO if fp == 0 else np.clip(fp, FP_LO, FP_HI), letter, y_frac=0.70)
    _letter(fig, ax, "i")
    isi_bins = np.arange(0, 20.0001, 0.25)
    for k, (rank, letter) in enumerate(zip(RANKS, "jkl")):
        e = examples[rank]
        a = fig.add_subplot(gs[k + 1])
        _open(a)
        isi_ms = e["isi"] * 1e3
        a.axvspan(0, TAU_R_MS, color=VERMILLION, alpha=0.15, lw=0)
        a.axvline(TAU_C_MS, color=VERMILLION, lw=0.5, ls=DASH)
        a.hist(isi_ms[isi_ms < isi_bins[-1]], bins=isi_bins, color=BLUE)
        a.set_xlim(0, isi_bins[-1])
        a.set_xlabel(sp.quantity_label("Inter-spike interval", "ms"), fontsize=TICK_PT)
        if k == 0:
            a.set_ylabel("Spike pairs")
        _fmt_k(a)
        m = e["metrics"]
        n_viol = int(np.sum(isi_ms < TAU_R_MS))
        a.set_title(f"{RANK_LABEL[rank]}: {_short_id(e)}\n$f_p$ = {m['hill_fp']:.3f}, "
                    f"{n_viol} ISIs < {TAU_R_MS:g} ms", loc="left", fontsize=SMALL_PT, pad=2,
                    linespacing=1.1)
        _letter(fig, a, letter, dx_mm=-6.0)


EXPECTED = {"clusters": 13710, "quality cells": 9099, "animal-recordings": 45}


def build(sorting=SORTING, expected=EXPECTED, counts=count_line) -> plt.Figure:
    figsize = sp.set_nature_style(width=FIG_W, height_mm=FIG_H_MM, base_font_pt=TICK_PT)
    plt.rcParams["figure.constrained_layout.use"] = False
    d = _pkl(sorting)
    t = d["table"]
    q = t[t.quality]
    _expect("clusters", len(t), expected["clusters"])
    _expect("quality cells", len(q), expected["quality cells"])
    _expect("animal-recordings", t.groupby(["animal", "recording"]).ngroups,
            expected["animal-recordings"])
    fig = plt.figure(figsize=figsize, layout="none")
    top, bottom, gap = 12.0, 9.0, 16.0                          # mm
    row_h = (FIG_H_MM - top - bottom - 3 * gap) / 4
    rows = []
    for i in range(4):
        y1 = 1 - (top + i * (row_h + gap)) / FIG_H_MM
        rows.append(fig.add_gridspec(1, 1, left=0.065, right=0.985, top=y1,
                                     bottom=y1 - row_h / FIG_H_MM)[0])
    row_isolation(fig, rows[0], t, q, d["settings"], counts)
    row_amplitude(fig, rows[1], t, q, d["examples"]["amplitude"])
    row_refractory(fig, rows[2], t, q, d["examples"]["isi"], d["settings"])
    _section(fig, rows[1], "Spike amplitude")
    row_drift(fig, rows[3], t, q, d["examples"]["drift"], d["settings"])
    _section(fig, rows[2], "Refractory violations")
    _section(fig, rows[3], "Amplitude stability")
    return fig


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--name", default="figS1_v2_unit_quality")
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

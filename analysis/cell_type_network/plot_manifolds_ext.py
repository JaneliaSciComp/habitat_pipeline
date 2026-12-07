#!/usr/bin/env python3
"""Figures for the Part 3 extensions (families 24-26 and the rat5675 exploration).

fig_p3x_compare     per (rat, event family), waveform and confirmed tiers: the RS-FS
                    contrast under family 23 ([0,1), movement-regressed), 24 (centred
                    window), 25 (IMU-matched controls, raw rates) and, where present,
                    the raw-rate sensitivity of 23; with each test's null 95 %.
fig_p3x_components  the mean FS and RS change behind each contrast, same layout.
fig_p3x_feral       family 26: pooled contrast per rat and family, and per recording.
fig_p3x_5675        exploration: rat5675 agonistic split by type and focal role.

    python -m analysis.cell_type_network.plot_manifolds_ext
"""

from __future__ import annotations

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

from analysis.cell_type_network.plot_cell_type_network import (             # noqa: E402
    FS_C, INK, MUTED, NULL_C, RS_C, _style)
from analysis.cell_type_network.plot_manifolds import FAM_LABEL, _save      # noqa: E402
from analysis.cell_type_network.run_manifolds import FAMILIES, OUT, RATS    # noqa: E402

# design -> (csv, signal, colour, marker, label)
DESIGNS = [
    ("f23", "rs_fs_change.csv", "moveres", INK, "o", "23: [0,1), move-regressed"),
    ("f23raw", "rs_fs_change.csv", "raw", MUTED, "D", "23: [0,1), raw (sensitivity)"),
    ("f24", "f24_rs_fs_change.csv", "moveres", "#7b4fc9", "s", "24: [-0.5,0.5), move-regressed"),
    ("f25", "f25_matched.csv", "raw", "#1f9e6e", "^", "25: [0,1), IMU-matched, raw"),
]


def _load(csv):
    p = OUT / csv
    if not p.exists():
        return None
    d = pd.read_csv(p)
    if "status" in d:
        d = d[d.status.isin(["ok", "exploratory"]) | d.status.isna()]
    return d


def _cells():
    out, y = [], 0
    base = _load("rs_fs_change.csv")
    for rat in RATS:
        for fam in FAMILIES:
            if ((base.rat == rat) & (base.family == fam)).any():
                out.append((rat, fam, y))
                y += 1
        y += 0.5
    return out


def fig_compare():
    cells = _cells()
    data = {k: _load(csv) for k, csv, *_ in DESIGNS}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.34 * len(cells) + 1.5), sharey=True)
    off = np.linspace(-0.27, 0.27, len(DESIGNS))
    for (rat, fam, y) in cells:
        for ax, tier in zip(axes, ("waveform", "confirmed")):
            for (k, _, sig, col, mk, _lab), dy in zip(DESIGNS, off):
                d = data[k]
                if d is None:
                    continue
                r = d[(d.rat == rat) & (d.family == fam) & (d.signal == sig) & (d.tier == tier)]
                if r.empty or not np.isfinite(r.iloc[0].contrast):
                    continue
                r = r.iloc[0]
                if k != "f23raw":
                    ax.plot([-1.96 * r.null_sd, 1.96 * r.null_sd], [y + dy, y + dy], color=NULL_C,
                            lw=1.6, solid_capstyle="round", zorder=1)
                q = r.get("q_family", np.nan)
                filled = np.isfinite(q) and q < 0.05
                ax.plot(r.contrast, y + dy, mk, ms=3.6, mfc=col if filled else "white", mec=col,
                        mew=0.9, zorder=3, alpha=1 if (np.isfinite(q) or k == "f23raw") else 0.45)
    for ax, tier in zip(axes, ("waveform", "confirmed")):
        ax.axvline(0, color=MUTED, lw=0.6)
        ax.set_title(f"RS - FS contrast, {tier} tier", loc="left")
        ax.set_xlabel("RS - FS change (rate-stratified, SD units)")
    axes[0].set_yticks([y for *_, y in cells],
                       [f"{r.removeprefix('rat')}  {FAM_LABEL[f]}" for r, f, _ in cells], fontsize=5.5)
    axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], ls="", marker=mk, mfc=col, mec=col, ms=4, label=lab)
               for _, _, _, col, mk, lab in DESIGNS]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=6,
               bbox_to_anchor=(0.5, -0.02),
               title="grey bar: that test's null 95%; filled: q_family < .05 (own family); "
                     "faded: not declared", title_fontsize=6)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.0)
    _save(fig, "fig_p3x_compare")


def fig_components():
    cells = _cells()
    data = {k: _load(csv) for k, csv, *_ in DESIGNS}
    fig, axes = plt.subplots(1, len(DESIGNS), figsize=(7.2, 0.26 * len(cells) + 1.3), sharey=True,
                             sharex=True)
    for ax, (k, _, sig, col, mk, lab) in zip(axes, DESIGNS):
        d = data[k]
        for (rat, fam, y) in cells:
            if d is None:
                continue
            r = d[(d.rat == rat) & (d.family == fam) & (d.signal == sig) & (d.tier == "waveform")]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.plot([r.mean_FS, r.mean_RS], [y, y], color=NULL_C, lw=1)
            for v, p, c in ((r.mean_RS, r.p_mean_RS, RS_C), (r.mean_FS, r.p_mean_FS, FS_C)):
                ax.plot(v, y, "o", ms=3.3, mec=c, mfc=c if p < 0.05 else "white", mew=0.8)
        ax.axvline(0, color=MUTED, lw=0.6)
        ax.set_title(lab.replace(", ", "\n", 1), loc="left", fontsize=6.5)
        ax.set_xlabel("mean change (SD)")
    axes[0].set_yticks([y for *_, y in cells],
                       [f"{r.removeprefix('rat')}  {FAM_LABEL[f]}" for r, f, _ in cells], fontsize=5.5)
    axes[0].invert_yaxis()
    fig.suptitle("Mean change of RS (blue) and FS (orange) units, waveform tier "
                 "(filled: that component's own p < .05, uncorrected, descriptive)",
                 x=0.01, ha="left", fontsize=7)
    fig.tight_layout()
    _save(fig, "fig_p3x_components")


FERAL_LABEL = {"encounter": "encounter (EC)", "agonistic": "agonistic (F/C/PS)"}


def fig_feral():
    rs, per = _load("f26_rs_fs_change.csv"), _load("f26_per_recording.csv")
    if rs is None:
        return
    rats = [r for r in RATS if (rs.rat == r).any()]
    fams = list(FERAL_LABEL)
    fig, axes = plt.subplots(len(fams), len(rats), figsize=(7.2, 2.0 * len(fams) + 0.4),
                             squeeze=False)
    for i, fam in enumerate(fams):
        for j, rat in enumerate(rats):
            ax = axes[i, j]
            p = per[(per.rat == rat) & (per.family == fam) & (per.signal == "moveres")
                    & (per.tier == "waveform")].sort_values("recording")
            x = np.arange(len(p))
            ax.plot(x, p.contrast, "o", ms=3, mfc="white", mec=INK, mew=0.8)
            ax.set_xticks(x, [f"{r[4:8]} {r[9:11]}h" for r in p.recording],
                          rotation=90, fontsize=5)
            pool = rs[(rs.rat == rat) & (rs.family == fam) & (rs.signal == "moveres")
                      & (rs.tier == "waveform")]
            if len(pool):
                r = pool.iloc[0]
                ax.axhspan(-1.96 * r.null_sd, 1.96 * r.null_sd, color=NULL_C, alpha=0.6, lw=0)
                filled = np.isfinite(r.q_family) and r.q_family < 0.05
                ax.axhline(r.contrast, color=INK, lw=1.2, ls="-" if filled else "--")
                ax.text(0.02, 0.96, f"pooled {r.contrast:+.3f}, q={r.q_family:.2g}\n"
                        f"{int(r.n_events)} events, {int(r.n_RS)} RS / {int(r.n_FS)} FS",
                        transform=ax.transAxes, va="top", fontsize=5.5)
            ax.axhline(0, color=MUTED, lw=0.5)
            ax.set_title(f"{rat.removeprefix('rat')}  {FERAL_LABEL[fam]}", loc="left")
            if j == 0:
                ax.set_ylabel("RS - FS (waveform)")
    fig.suptitle("Family 26, FERAL multi-day: pooled contrast (line; grey: pooled null 95%) and "
                 "single recordings (open; MMDD and block start hour)", x=0.01, ha="left", fontsize=7)
    fig.tight_layout()
    _save(fig, "fig_p3x_feral")


def fig_5675():
    x = _load("x5675_agonistic_splits.csv")
    if x is None:
        return
    x = x[x.status == "exploratory"]
    splits = list(dict.fromkeys(x.split))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 0.3 * len(splits) * 2 + 1.3), sharey=True,
                             gridspec_kw={"wspace": 0.35})
    ys, labels = [], []
    y = 0
    for s in splits:
        for w in ("[0,1)", "centred"):
            r = x[(x.split == s) & (x.window == w) & (x.signal == "moveres")]
            if r.empty:
                continue
            ys.append((s, w, y))
            n = int(r.iloc[0].n_events)
            labels.append(f"{s}, {w} (n={n})")
            y += 1
        y += 0.4
    for s, w, y in ys:
        r = x[(x.split == s) & (x.window == w)]
        m = r[(r.signal == "moveres") & (r.tier == "waveform")].iloc[0]
        ax = axes[0]
        ax.plot([m.mean_FS, m.mean_RS], [y, y], color=NULL_C, lw=1)
        for v, p, c in ((m.mean_RS, m.p_mean_RS, RS_C), (m.mean_FS, m.p_mean_FS, FS_C)):
            ax.plot(v, y, "o", ms=3.3, mec=c, mfc=c if p < 0.05 else "white", mew=0.8)
        for ax, tier in ((axes[1], "waveform"), (axes[2], "confirmed")):
            for sig, mk, dy, col in (("moveres", "o", 0, INK), ("raw", "D", 0.25, MUTED)):
                q = r[(r.signal == sig) & (r.tier == tier)]
                if q.empty:
                    continue
                q = q.iloc[0]
                if sig == "moveres":
                    ax.plot([-1.96 * q.null_sd, 1.96 * q.null_sd], [y, y], color=NULL_C, lw=2.5,
                            solid_capstyle="round")
                ax.plot(q.contrast, y + dy, mk, ms=3.3, mec=col, mew=0.8,
                        mfc=col if q.p_contrast < 0.05 else "white")
    for ax in axes:
        ax.axvline(0, color=MUTED, lw=0.6)
    axes[0].set_title("Mean change (moveres, waveform)\nRS blue, FS orange", loc="left")
    axes[1].set_title("RS - FS, waveform\ncircle moveres, diamond raw", loc="left")
    axes[2].set_title("RS - FS, confirmed", loc="left")
    for ax in axes:
        ax.set_xlabel("SD units (filled: uncorrected p < .05)")
    axes[0].set_yticks([y for *_, y in ys], labels, fontsize=5.5)
    axes[0].invert_yaxis()
    fig.suptitle("rat5675 agonistic events, EXPLORATORY split (not declared; uncorrected)",
                 x=0.01, ha="left", fontsize=7)
    fig.tight_layout()
    _save(fig, "fig_p3x_5675")


def main() -> int:
    _style()
    fig_compare()
    fig_components()
    fig_feral()
    fig_5675()
    return 0


if __name__ == "__main__":
    sys.exit(main())

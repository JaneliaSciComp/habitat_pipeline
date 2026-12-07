#!/usr/bin/env python3
"""Figures for Part 3 (``results/cell_type_network/manifolds/``), from the stage outputs.

fig_p3_timecourse   event-locked mean z-rate of RS and FS units, per rat and family.
fig_p3_rs_fs        per rat and family: mean standardised change of RS and FS units,
                    and the rate-stratified RS-FS contrast against its shift null.
fig_p3_network      connected-minus-matched-unconnected FS->RS event correlation.
fig_p3_subspace     decoders of continuous variables (CV R^2 vs shift null), RS-FS
                    loading contrast, and the smallest angle between subspaces.

Colours as in ``plot_cell_type_network``: RS blue, FS orange, null grey.

    python -m analysis.cell_type_network.plot_manifolds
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

from analysis.cell_type_network.plot_cell_type_network import (             # noqa: E402
    FS_C, INK, MUTED, NULL_C, RS_C, _style)
from analysis.cell_type_network.run_manifolds import CACHE, FAMILIES, OUT, RATS  # noqa: E402

FAM_LABEL = {"encounter_initiated": "encounter, initiated", "encounter_received":
             "encounter, received", "agonistic": "agonistic (F/C/PS/D)"}
VAR_LABEL = {"speed": "speed (APT)", "partner_distance": "partner distance (APT)",
             "vedba": "VeDBA (IMU)", "gyro_mag": "|gyro| (IMU)"}


def _save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}")


def _results():
    out = {}
    for r in RATS:
        p = CACHE / f"p3result_{r}.pkl"
        if p.exists():
            with open(p, "rb") as fh:
                out[r] = pickle.load(fh)
    return out


def fig_timecourse():
    res = _results()
    fams = list(FAMILIES)
    fig, axes = plt.subplots(len(fams), len(res), figsize=(7.2, 1.45 * len(fams) + 0.3),
                             sharex=True, squeeze=False)
    for j, (rat, R) in enumerate(res.items()):
        u = R["units"]
        types = u[(u.family == u.family.iloc[0]) & (u.signal == "moveres")].type.to_numpy()
        for i, fam in enumerate(fams):
            ax = axes[i, j]
            ev = R["subspace"]["events"].get(fam)
            if ev is None:
                ax.text(0.5, 0.5, f"< 15 events", transform=ax.transAxes, ha="center",
                        va="center", color=MUTED, fontsize=6)
                ax.set_yticks([])
            else:
                t, M = ev["t"], ev["mean_response"]
                for typ, col in (("RS", RS_C), ("FS", FS_C)):
                    sel = types == typ
                    m = M[:, sel].mean(1)
                    se = M[:, sel].std(1) / np.sqrt(sel.sum())
                    ax.fill_between(t, m - se, m + se, color=col, alpha=0.25, lw=0)
                    ax.plot(t, m, color=col, lw=1.2, label=f"{typ} (n={sel.sum()})")
                ax.axvspan(-2, -1, color=NULL_C, alpha=0.3, lw=0)
                ax.axvspan(0, 1, color=NULL_C, alpha=0.15, lw=0)
                ax.axhline(0, color=MUTED, lw=0.5)
                ax.axvline(0, color=MUTED, lw=0.5, ls=":")
                n = R["n_events"][fam]
                ax.text(0.02, 0.95, f"n={n}", transform=ax.transAxes, va="top", fontsize=5.5,
                        color=MUTED)
                if i == 0 or (ax.get_legend_handles_labels()[0] and j == 0 and i == 0):
                    pass
                ax.legend(loc="lower right", fontsize=5, frameon=False, handlelength=1)
            if i == 0:
                ax.set_title(rat.removeprefix("rat"))
            if j == 0:
                ax.set_ylabel(FAM_LABEL[fam].replace(", ", ",\n") + "\nz-rate", fontsize=6)
            if i == len(fams) - 1:
                ax.set_xlabel("time from onset (s)")
    fig.suptitle("Event-locked population rate (sqrt counts, z-scored, baseline [-2,-1] s "
                 "subtracted; mean +- s.e.m. over units; raw, not movement-regressed)",
                 fontsize=7, x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, "fig_p3_timecourse")


def _rows(df, key_cols):
    labels, ys = [], []
    y = 0
    for rat in RATS:
        for fam in FAMILIES:
            if ((df.rat == rat) & (df.family == fam)).any():
                labels.append(f"{rat.removeprefix('rat')}  {FAM_LABEL[fam]}")
                ys.append((rat, fam, y))
                y += 1
        y += 0.5
    return ys, labels


def fig_rs_fs():
    rs = pd.read_csv(OUT / "rs_fs_change.csv")
    rs = rs[rs.status == "ok"]
    ys, labels = _rows(rs, None)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 0.24 * len(ys) + 1.4), sharey=True,
                             gridspec_kw={"width_ratios": [1.1, 1, 1]})
    for rat, fam, y in ys:
        s = rs[(rs.rat == rat) & (rs.family == fam)]
        w = s[(s.signal == "moveres") & (s.tier == "waveform")].iloc[0]
        ax = axes[0]
        ax.plot([w.mean_FS, w.mean_RS], [y, y], color=NULL_C, lw=1)
        ax.plot(w.mean_RS, y, "o", ms=3.5, color=RS_C)
        ax.plot(w.mean_FS, y, "o", ms=3.5, color=FS_C)
        for ax, tier in ((axes[1], "waveform"), (axes[2], "confirmed")):
            for sig, mk, dy in (("moveres", "o", 0.0), ("raw", "D", 0.28)):
                r = s[(s.signal == sig) & (s.tier == tier)]
                if r.empty or not np.isfinite(r.iloc[0].contrast):
                    continue
                r = r.iloc[0]
                if sig == "moveres":
                    ax.plot([-1.96 * r.null_sd, 1.96 * r.null_sd], [y, y], color=NULL_C, lw=3,
                            solid_capstyle="round")
                declared = np.isfinite(r.q_family)
                filled = declared and r.q_family < 0.05
                col = INK if sig == "moveres" else MUTED
                ax.plot(r.contrast, y + dy, mk, ms=3.5 if sig == "moveres" else 2.5,
                        mfc=col if filled else "white", mec=col, mew=0.8,
                        alpha=1 if declared or sig == "raw" else 0.45)
                if sig == "moveres":
                    ax.text(1.01, y, f"{int(r.n_RS)}/{int(r.n_FS)}", transform=ax.get_yaxis_transform(),
                            fontsize=4.5, va="center", color=MUTED)
    for ax in axes:
        ax.axvline(0, color=MUTED, lw=0.6)
    axes[0].set_title("Mean change, movement-regressed\nRS blue, FS orange", loc="left")
    axes[0].set_xlabel("[0,1) s minus [-2,-1) s, / unit SD")
    axes[1].set_title("RS - FS, waveform tier\ncircle: moveres, diamond: raw", loc="left")
    axes[2].set_title("RS - FS, confirmed tier\nfaded: not declared", loc="left")
    for ax in axes[1:]:
        ax.set_xlabel("RS - FS (rate-stratified)\ngrey: null 95%; filled: q < .05")
    axes[0].set_yticks([y for *_, y in ys], labels, fontsize=5.5)
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=2.2)
    _save(fig, "fig_p3_rs_fs")


def fig_network():
    net = pd.read_csv(OUT / "network_test.csv")
    ys, labels = _rows(net, None)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.24 * len(ys) + 1.1), sharey=True)
    for rat, fam, y in ys:
        r = net[(net.rat == rat) & (net.family == fam)].iloc[0]
        ax = axes[0]
        ax.plot([r.null_mean - 1.96 * r.null_sd, r.null_mean + 1.96 * r.null_sd], [y, y],
                color=NULL_C, lw=3, solid_capstyle="round")
        filled = np.isfinite(r.q_family) and r.q_family < 0.05
        ax.plot(r["diff"], y, "o", ms=3.5, mfc=INK if filled else "white", mec=INK, mew=0.8)
        ax.text(1.01, y, f"{int(r.n_connected)}/{int(r.n_unconnected)}",
                transform=ax.get_yaxis_transform(), fontsize=4.5, va="center", color=MUTED)
        ax = axes[1]
        ax.plot(r.mean_r_unconnected, y, "o", ms=3, color=MUTED, mfc="white")
        ax.plot(r.mean_r_connected, y, "o", ms=3.5, color=FS_C)
    for ax in axes:
        ax.axvline(0, color=MUTED, lw=0.6)
    axes[0].set_title("Connected - matched unconnected FS->RS pairs\n"
                      "(r across events of the two units' changes)", loc="left")
    axes[0].set_xlabel("difference in r (grey: label-permutation null 95%;\n"
                       "filled: q_family < .05; right: connected/unconnected pairs)")
    axes[1].set_title("Mean r: connected (orange), unconnected (open)", loc="left")
    axes[1].set_xlabel("Pearson r across events")
    axes[0].set_yticks([y for *_, y in ys], labels, fontsize=5.5)
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=2.5)
    _save(fig, "fig_p3_network")


SHORT = {"encounter_initiated": "EC init", "encounter_received": "EC recv", "agonistic": "agon",
         "speed": "speed", "partner_distance": "partner dist", "vedba": "VeDBA",
         "gyro_mag": "|gyro|"}


def fig_subspace():
    dec = pd.read_csv(OUT / "subspace_decoders.csv")
    load = pd.read_csv(OUT / "subspace_loadings.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.22 * len(dec) + 1.2), sharey=True)
    lab = [f"{r.rat.removeprefix('rat')}  {VAR_LABEL.get(r.variable, r.variable)}"
           for r in dec.itertuples()]
    for y, r in enumerate(dec.itertuples()):
        axes[0].plot([0, r.null_r2_p95], [y, y], color=NULL_C, lw=3, solid_capstyle="round")
        axes[0].plot(r.cv_r2, y, "o", ms=3.5, color=INK,
                     mfc=INK if r.p_shift < 0.05 else "white")
        l = load[(load.rat == r.rat) & (load.variable == r.variable)]
        if len(l):
            l = l.iloc[0]
            axes[1].plot([l.mean_FS, l.mean_RS], [y, y], color=NULL_C, lw=1)
            axes[1].plot(l.mean_RS, y, "o", ms=3.5, color=RS_C)
            axes[1].plot(l.mean_FS, y, "o", ms=3.5, color=FS_C)
    axes[0].set_yticks(range(len(lab)), lab, fontsize=5.5)
    axes[0].invert_yaxis()
    for ax in axes:
        ax.axvline(0, color=MUTED, lw=0.6)
    axes[0].set_title("Population decoder, blocked CV R^2\ngrey: 0 to shift-null 95th pct",
                      loc="left")
    axes[0].set_xlabel("CV R^2 (filled: p_shift < .05)")
    axes[1].set_title("Mean unit loading (r with the variable)\nRS blue, FS orange; descriptive",
                      loc="left")
    axes[1].set_xlabel("Pearson r, 0.5 s bins")
    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig_p3_subspace")


def fig_angles():
    ang = pd.read_csv(OUT / "subspace_angles.csv")
    if ang.empty:
        return
    short = lambda x: SHORT.get(x.split(":", 1)[1], x.split(":", 1)[1])
    lab = [f"{r.rat.removeprefix('rat')}  {short(r.a)} / {short(r.b)}" for r in ang.itertuples()]
    fig, ax = plt.subplots(figsize=(3.6, 0.16 * len(ang) + 1.0))
    for y, r in enumerate(ang.itertuples()):
        ax.plot([r.random_min_angle_p5, 90], [y, y], color=NULL_C, lw=3, solid_capstyle="round")
        ax.plot(r.min_angle_deg, y, "o", ms=3, color=INK)
    ax.set_yticks(range(len(lab)), lab, fontsize=5)
    ax.invert_yaxis()
    ax.set_title("Smallest principal angle between subspaces\n"
                 "event: top-3 PCs; decoder: 1-D; grey: random pairs above 5th pct", loc="left")
    ax.set_xlabel("degrees")
    fig.tight_layout()
    _save(fig, "fig_p3_angles")


def main() -> int:
    _style()
    fig_timecourse()
    fig_rs_fs()
    fig_network()
    fig_subspace()
    fig_angles()
    return 0


if __name__ == "__main__":
    sys.exit(main())

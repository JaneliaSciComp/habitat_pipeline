#!/usr/bin/env python3
"""Figures for the feature-manifold analysis (``results/feature_manifolds/``).

fig_fm_encoding      unique variance per feature group and rat, against the shift null
fig_fm_overlap       cross-half subspace alignment per group pair (vs the covariance null)
fig_fm_sharing       unit-level sharing per group pair, and specialisation per rat
fig_fm_multiplicity  how many groups each unit encodes, against independence

    python -m analysis.feature_manifolds.plot_feature_manifolds
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.cell_type_network.plot_cell_type_network import INK, MUTED, NULL_C, _style  # noqa: E402
from analysis.feature_manifolds import run_feature_manifolds as rfm  # noqa: E402
from analysis.feature_manifolds.run_feature_manifolds import ALPHA, OUT, RATS  # noqa: E402

LOW_C, HIGH_C = "#257de0", "#f47230"
FLOOR = 1e-5
DIV = LinearSegmentedColormap.from_list("fm_div", [LOW_C, "#f4f4f4", HIGH_C])
LABEL = {"movement": "movement", "posture": "head posture", "space": "space",
         "proximity": "partner distance", "bearing": "partner bearing",
         "identity_nearest": "identity (nearest)", "events": "social events",
         "identity_event": "identity (event)", "state": "rest/active"}


def _save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}")


def _rats(df):
    return [r for r in RATS if (df.rat == r).any()]


def _groups(df, rat, col="group"):
    return list(dict.fromkeys(df[df.rat == rat][col]))


SYM_C = 3e-4                      # asinh axis: linear within ~±3e-4, logarithmic beyond
X_LIM = (-0.03, 0.5)
X_TICKS = (-1e-2, -1e-3, 0, 1e-3, 1e-2, 1e-1)
VIOLIN_C, TOTAL_C = "#9cc2ee", "#f8b98f"
TOTAL = "all features"


def _sym(v):
    return np.arcsinh(np.asarray(v, float) / SYM_C)


def _tick_label(v):
    return "0" if v == 0 else f"{'-' if v < 0 else ''}10$^{{{int(round(np.log10(abs(v))))}}}$"


def fig_encoding():
    """Per-unit unique R² per group (violins), mean over units against the shift null, and the joint R² of
    all feature groups together (full model minus the time-in-session nuisance; descriptive)."""
    enc = pd.read_csv(OUT / "encoding.csv")
    units = pd.read_csv(OUT / "units.csv")
    rats = _rats(enc)
    n_rows = {r: (enc.rat == r).sum() + 1 for r in rats}
    top = [r for r in rats if r in ("rat631", "rat630")]
    bot = [r for r in rats if r not in top]
    fig = plt.figure(figsize=(7.4, 6.6))
    g = fig.add_gridspec(2, 3, height_ratios=[max(n_rows[r] for r in top), max(n_rows[r] for r in bot)],
                         hspace=0.32, wspace=0.2)
    axes = {r: fig.add_subplot(g[0, k]) for k, r in enumerate(top)}
    axes |= {r: fig.add_subplot(g[1, k]) for k, r in enumerate(bot)}
    lo, hi = _sym(X_LIM)
    for rat, ax in axes.items():
        d = enc[enc.rat == rat].reset_index(drop=True)
        u = units[units.rat == rat]
        names = [TOTAL] + list(d.group)
        vals = [(u.r2_full - u.r2_nuisance).to_numpy()] + [u[f"dr2_{gr}"].to_numpy() for gr in d.group]
        y = np.arange(len(names))
        tv = [np.clip(_sym(v[np.isfinite(v)]), lo, hi) for v in vals]
        parts = ax.violinplot(tv, positions=y, orientation="horizontal", widths=0.82, showextrema=False,
                              bw_method=0.25)
        for k, body in enumerate(parts["bodies"]):
            body.set_facecolor(TOTAL_C if k == 0 else VIOLIN_C)
            body.set_edgecolor("none")
            body.set_alpha(1)
        ax.axvline(0, color=NULL_C, lw=0.6, zorder=0)
        ax.axhline(0.5, color=NULL_C, lw=0.6)
        for yi, v in zip(y, vals):
            ax.plot([_sym(np.nanmedian(v))] * 2, [yi - 0.28, yi + 0.28], color="white", lw=1.2,
                    solid_capstyle="butt")
        ax.plot(_sym(np.nanmean(vals[0])), 0, "D", ms=4, mec=INK, mfc="white", mew=0.8)
        tr = ax.get_yaxis_transform()
        ax.text(1.02, 0, f"{100 * (vals[0] > 0).mean():.0f}%\n> 0", transform=tr, va="center", ha="left",
                fontsize=5.3, color=MUTED, linespacing=0.9)
        ax.text(1.02, -0.62, "units\np < .05", transform=tr, va="bottom", ha="left", fontsize=5,
                color=MUTED, linespacing=0.9)
        for yi, r in zip(y[1:], d.itertuples()):
            ax.plot([_sym(r.null_p95)] * 2, [yi - 0.36, yi + 0.36], color=MUTED, lw=1.2,
                    solid_capstyle="butt")
            s = r.q_family < ALPHA
            ax.plot(_sym(r.mean_delta_r2), yi, "o", ms=4, mec=INK, mew=0.8, mfc=INK if s else "white")
            ax.text(1.02, yi, f"{100 * r.frac_units_p05:.0f}%", transform=tr, va="center", ha="left",
                    fontsize=5.3, color=MUTED)
        ax.set_xlim(lo, hi)
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.set_xticks(_sym(X_TICKS), [_tick_label(t) for t in X_TICKS])
        ax.set_yticks(y, [LABEL.get(n, n) for n in names] if rat in FIRST else [])
        ax.set_title(f"{rat.removeprefix('rat')} (n={len(u)})", loc="left")
        ax.set_xlabel("unique R² per unit")
    for ax in axes.values():
        ax.tick_params(axis="y", length=0)
    fig.suptitle("Variance explained per unit. Violins: units (white line: median). Top row: all feature "
                 "groups jointly (full model minus time-in-session; diamond: mean; descriptive).\nOther rows: "
                 "unique R² of each group; circle: mean over units (filled: q_family < .05); grey bar: "
                 "shift-null 95th pct of the mean; text: units with own p < .05 (5% by chance).\nAxis: "
                 "asinh, linear within ±3·10$^{-4}$, logarithmic beyond; values outside [-0.03, 0.5] "
                 "are drawn at the edge.", x=0.01, y=0.995, ha="left", va="top", fontsize=6.3)
    fig.subplots_adjust(left=0.1, right=0.955, top=0.9, bottom=0.07)
    _save(fig, "fig_fm_encoding")


def _pair_matrix(df, rat, groups, val):
    M = np.full((len(groups), len(groups)), np.nan)
    S = np.zeros_like(M, bool)
    for r in df[df.rat == rat].itertuples():
        i, j = groups.index(r.a), groups.index(r.b)
        M[i, j] = M[j, i] = getattr(r, val)
        S[i, j] = S[j, i] = r.q_family < ALPHA
    return M, S


def _heat(ax, M, S, groups, norm, fmt, diag=None, T=None, ylabels=True):
    """Lower triangle: colour by ``M``, print ``T`` (default ``M``); ``*`` and bold where ``S``."""
    T = M if T is None else T
    n = len(groups)
    upper = np.triu(np.ones((n, n), bool), 1)
    M = np.where(upper, np.nan, M)
    im = ax.imshow(M, cmap=DIV, norm=norm)
    for i in range(n):
        for j in range(i + 1):
            if i == j:
                if diag is not None:
                    ax.text(j, i, fmt(diag[i]), ha="center", va="center", fontsize=4.6, color=MUTED)
                continue
            if np.isfinite(T[i, j]):
                ax.text(j, i, fmt(T[i, j]) + ("*" if S[i, j] else ""), ha="center", va="center",
                        fontsize=4.6, color=INK, fontweight="bold" if S[i, j] else "normal")
    ax.set_xticks(range(n), [LABEL[g] for g in groups], rotation=60, ha="right", fontsize=5.3)
    ax.set_yticks(range(n), [LABEL[g] for g in groups] if ylabels else [], fontsize=5.3)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def _layout(fig, extra: bool):
    """Top row: 631, 630 (+ an extra panel); bottom row: the three cohort-9 rats."""
    g = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.45, wspace=0.12)
    top = [fig.add_subplot(g[0, 0]), fig.add_subplot(g[0, 1])]
    bot = [fig.add_subplot(g[1, k]) for k in range(3)]
    ex = fig.add_subplot(g[0, 2]) if extra else None
    return dict(zip(["rat631", "rat630", "rat4678", "rat4679", "rat5675"], top + bot)), ex


FIRST = {"rat631", "rat4678"}


def fig_overlap():
    geo = pd.read_csv(OUT / "overlap.csv")
    cei = pd.read_csv(OUT / "ceilings.csv")
    geo["log2_vs_null"] = np.log2(geo.alignment / geo.null_mean)
    fig = plt.figure(figsize=(7.4, 6.4))
    axes, ex = _layout(fig, extra=True)
    lim = np.nanmax(np.abs(geo.log2_vs_null))
    norm = TwoSlopeNorm(0, -lim, lim)
    im = None
    for rat, ax in axes.items():
        if not (geo.rat == rat).any():
            ax.axis("off")
            continue
        gs = _groups(cei, rat)
        M, S = _pair_matrix(geo, rat, gs, "log2_vs_null")
        A, _ = _pair_matrix(geo, rat, gs, "alignment")
        c = cei[cei.rat == rat].set_index("group").ceiling
        im = _heat(ax, M, S, gs, norm, lambda v: f"{v:.2f}", diag=[c[g] for g in gs], T=A,
                   ylabels=rat in FIRST)
        ax.set_title(rat.removeprefix("rat"), loc="left")
    ex.axis("off")
    cax = ex.inset_axes([0.15, 0.55, 0.07, 0.4])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("log2(alignment / null mean)", fontsize=5.8)
    ex.text(0.0, 0.42, "Numbers: cross-half alignment index\n(0 orthogonal, 1 identical).\n"
            "Colour: against random subspaces drawn\nfrom the activity covariance; blue = more\n"
            "orthogonal than chance, orange = more\naligned. Diagonal (grey): the group's\n"
            "own split-half ceiling. *: q_family < .05.", transform=ex.transAxes, va="top", fontsize=5.8)
    fig.suptitle("Overlap of the feature groups' unique subspaces", x=0.01, ha="left", fontsize=7.5)
    _save(fig, "fig_fm_overlap")


def fig_sharing():
    sha = pd.read_csv(OUT / "sharing.csv")
    spe = pd.read_csv(OUT / "specialisation.csv")
    cei = pd.read_csv(OUT / "ceilings.csv")
    fig = plt.figure(figsize=(7.4, 6.4))
    axes, ex = _layout(fig, extra=True)
    lim = np.nanmax(np.abs(sha.rho))
    norm = TwoSlopeNorm(0, -lim, lim)
    im = None
    for rat, ax in axes.items():
        if not (sha.rat == rat).any():
            ax.axis("off")
            continue
        gs = _groups(cei, rat)
        M, S = _pair_matrix(sha, rat, gs, "rho")
        im = _heat(ax, M, S, gs, norm, lambda v: f"{v:+.2f}", ylabels=rat in FIRST)
        ax.set_title(rat.removeprefix("rat"), loc="left")
    pos = ex.get_position()
    ex.set_position([pos.x0 + 0.06, pos.y0 + 0.05, pos.width - 0.06, pos.height * 0.55])
    y = np.arange(len(spe))
    for yi, r in zip(y, spe.itertuples()):
        ax = ex
        ax.plot([r.null_lo, r.null_hi], [yi, yi], color=NULL_C, lw=3, solid_capstyle="round")
        ax.plot([r.floor], [yi], "|", color=MUTED, ms=6)
        s = r.q_family < ALPHA
        ax.plot(r.specialisation, yi, "o", ms=4, mec=INK, mfc=INK if s else "white", mew=0.8)
    ex.set_yticks(y, [r.removeprefix("rat") for r in spe.rat])
    ex.invert_yaxis()
    ex.set_xlim(0, 1)
    ex.set_xlabel("specialisation (tick: 1/G, fully mixed;\n1: one group per unit)", fontsize=6)
    ex.set_title("Specialisation (grey: null 95%;\nfilled: q_family < .05)", loc="left", fontsize=6.5)
    cax = fig.add_axes([0.93, 0.12, 0.012, 0.3])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("cross-half Spearman ρ of unique R²\nwithin rate strata (null ≈ 0)", fontsize=5.8)
    fig.suptitle("Do the same units encode both groups? (blue: different units; orange: the same units; "
                 "*: q_family < .05)", x=0.01, ha="left", fontsize=7.5)
    _save(fig, "fig_fm_sharing")


def fig_multiplicity():
    """How many groups is each unit selective for (per-unit BH within rat and group), vs independence."""
    from analysis._common._stats_utils import benjamini_hochberg
    units = pd.read_csv(OUT / "units.csv")
    rats = _rats(units)
    fig, axes = plt.subplots(1, len(rats), figsize=(7.2, 1.9), sharey=True)
    rows = []
    for ax, rat in zip(np.atleast_1d(axes), rats):
        u = units[units.rat == rat]
        gs = [c[2:] for c in u.columns if c.startswith("p_") and u[c].notna().any()]
        sel = np.column_stack([benjamini_hochberg(u[f"p_{g}"].to_numpy()) < ALPHA for g in gs])
        k = sel.sum(1)
        obs = np.bincount(k, minlength=len(gs) + 1)
        # independence within rate strata: Poisson-binomial of the per-stratum marginals
        exp = np.zeros(len(gs) + 1)
        for s in np.unique(u.stratum):
            m = (u.stratum == s).to_numpy()
            pk = np.array([1.0])
            for q in sel[m].mean(0):
                pk = np.convolve(pk, [1 - q, q])
            exp += m.sum() * pk
        x = np.arange(len(gs) + 1)
        ax.bar(x, obs, color=MUTED, width=0.7, label="observed")
        ax.plot(x, exp, "o", ms=3.5, mfc="white", mec=INK, mew=0.8, label="independent")
        ax.set_title(f"{rat.removeprefix('rat')} (n={len(u)})", loc="left")
        ax.set_xlabel("groups encoded")
        ax.set_xticks(x)
        rows.append({"rat": rat, **{f"obs_{i}": int(obs[i]) for i in x}, **{f"exp_{i}": exp[i] for i in x},
                     **{f"frac_sel_{g}": float(sel[:, i].mean()) for i, g in enumerate(gs)}})
    np.atleast_1d(axes)[0].set_ylabel("units")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=5.5)
    fig.suptitle("Number of feature groups each unit encodes (own shift-null BH q < .05 within rat and "
                 "group) against independent selectivity within rate strata; descriptive",
                 x=0.01, ha="left", fontsize=7)
    fig.tight_layout()
    _save(fig, "fig_fm_multiplicity")
    pd.DataFrame(rows).to_csv(OUT / "multiplicity.csv", index=False)


SMOOTH_C = {0.25: "#8fbdf0", 0.5: "#1f5fae"}          # one hue, light -> dark with sigma


def _load_all(name):
    """``name`` CSV of the primary run and of each smoothing width found, keyed by sigma."""
    out = {0.0: pd.read_csv(rfm.out_dir(0) / name)}
    for sm in rfm.SMOOTH_SIGMAS_S:
        f = rfm.out_dir(sm) / name
        if f.exists():
            out[sm] = pd.read_csv(f)
    return out


def _paired(ax, tabs, keys, val, transform=None, lim=None, sig=True):
    t0 = tabs[0.0].set_index(keys)
    for sm, t in tabs.items():
        if not sm:
            continue
        m = t0.join(t.set_index(keys), rsuffix="_s", how="inner")
        x, y = m[val].to_numpy(float), m[f"{val}_s"].to_numpy(float)
        if transform is not None:
            x, y = transform(x), transform(y)
        filled = (m.q_family_s < ALPHA).to_numpy() if sig and "q_family_s" in m else np.ones(len(m), bool)
        ax.scatter(x[filled], y[filled], s=14, color=SMOOTH_C[sm], edgecolor="white", linewidth=0.4,
                   label=f"σ {sm:g} s", zorder=3)
        ax.scatter(x[~filled], y[~filled], s=14, facecolor="white", edgecolor=SMOOTH_C[sm], linewidth=0.9,
                   zorder=3)
    lo, hi = lim if lim is not None else (min(ax.get_xlim()[0], ax.get_ylim()[0]),
                                          max(ax.get_xlim()[1], ax.get_ylim()[1]))
    ax.plot([lo, hi], [lo, hi], color=NULL_C, lw=0.8, zorder=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")


def fig_smoothing():
    """Paired comparison of each smoothing width against the primary (unsmoothed) run."""
    enc, cei, geo, sha = (_load_all(f) for f in ("encoding.csv", "ceilings.csv", "overlap.csv",
                                                 "sharing.csv"))
    if len(enc) < 2:
        print("  no smoothed results yet")
        return
    fig, axes = plt.subplots(1, 5, figsize=(8.6, 2.25))
    lo, hi = _sym((-3e-3, 0.08))
    _paired(axes[0], enc, ["rat", "group"], "mean_delta_r2", _sym, (lo, hi))
    tk = (-1e-3, 0, 1e-3, 1e-2)
    axes[0].set_xticks(_sym(tk), [_tick_label(t) for t in tk])
    axes[0].set_yticks(_sym(tk), [_tick_label(t) for t in tk])
    axes[0].set_title("mean unique R²\n(rat × group)", loc="left")
    _paired(axes[1], cei, ["rat", "group"], "ceiling", lim=(0, 1), sig=False)
    axes[1].set_title("split-half ceiling\n(rat × group)", loc="left")
    _paired(axes[2], geo, ["rat", "a", "b"], "alignment", lim=(0, 0.26))
    axes[2].set_title("pair alignment\n(rat × pair)", loc="left")
    _paired(axes[3], geo, ["rat", "a", "b"], "null_mean", lim=(0, 0.14), sig=False)
    axes[3].set_title("null mean alignment\n(rat × pair)", loc="left")
    m = max(np.nanmax(np.abs(t.rho)) for t in sha.values()) * 1.05
    _paired(axes[4], sha, ["rat", "a", "b"], "rho", lim=(-m, m))
    axes[4].set_title("unit sharing ρ\n(rat × pair)", loc="left")
    for ax in axes:
        ax.set_xlabel("unsmoothed (primary)")
    axes[0].set_ylabel("smoothed")
    axes[4].legend(frameon=False, fontsize=5.8, loc="lower right", handletextpad=0.2)
    fig.suptitle("Smoothing sensitivity: each point is one test, smoothed against the primary run "
                 "(filled: q_family < .05 in the smoothed family; grey: identity line)",
                 x=0.01, ha="left", fontsize=7)
    fig.tight_layout(w_pad=1.0)
    _save(fig, "fig_fm_smoothing")


def main(argv=None) -> int:
    import argparse
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--smooth-s", type=float, default=0.0,
                    help="draw the standard figures for this smoothing width (into its directory)")
    ap.add_argument("--compare", action="store_true", help="only the smoothed-vs-primary figure")
    a = ap.parse_args(argv)
    _style()
    if a.compare:
        fig_smoothing()
        return 0
    OUT = rfm.out_dir(a.smooth_s)
    fig_encoding()
    fig_overlap()
    fig_sharing()
    fig_multiplicity()
    return 0


if __name__ == "__main__":
    sys.exit(main())

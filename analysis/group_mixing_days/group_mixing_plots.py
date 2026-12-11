"""Figure for ``run_group_mixing_days``: behaviour and neural group signal on one day axis."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "scripts" / "paper") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts" / "paper"))
import style_paper as sp  # noqa: E402

from analysis.group_mixing_days import group_mixing_days as gm  # noqa: E402

# Okabe-Ito blue / orange (the Nature palette's colour-blind-safe pair); markers differ too
RAT_STYLE = {"rat630": dict(color="#0072B2", marker="o"),
             "rat631": dict(color="#E69F00", marker="s")}
INK, MUTED, GRID = "#0b0b0b", "#8a8980", "#d9d8d4"


def _axis(ax, ylabel, zero=True):
    if zero:
        ax.axhline(0, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2, top=False, right=False)


def _day_ticks(ax):
    ax.set_xlim(0, 6)
    ax.set_xticks(range(0, 7))
    ax.set_xlabel("Days since merge (Dec 16 = 0)")


def _neural(ax, ok, col, title, scored=None):
    for rat, st in RAT_STYLE.items():
        s = ok[(ok["animal"] == rat)].dropna(subset=[col]).sort_values("x_days")
        off = -0.03 if rat == "rat630" else 0.03
        ax.errorbar(s["x_days"] + off, s[col], yerr=[s[col] - s[col + "_lo"],
                                                     s[col + "_hi"] - s[col]],
                    fmt=st["marker"], ms=3.5, color=st["color"], ecolor=st["color"],
                    elinewidth=0.6, capsize=0, label=rat)
    if scored is not None and len(scored):
        sc = scored[scored["status"] == "success"].dropna(subset=[col])
        for rat, st in RAT_STYLE.items():
            r = sc[sc["animal"] == rat]
            ax.scatter(r["x_days"] + 0.1, r[col], s=12, marker=st["marker"],
                       facecolor="white", edgecolor=st["color"], lw=0.8,
                       label=f"{rat}, hand-scored", zorder=3)
    _axis(ax, "Balanced accuracy\nminus block-shuffle null")
    _day_ticks(ax)
    ax.set_title(title, loc="left")
    ax.legend(frameon=False, loc="upper right", ncol=2)


def _scatter(ax, ok, col, title):
    parts = []
    for rat, st in RAT_STYLE.items():
        s = ok[ok["animal"] == rat].dropna(subset=[col])
        ax.scatter(s["beh_own_minus_other"], s[col], s=14, color=st["color"],
                   marker=st["marker"], label=rat, zorder=3)
        r = gm.spearman_permutation(s[col], s["beh_own_minus_other"])
        parts.append(f"{rat[3:]} \u03c1 {r['rho']:+.2f}, p {r['p']:.2f}")
    _axis(ax, "Decoding minus null")
    ax.axvline(0, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.set_xlabel("Group preference, own \u2212 other")
    ax.set_title(title + "\n" + "; ".join(parts), loc="left")


def plot_summary(tab: pd.DataFrame, days: pd.DataFrame, scored: pd.DataFrame,
                 stem: Path) -> None:
    sp.set_nature_style(width="double", height_mm=165)
    plt.rcParams["figure.constrained_layout.use"] = False
    fig = plt.figure(figsize=sp.nature_figsize("double", 165))
    gs = fig.add_gridspec(3, 3, left=0.08, right=0.98, top=0.95, bottom=0.06,
                          wspace=0.5, hspace=0.75)
    ok = tab[tab["status"] == "success"]
    n10 = int(ok["n_match"].min()) if len(ok) else 0

    ax = fig.add_subplot(gs[0, :2])
    ax.plot(days["x_days"], days["own_minus_other"], color=INK, lw=1.2, marker="D", ms=3.5,
            label="whole day")
    for rat, st in RAT_STYLE.items():
        s = ok[ok["animal"] == rat]
        ax.scatter(s["x_days"], s["beh_own_minus_other"], s=14, facecolor="white",
                   edgecolor=st["color"], marker=st["marker"], lw=0.9, zorder=3,
                   label=f"{rat} block windows")
    _axis(ax, "Preference index\nown \u2212 other")
    _day_ticks(ax)
    ax.set_title("Behaviour: group preference in time together (APT, < 1.5 body lengths)",
                 loc="left")
    ax.legend(frameon=False, loc="upper right")
    sp.add_panel_label(ax, "a", x=-0.08)

    ax = fig.add_subplot(gs[0, 2])
    for rat, st in RAT_STYLE.items():
        s = ok[ok["animal"] == rat]
        ax.scatter(s["x_days"], s["label_time_v"], s=14, color=st["color"],
                   marker=st["marker"], label=rat)
    _axis(ax, "Cram\u00e9r's V, label\nv 15-min block", zero=False)
    ax.set_ylim(0, 0.7)
    _day_ticks(ax)
    ax.set_title("Own/other encounters\nclustered in time", loc="left")
    sp.add_panel_label(ax, "b", x=-0.3)

    ax = fig.add_subplot(gs[1, :2])
    _neural(ax, ok, "m_pop_excess",
            f"Neural, declared: own v other group, {n10} encounters per class "
            "(median, 95% of 50 draws)", scored)
    sp.add_panel_label(ax, "c", x=-0.08)
    ax = fig.add_subplot(gs[1, 2])
    _scatter(ax, ok, "m_pop_excess", f"{n10} per class (declared test)")
    sp.add_panel_label(ax, "d", x=-0.3)

    ax = fig.add_subplot(gs[2, :2])
    _neural(ax, ok, "m30_pop_excess",
            "Neural, sensitivity: 30 encounters per class (blocks with \u2265 30 each)", scored)
    sp.add_panel_label(ax, "e", x=-0.08)
    ax = fig.add_subplot(gs[2, 2])
    _scatter(ax, ok, "m30_pop_excess", "30 per class (sensitivity)")
    sp.add_panel_label(ax, "f", x=-0.3)

    fig.savefig(str(stem) + ".png", dpi=300, facecolor="white")
    fig.savefig(str(stem) + ".svg", facecolor="white")
    sp.save_nature_figure(fig, str(stem) + ".pdf")
    plt.close(fig)


def _chance_axis(ax, ylabel):
    ax.axhline(0.5, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2, top=False, right=False)


def _trend(ax, x, y, st, alternative):
    """Least-squares line over the rat's x range; returns the Spearman legend text."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size >= 3:
        k, c = np.polyfit(x, y, 1)
        xx = np.array([x.min(), x.max()])
        ax.plot(xx, k * xx + c, color=st["color"], lw=1.0, zorder=2)
    r = gm.spearman_permutation(y, x, alternative=alternative)
    return f"\u03c1 {r['rho']:+.2f}, p {r['p']:.3f}".replace("-", "\u2212")


def _trend_legend(ax, texts, loc, **kw):
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=RAT_STYLE[r]["color"], marker=RAT_STYLE[r]["marker"],
                      ms=3.5, lw=1.0) for r in texts]
    labels = [f"{r}: {t}" for r, t in texts.items()]
    return ax.legend(handles, labels, frameon=False, loc=loc, handlelength=1.8, **kw)


def plot_raw(tab: pd.DataFrame, days: pd.DataFrame, scored: pd.DataFrame,
             stem: Path) -> None:
    """Raw balanced accuracy (chance 0.5), blocks with >= 30 encounters per group.

    Trend lines are least-squares fits per rat; the legend gives Spearman rho and a
    one-sided permutation p (rho > 0 against preference, rho < 0 against days).
    """
    sp.set_nature_style(width="double", height_mm=125)
    plt.rcParams["figure.constrained_layout.use"] = False
    fig = plt.figure(figsize=sp.nature_figsize("double", 125))
    gs = fig.add_gridspec(2, 3, left=0.08, right=0.98, top=0.93, bottom=0.09,
                          wspace=0.5, hspace=0.6)

    ax = fig.add_subplot(gs[0, :2])
    ax.plot(days["x_days"], days["own_minus_other"], color=INK, lw=1.2, marker="D", ms=3.5,
            label="whole day")
    for rat, st in RAT_STYLE.items():
        s = tab[tab["animal"] == rat]
        ax.scatter(s["x_days"], s["beh_own_minus_other"], s=14, facecolor="white",
                   edgecolor=st["color"], marker=st["marker"], lw=0.9, zorder=3,
                   label=f"{rat} block windows")
    _axis(ax, "Preference index\nown \u2212 other")
    _day_ticks(ax)
    ax.set_title("Behaviour: group preference in time together (APT, < 1.5 body lengths)",
                 loc="left")
    ax.legend(frameon=False, loc="upper right")
    sp.add_panel_label(ax, "a", x=-0.08)

    ax = fig.add_subplot(gs[0, 2])
    texts = {}
    for rat, st in RAT_STYLE.items():
        s = tab[tab["animal"] == rat]
        ax.scatter(s["beh_own_minus_other"], s["acc30"], s=14, color=st["color"],
                   marker=st["marker"], zorder=3)
        texts[rat] = _trend(ax, s["beh_own_minus_other"], s["acc30"], st, "greater")
    _chance_axis(ax, "Balanced accuracy")
    ax.axvline(0, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.set_xlabel("Group preference, own \u2212 other")
    ax.set_ylim(0.36, 0.82)
    ax.set_title("Decoding v preference\n(30 per class)", loc="left")
    _trend_legend(ax, texts, "upper left")
    sp.add_panel_label(ax, "b", x=-0.3)

    ax = fig.add_subplot(gs[1, :2])
    texts = {}
    for rat, st in RAT_STYLE.items():
        s = tab[tab["animal"] == rat].sort_values("x_days")
        off = -0.03 if rat == "rat630" else 0.03
        ax.errorbar(s["x_days"] + off, s["acc30"],
                    yerr=[s["acc30"] - s["acc30_lo"], s["acc30_hi"] - s["acc30"]],
                    fmt=st["marker"], ms=3.5, color=st["color"], ecolor=st["color"],
                    elinewidth=0.6, capsize=0, alpha=0.9)
        texts[rat] = _trend(ax, s["x_days"] + off, s["acc30"], st, "less")
    leg = _trend_legend(ax, texts, "lower left", bbox_to_anchor=(0.40, 0.0), ncol=1,
                        title="FERAL, trend v days", title_fontsize=plt.rcParams["legend.fontsize"])
    leg._legend_box.align = "left"
    ax.add_artist(leg)
    if len(scored):
        hs = []
        for rat, st in RAT_STYLE.items():
            r = scored[scored["animal"] == rat]
            hs.append(ax.scatter(r["x_days"] + 0.1, r["acc30"], s=12, marker=st["marker"],
                                 facecolor="white", edgecolor=st["color"], lw=0.8, zorder=3,
                                 label=f"{rat}, hand-scored"))
        ax.legend(handles=hs, frameon=False, loc="lower left")
    _chance_axis(ax, "Balanced accuracy\n(chance 0.5)")
    _day_ticks(ax)
    ax.set_ylim(0.12, 0.88)
    ax.set_yticks(np.arange(0.3, 0.81, 0.1))
    ax.set_title("Neural: own v other group, 30 encounters per class "
                 "(median, 95% of 50 draws)", loc="left")
    sp.add_panel_label(ax, "c", x=-0.08)

    ax = fig.add_subplot(gs[1, 2])
    texts = {}
    for rat, st in RAT_STYLE.items():
        s = tab[tab["animal"] == rat]
        sig = s["q_free"] < 0.05
        ax.scatter(s.loc[sig, "x_days"], s.loc[sig, "acc_full"], s=14, color=st["color"],
                   marker=st["marker"], zorder=3)
        ax.scatter(s.loc[~sig, "x_days"], s.loc[~sig, "acc_full"], s=14, facecolor="white",
                   edgecolor=st["color"], marker=st["marker"], lw=0.8, zorder=3)
        texts[rat] = _trend(ax, s["x_days"], s["acc_full"], st, "less")
    _chance_axis(ax, "Balanced accuracy")
    _day_ticks(ax)
    ax.set_ylim(0.36, 0.86)
    ax.set_title("All encounters per block\nfilled: q < 0.05 v free shuffle", loc="left")
    _trend_legend(ax, texts, "upper right")
    sp.add_panel_label(ax, "d", x=-0.3)

    fig.savefig(str(stem) + ".png", dpi=300, facecolor="white")
    fig.savefig(str(stem) + ".svg", facecolor="white")
    sp.save_nature_figure(fig, str(stem) + ".pdf")
    plt.close(fig)

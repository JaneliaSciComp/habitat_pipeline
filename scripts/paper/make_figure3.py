"""Figure 3 of the manuscript: frontal cortex units respond to encounters and differ by partner.

Built for Section 2.5 of ``results/paper/MANUSCRIPT v0.13.2.md`` from what this
repository holds. The section's own numbers come from another analysis
(``fig345_data.json``, not in this repository), so every number printed here is
this repository's and is listed beside the manuscript's in the build report.

  a  unit-quality metrics, cohort 7                  make_figure_v2.panel_a
  b  spike waveform width, the five recordings       results/paper/data/fig34/<rat>.pkl
  c  every unit's response to peaceful encounters    (scripts/paper/fig34_data.py)
  d  units that increase / decrease, per rat
  e  five example units, chosen for a partner difference that starts at onset
  f  per-cell partner decoding, every rat            results/event_decoding/refined_fdr_opponent.csv

Panel e's units are not the ones Section 2.5 names (rat 4678 unit 237, rat 4679
unit 918, rat 631 units 1140 and 862, rat 5675 unit 599); those separate less
clearly after onset. See ``EXAMPLES`` for how these were chosen.

Not drawn, because the analysis is not in this repository: the held-out test of
the example units, split-half tuning reliability against a time-permutation
null, decoding without the 5% most tuned cells, and the response to other rats'
conflicts.

    python scripts/paper/fig34_data.py        # once, reads the share
    python scripts/paper/make_figure3.py
"""

from __future__ import annotations

import argparse
import functools
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import make_figure_v2 as v2  # noqa: E402  (style, colours and the panels it shares)
from make_figure_v2 import (BLACK, BLUE, DASH, DIV, GREY, NULL, ORANGE, OUT, REPO, SIG,  # noqa: E402
                            SMALL_PT, TICK_PT, VERMILLION, _expect, _letter, _open, _short,
                            _title, plt, sp)
from make_figure import TARGETS, _facts, _wilson, decode_cache, refined_fdr  # noqa: E402

F34 = v2.DATA / "fig34"
RATS = ["rat631", "rat630", "rat4678", "rat4679", "rat5675"]
FIG_H_MM = 170.0
BASELINE = (-2.0, -1.0)        # s; the lab's baseline window (onset stamps can be late)
RESPONSE = (0.0, 1.5)          # s; the manuscript's response window
Z_LIMIT = 2.0
NARROW_MS = 0.4                # trough-to-peak below this = narrow-spiking
# (rat, unit, partner). Chosen for illustration (Misha, 2026-11-30: "better separation after
# event onset"). Every quality cell x partner with >= 10 peaceful encounters was ranked, on
# odd-numbered encounters, by the AUC of the rate change at onset (0-1.5 s minus the -2 to
# -1 s baseline) for that partner against all other partners; candidates needed similar
# baselines for the two groups and a rate >= 1.5x the other partners'. The five were then
# picked by eye from the top of each rat's list. No unit of rat 630 met the criteria.
EXAMPLES = [("rat631", 1170, "rat635"), ("rat631", 1119, "rat635"), ("rat4678", 95, "rat4677"),
            ("rat4679", 761, "rat5678"), ("rat5675", 700, "rat4672")]
AUCS = [0.69, 0.66, 0.73, 0.75, 0.72]     # that AUC on all encounters, printed in the titles


@functools.lru_cache(maxsize=None)
def rat(animal: str) -> dict:
    f = F34 / f"{animal}.pkl"
    if not f.exists():
        raise FileNotFoundError(f"{f} is missing; run scripts/paper/fig34_data.py first")
    return v2._pkl(f)


def _centres(d: dict) -> np.ndarray:
    return d["edges"][:-1] + d["bin_s"] / 2


def _window_rate(C: np.ndarray, cen: np.ndarray, win) -> np.ndarray:
    return C[:, :, (cen > win[0]) & (cen < win[1])].sum(2) / (win[1] - win[0])


def _z(diff: np.ndarray) -> np.ndarray:
    """Mean over encounters of a per-encounter difference, in units of its standard error."""
    se = diff.std(0, ddof=1) / np.sqrt(diff.shape[0])
    return np.divide(diff.mean(0), se, out=np.zeros(diff.shape[1:]), where=se > 0)


@functools.lru_cache(maxsize=None)
def encounter_response(animal: str) -> dict:
    """Each unit's change in rate at peaceful-encounter onset against its own baseline."""
    d = rat(animal)
    cen = _centres(d)
    ec = (d["events"]["type"] == "EC").to_numpy()
    C = d["counts"][ec].astype(np.float32)
    base = _window_rate(C, cen, BASELINE)
    z = _z(_window_rate(C, cen, RESPONSE) - base)
    # time course in 0.25-s bins; sorted on odd encounters, shown on even ones
    step = int(round(0.25 / d["bin_s"]))
    Ct = C.reshape(C.shape[0], C.shape[1], -1, step).sum(3) / 0.25
    t = cen.reshape(-1, step).mean(1)
    odd = np.arange(C.shape[0]) % 2 == 1
    z_sort = _z(_window_rate(C[odd], cen, RESPONSE) - base[odd])
    z_t = _z(Ct[~odd] - base[~odd][:, :, None])
    return {"z": z, "z_sort": z_sort, "z_t": z_t, "t": t, "n_enc": int(ec.sum())}


# --------------------------------------------------------------------------
# b  waveform width
# --------------------------------------------------------------------------
def panel_b(fig, spec) -> None:
    gs = spec.subgridspec(1, 2, width_ratios=[0.8, 1.0], wspace=0.5)
    W, width, cohort7 = [], [], []
    for a in RATS:
        d = rat(a)
        wf = d["waveform"]
        for c in d["cluster_ids"]:
            w = wf["waveform"][c]
            W.append(w / abs(w.min()))
            width.append(wf["width_ms"][c])
            cohort7.append(d["cohort"] == "cohort 7")
    W, width, cohort7 = np.array(W), np.array(width), np.array(cohort7)
    narrow = width < NARROW_MS
    _expect("units with a waveform", int(np.isfinite(width).sum()), 1746)
    _expect("narrow-spiking units, all five rats / cohort 7",
            (int(narrow.sum()), int((narrow & cohort7).sum()), int(cohort7.sum())), (385, 63, 263))
    t_ms = (np.arange(W.shape[1]) - int(np.argmin(W.mean(0)))) / 30.0
    ax = fig.add_subplot(gs[0])
    _open(ax)
    for sel, color, label in ((~narrow, BLACK, "broad"), (narrow, ORANGE, "narrow")):
        m, s = W[sel].mean(0), W[sel].std(0)
        ax.fill_between(t_ms, m - s, m + s, color=color, alpha=0.2, lw=0)
        ax.plot(t_ms, m, color=color, lw=0.9, label=label)
    ax.set_xlim(-0.5, 1.2)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([-1, 0])
    ax.set_xlabel("Time from trough (ms)")
    ax.set_ylabel("Template (norm.)")
    ax.legend(loc="lower right", borderaxespad=0.0, handlelength=0.9, handletextpad=0.4,
              fontsize=SMALL_PT, labelspacing=0.15)

    ax = fig.add_subplot(gs[1])
    _open(ax)
    bins = np.arange(0.1, 0.9001, 1 / 30.0)
    ax.hist([width[narrow], width[~narrow]], bins=bins, stacked=True, color=[ORANGE, NULL])
    ax.axvline(NARROW_MS, color=BLACK, lw=0.8, ls=DASH)
    ax.set_xlim(0.1, 0.9)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Trough to peak (ms)")
    ax.set_ylabel("Units")
    ax.text(0.99, 0.99, f"< {NARROW_MS:g} ms:\n{100 * narrow.mean():.0f}% of units",
            transform=ax.transAxes, ha="right", va="top", fontsize=SMALL_PT, linespacing=1.1)


# --------------------------------------------------------------------------
# c, d  responses to peaceful encounters
# --------------------------------------------------------------------------
def panel_c(fig, spec) -> None:
    gs = spec.subgridspec(1, 2, width_ratios=[1.0, 0.035], wspace=0.04)
    zs = np.concatenate([encounter_response(a)["z_sort"] for a in RATS])
    zt = np.concatenate([encounter_response(a)["z_t"] for a in RATS])
    t = encounter_response(RATS[0])["t"]
    _expect("units", len(zs), 1746)
    order = np.argsort(-zs)
    ax = fig.add_subplot(gs[0])
    im = ax.imshow(zt[order], aspect="auto", cmap=DIV, vmin=-4, vmax=4, interpolation="nearest",
                   extent=(t[0] - 0.125, t[-1] + 0.125, len(zs), 0), rasterized=True)
    ax.axvline(0, color=BLACK, lw=0.5, ls=DASH)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(which="both", top=False, right=False, left=False)
    ax.set_yticks([])
    ax.set_xticks([-2, 0, 2, 4])
    ax.set_xlabel("Time from encounter onset (s)")
    ax.set_ylabel(f"{len(zs):,} units, sorted on\nodd encounters", linespacing=1.05)
    _title(ax, "Rate change from baseline, even encounters")
    cax = fig.add_subplot(gs[1])
    cb = fig.colorbar(im, cax=cax, ticks=[-4, 0, 4])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=1.5, labelsize=SMALL_PT)
    cb.set_label("z", fontsize=TICK_PT, labelpad=1)


def panel_d(fig, spec) -> None:
    ax = fig.add_subplot(spec)
    _open(ax)
    up_all = dn_all = n_all = 0
    for i, a in enumerate(RATS):
        z = encounter_response(a)["z"]
        up, dn = int((z > Z_LIMIT).sum()), int((z < -Z_LIMIT).sum())
        up_all, dn_all, n_all = up_all + up, dn_all + dn, n_all + len(z)
        ax.bar(i - 0.2, 100 * up / len(z), width=0.36, color=VERMILLION, lw=0)
        ax.bar(i + 0.2, 100 * dn / len(z), width=0.36, color=BLUE, lw=0)
    _expect("units increasing / decreasing at encounter onset (%)",
            (round(100 * up_all / n_all, 1), round(100 * dn_all / n_all, 1)), (15.2, 16.5))
    ax.axhline(2.3, color=BLACK, lw=0.5, ls=DASH)
    ax.set_xticks(range(len(RATS)), [_short(a) for a in RATS], fontsize=SMALL_PT + 0.5)
    ax.set_xlabel("Rat")
    ax.set_ylabel("Units (%)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    handles = [Patch(color=VERMILLION, lw=0, label=f"increase, z > {Z_LIMIT:g}"),
               Patch(color=BLUE, lw=0, label=f"decrease, z < −{Z_LIMIT:g}")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0, handlelength=0.9,
              handleheight=0.7, handletextpad=0.4, labelspacing=0.15, fontsize=SMALL_PT)
    ax.text(0.99, 0.985, f"all: {100 * up_all / n_all:.0f}% / {100 * dn_all / n_all:.0f}%\n"
            "dashed: chance", transform=ax.transAxes, ha="right", va="top", fontsize=SMALL_PT,
            linespacing=1.1)


# --------------------------------------------------------------------------
# e  example units
# --------------------------------------------------------------------------
def panel_e(fig, spec) -> None:
    gs = spec.subgridspec(1, len(EXAMPLES), wspace=0.3)
    aucs = []
    for j, (animal, unit, best) in enumerate(EXAMPLES):
        d = rat(animal)
        _expect(f"{animal} unit {unit} is a quality cell", unit in d["spikes"], True)
        s = d["spikes"][unit]
        ev = d["events"][d["events"]["type"] == "EC"]
        t, partner = ev["ts_start_ephys"].to_numpy(float), ev["partner"].to_numpy()
        sel = partner == best
        # rate change at onset, each encounter against its own baseline
        change = v2._resp(s, t, *RESPONSE) - v2._resp(s, t, *BASELINE)
        auc = v2._auc(change[sel], change[~sel])
        aucs.append(round(auc, 2))
        groups = [(f"with {_short(best)}", t[sel], BLUE), ("other partners", t[~sel], GREY)]
        v2._raster_peth(fig, gs[j], s, groups,
                        f"Rat {_short(animal)}, unit {unit}\n"
                        f"{_short(best)} vs others, AUC {auc:.2f}",
                        show_y=(j == 0), show_x=(j == 2))
    _expect("AUC of the rate change at onset, the five examples", aucs, AUCS)


# --------------------------------------------------------------------------
# f  per-cell partner decoding, every rat
# --------------------------------------------------------------------------
def panel_f(fig, spec, expected: dict | None = None) -> None:
    """``expected``: per rat, (significant, tested) to check against; default the poster's
    facts.json (version 1). Figure 3 version 2 passes its own (cohort-9 rescoring, 2026-12-08).
    """
    facts = _facts() if expected is None else None
    fdr = refined_fdr()
    gs = spec.subgridspec(1, 6, wspace=0.55)
    bins = np.arange(0.2, 0.9001, 0.025)
    stats = []
    for k, (animal, session, cohort) in enumerate(TARGETS):
        d = fdr[(fdr.animal_id == animal) & (fdr.session_id == session)].set_index("cluster_id")
        cells = decode_cache(animal, session)["cell_results"]
        bal = np.array([cells[c]["balanced_accuracy"] for c in d.index], float)
        sig = d.significant.to_numpy(bool)
        if expected is None:
            pr = facts["per_rat"][animal]
            want = (pr["n_sig"], pr["n_cells"])
        else:
            want = expected[animal]
        _expect(f"{animal} significant cells / cells tested", (int(sig.sum()), int(sig.size)),
                want)
        ax = fig.add_subplot(gs[k])
        _open(ax)
        ax.hist([bal[sig], bal[~sig]], bins=bins, stacked=True, color=[SIG, NULL])
        ax.axvline(0.5, color=BLACK, lw=0.5, ls=DASH)
        ax.set_xlim(0.2, 0.9)
        ax.set_xticks([0.3, 0.5, 0.7, 0.9])
        _title(ax, f"{_short(animal)} · {cohort}\n{int(sig.sum())}/{sig.size} cells")
        if k == 0:
            ax.set_ylabel("Cells")
        if k == 2:
            ax.set_xlabel("Balanced accuracy, two most frequent partners")
        stats.append((animal, int(sig.sum()), int(sig.size)))
    _expect("cells tested across the five rats", sum(s[2] for s in stats), 1746)
    ax = fig.add_subplot(gs[5])
    _open(ax)
    ax.legend(handles=[Patch(color=SIG, lw=0, label="q < 0.05 (BH within rat)"),
                       Patch(color=NULL, lw=0, label="not significant")],
              loc="lower right", bbox_to_anchor=(1.0, 1.42), ncol=2, borderaxespad=0,
              handlelength=0.9, handleheight=0.7, columnspacing=1.0, handletextpad=0.4)
    for i, (animal, k_sig, n) in enumerate(stats):
        lo, hi = _wilson(k_sig, n)
        ax.plot([100 * lo, 100 * hi], [i, i], color=SIG if k_sig else NULL, lw=1.0)
        ax.scatter(100 * k_sig / n, i, s=10, color=SIG if k_sig else "white",
                   edgecolor=SIG if k_sig else GREY, lw=0.6, zorder=3)
    ax.set_yticks(range(len(stats)), [_short(s[0]) for s in stats], fontsize=SMALL_PT + 0.5)
    ax.set_ylim(len(stats) - 0.5, -0.5)
    ax.set_xlim(-0.8, 22)
    ax.set_xlabel("Cells (%, 95% CI)")
    _title(ax, "Fraction\nsignificant")


PANELS = {"a": v2.panel_a, "b": panel_b, "c": panel_c, "d": panel_d, "e": panel_e, "f": panel_f}


def build() -> plt.Figure:
    figsize = sp.set_nature_style(width="double", height_mm=FIG_H_MM, base_font_pt=TICK_PT)
    plt.rcParams["figure.constrained_layout.use"] = False        # manual grid, as in version 2
    fig = plt.figure(figsize=figsize, layout="none")
    # rows in millimetres: panel, spacer, panel, ...
    rows = [16.5, 16.0, 30.0, 13.5, 41.0, 17.5, 18.5]
    top_mm, bottom_mm = 8.0, 9.0
    assert abs(sum(rows) + top_mm + bottom_mm - FIG_H_MM) < 0.01, sum(rows) + top_mm + bottom_mm
    outer = fig.add_gridspec(len(rows), 1, height_ratios=rows, hspace=0.0, left=0.06, right=0.985,
                             top=1 - top_mm / FIG_H_MM, bottom=bottom_mm / FIG_H_MM)
    r2 = outer[2].subgridspec(1, 3, width_ratios=[1.15, 1.25, 0.6], wspace=0.3)
    specs = {"a": outer[0], "b": r2[0], "c": r2[1], "d": r2[2], "e": outer[4], "f": outer[6]}
    for letter, spec in specs.items():
        _letter(fig, spec, letter, dy_mm=4.5)
        PANELS[letter](fig, spec)
    return fig


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--name", default="fig3_frontal_units")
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

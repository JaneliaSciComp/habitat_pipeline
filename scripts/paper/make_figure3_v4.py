"""Figure 3, version 4: version 3 with the example cells split into partner and group.

Fourth version of manuscript Figure 3 (Misha, 2026-12-02). Version 3
(``make_figure3_v3.py``) and the earlier versions are kept as they were. The only
change is the first row. Version 3's panel a (three partner example cells) becomes two
sections of two cells each:

  a  partner identity: version 3's first and third cells (rat 631 unit 1119, rat 4679
     unit 760), drawn as before (encounters with the rat's two most frequent partners)
  b  housing group: two cells drawn the same way, encounters with own-group partners
     against other-group partners (``GROUP_EXAMPLES``)

Every later panel is version 3's, relettered: b-g there are c-h here
(c d partner per-cell and time course; e f group per-cell and time course; g spatial
control; h partner against group).

Group example choice (``GROUP_EXAMPLES``), by version 2's partner rule: the candidates
were the 46 FDR-significant group cells (rat 631: 23, rat 5675: 23). Each was scored on
the AUC between own and other group of the rate in 0-1.5 s, required to keep its sign on
odd and even encounters and in the first and second half of the session, and ranked on how
close the two groups' rates are before onset (-3 to 0 s). That pool is from the old cohort-9
scoring; on the rescored events (2026-12-08) it is 90 cells (rat 631: 23, rat 4679: 17,
rat 5675: 50) and the choice was not redone. Rat 631's cells are cohort 7 and did not
move. Neither cell shown is significant for partner decoding. All of rat 5675's 23 old-pool
candidates differ by >= 26% between the groups before onset, so, as with rat 630 in panel
a, none is shown. Unit 1107's own-group rate
before onset is ~25% lower than its other-group rate; unit 955's is matched (2%).

What the legend has to add to version 3's notes:

* Panels d and f use 1 s windows centred on each time point (0.25 s step, so adjacent windows
  overlap by 0.75 s), not version 3's 0.5 s. The width was changed on 2026-12-09, after the
  0.5 s results were known (notebook families 36 and 37; the 0.5 s families 34 and 35 stand).
  At 1 s, 3 of 5 rats pass panel d's test (rats 4679, 5675, 4678; q = .005, .015, .017) and
  4 of 5 pass panel f's (all but rat 630; q = .002, .002, .022, .024). A centred window
  reaches 0.5 s either side of its time point, so a mark at 0 s includes 0.5 s before onset;
  panel d's marks at -0.25 and 0 s are of that kind.
* Panel b's encounters are the peaceful encounters (EC) whose partner has a known housing
  group (rat 631: own 164, other 87). The decode of panels e and h counted 165 and 87; the
  example AUC is a description, its q is the decode's.
* Panel b's cells are chosen for illustration, as panel a's are.

    python scripts/paper/fig34_data.py --rats rat631 --refresh   # once: unit 1107's spikes
    python scripts/paper/make_figure3_v4.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import make_figure3_v2 as f3  # noqa: E402
import make_figure3_v3 as v3  # noqa: E402  (every panel below the first row)
import make_figure_v2 as v2  # noqa: E402
import house_style as hs  # noqa: E402
from make_figure_v2 import (OUT, REPO, TICK_PT, _expect, _letter, _short, plt, sp)  # noqa: E402
from make_figure import refined_fdr  # noqa: E402
from make_figure3 import RESPONSE, rat  # noqa: E402
from analysis.event_decoding.plot_all_sessions_accuracy import GROUPS  # noqa: E402

FIG_W_MM, FIG_H_MM = v3.FIG_W_MM, v3.FIG_H_MM
SECTION_GAP_MM = 12.0             # between the partner and the group section of row 1
OWN, OTHER = hs.INGROUP, hs.OUTGROUP   # blue / vermillion, as Yuxin's fig2fghi and fig2lm

# (rat, unit), version 3's first and third partner cells
PARTNER_EXAMPLES = [("rat631", 1119), ("rat4679", 760)]
# rat 4679 unit 760 was 0.87 on the old cohort-9 scoring; 0.73 on the rescored events (2026-12-08),
# still FDR-significant (q = .010). Kept, not re-picked.
PARTNER_AUC = [0.67, 0.73]        # preferred partner against the other, rate in 0-1.5 s
# (rat, unit), group cells; see the module docstring for how they were chosen
GROUP_EXAMPLES = [("rat631", 955), ("rat631", 1107)]
GROUP_AUC = [0.67, 0.71]          # preferred group against the other, rate in 0-1.5 s
COHORT = {"rat631": "cohort7", "rat630": "cohort7", "rat4678": "cohort9",
          "rat4679": "cohort9", "rat5675": "cohort9"}


def _group_encounters(animal: str):
    """Onsets of the rat's peaceful encounters and whether each partner is in its own group."""
    d = rat(animal)
    groups = GROUPS[COHORT[animal]]
    ev = d["events"][d["events"]["type"] == "EC"]
    known = ev["partner"].map(lambda p: p in groups).to_numpy(bool)
    ev = ev[known]
    own = (ev["partner"].map(groups) == groups[animal]).to_numpy(bool)
    return ev["ts_start_ephys"].to_numpy(float), own


def _section_xlabel(fig, axes, text: str) -> None:
    """One x label centred under a section's PETH axes."""
    x0 = min(a.get_position().x0 for a in axes)
    x1 = max(a.get_position().x1 for a in axes)
    y0 = min(a.get_position().y0 for a in axes)
    h = fig.get_size_inches()[1]
    fig.text((x0 + x1) / 2, y0 - sp.mm_to_in(4.0) / h, text, ha="center", va="top",
             fontsize=plt.rcParams["axes.labelsize"])


def _white_keys(axes) -> None:
    """The keys reach the onset line in these narrow panels; give them a white ground."""
    for ax in axes:
        leg = ax.get_legend()
        if leg is not None:
            leg.set_frame_on(True)
            leg.get_frame().set(facecolor="white", edgecolor="none", alpha=0.9)


def panel_partner_examples(fig, spec) -> None:
    gs = spec.subgridspec(1, len(PARTNER_EXAMPLES), wspace=0.3)
    fdr = refined_fdr()
    before, aucs = len(fig.axes), []
    for j, (animal, unit) in enumerate(PARTNER_EXAMPLES):
        d = rat(animal)
        row = fdr[(fdr.animal_id == animal) & (fdr.cluster_id == unit)].iloc[0]
        _expect(f"{animal} unit {unit} partner FDR-significant", bool(row.significant), True)
        s = d["spikes"][unit]
        top, t, partner = f3._top2(animal)
        resp = v2._resp(s, t, *RESPONSE)
        auc = v2._auc(resp[partner == top[0]], resp[partner == top[1]])
        auc = max(auc, 1 - auc)
        aucs.append(round(auc, 2))
        groups = [(f"with {_short(p)}", t[partner == p], c)
                  for p, c in zip(top, (f3.FIRST, f3.SECOND))]
        v2._raster_peth(fig, gs[j], s, groups,
                        f"Rat {_short(animal)}, unit {unit}\nAUC {auc:.2f}, q = {row.q_value:.3f}",
                        show_y=(j == 0), show_x=False)
    _expect("partner examples: AUC, rate in 0-1.5 s", aucs, PARTNER_AUC)
    axes = fig.axes[before:]
    _white_keys(axes)
    _section_xlabel(fig, axes[1::2], "Time from encounter onset (s)")


def panel_group_examples(fig, spec) -> None:
    gs = spec.subgridspec(1, len(GROUP_EXAMPLES), wspace=0.3)
    grp = f3.group_cells()
    part = v3.partner_cells()
    before, aucs = len(fig.axes), []
    for j, (animal, unit) in enumerate(GROUP_EXAMPLES):
        g = grp[animal]
        i = g["cluster_ids"].index(unit)
        _expect(f"{animal} unit {unit} group FDR-significant", bool(g["significant"][i]), True)
        p = part[animal]
        _expect(f"{animal} unit {unit} not partner-significant",
                bool(p["significant"][p["cluster_ids"].index(unit)]), False)
        d = rat(animal)
        _expect(f"{animal} unit {unit} has cached spikes", unit in d["spikes"], True)
        s = d["spikes"][unit]
        t, own = _group_encounters(animal)
        resp = v2._resp(s, t, *RESPONSE)
        auc = v2._auc(resp[own], resp[~own])
        auc = max(auc, 1 - auc)
        aucs.append(round(auc, 2))
        groups = [("Ingroup", t[own], OWN), ("Outgroup", t[~own], OTHER)]
        v2._raster_peth(fig, gs[j], s, groups,
                        f"Rat {_short(animal)}, unit {unit}\nAUC {auc:.2f}, q = {g['q_value'][i]:.3f}",
                        show_y=(j == 0), show_x=False)
    _expect("group examples: AUC, rate in 0-1.5 s", aucs, GROUP_AUC)
    _expect("rat631 group encounters (own, other)",
            tuple(int(x) for x in np.bincount(~_group_encounters("rat631")[1], minlength=2)),
            (164, 87))
    axes = fig.axes[before:]
    _white_keys(axes)
    _section_xlabel(fig, axes[1::2], "Time from encounter onset (s)")


# Panels d and f: 1 s windows (still centred, 0.25 s step), notebook families 36 and 37
# (Misha, 2026-12-09). Versions 2 and 3 keep the declared 0.5 s windows (families 34 and 35).
# The width was changed after every 0.5 s result was known; the max-statistic over windows
# does not cover that choice, and the legend has to say so.
WIN_TAG = "_win1000ms"


def panel_partner_time(fig, spec) -> None:
    v3._one_time_course(fig, spec, "rat4679", f"time{WIN_TAG}", f"family_time{WIN_TAG}",
                        "time_resolved", "Rat 4679 · partners, {counts}", marked=9,
                        q_expected=0.005, labels={"observed": (-3.05, 71.5), "null": (0.25, 37.0)},
                        passing_expected=["rat4678", "rat4679", "rat5675"])


def panel_group_time(fig, spec) -> None:
    v3._one_time_course(fig, spec, "rat631", f"grouptime{WIN_TAG}", f"family_grouptime{WIN_TAG}",
                        "group_time_resolved", "Rat 631 · own {own} v other {other}", marked=9,
                        q_expected=0.002, labels=None,
                        passing_expected=["rat4678", "rat4679", "rat5675", "rat631"])


SECTION_TITLE = {"a": "Individual identity", "b": "Group identity"}

# version 3's wording -> the house style (house_style.py); every key must be found
RELABEL = {
    "q < 0.05\n(BH within rat)": "FDR < 0.05\n(within rat)",
    "not significant": "n.s.",
    "Fraction\nsignificant": "Significant cells",
    "Balanced accuracy, own v other group": "Balanced accuracy, ingroup v outgroup",
    "Rat 631 · own 164 v other 87": "Rat 631 · ingroup 164 v outgroup 87",
    "block-shuffle null (95%)": "Block-shuffle null (95%)",
    "filled: p < .05; bar: null 95%": "Filled, p < 0.05; bar, null 95%",
    "matched: 5 pairs,\nnot tested": "Matched, 5 pairs,\nnot tested",
    "Position at onset\n(open: not matched)": "Position at onset\n(open, not matched)",
    "q < 0.05 for": "FDR < 0.05 for",
    "3 of 5 rats pass; q = .005": "3/5 rats, FDR q = 0.005",     # panel d (family 36)
    "4 of 5 rats pass; q = .002": "4/5 rats, FDR q = 0.002",     # panel f (family 37)
}

PANELS = {"a": panel_partner_examples, "b": panel_group_examples,
          "c": v3.panel_partner_cells, "d": panel_partner_time,
          "e": v3.panel_group_cells, "f": panel_group_time,
          "g": v3.panel_spatial, "h": v3.panel_partner_v_group}


def build() -> plt.Figure:
    figsize = sp.set_nature_style(width=FIG_W_MM, height_mm=FIG_H_MM, base_font_pt=TICK_PT)
    plt.rcParams["figure.constrained_layout.use"] = False
    fig = plt.figure(figsize=figsize, layout="none")
    # as version 3, but 2 mm of the spacer under row 1 moved to the top for the section titles
    rows = [28.5, 13.0, 25.0, 14.0, 25.0, 14.5, 31.0]
    top_mm, bottom_mm = 10.0, 9.0
    assert abs(sum(rows) + top_mm + bottom_mm - FIG_H_MM) < 0.01
    outer = fig.add_gridspec(len(rows), 1, height_ratios=rows, hspace=0.0,
                             left=v3.LEFT_MARGIN_MM / FIG_W_MM,
                             right=1 - v3.RIGHT_MARGIN_MM / FIG_W_MM,
                             top=1 - top_mm / FIG_H_MM, bottom=bottom_mm / FIG_H_MM)
    inner_w = FIG_W_MM - v3.LEFT_MARGIN_MM - v3.RIGHT_MARGIN_MM
    half = (inner_w - SECTION_GAP_MM) / 2
    r0 = outer[0].subgridspec(1, 3, width_ratios=[half, SECTION_GAP_MM, half], wspace=0.0)
    cols = dict(width_ratios=[v3.LEFT_COL_MM, v3.GAP_MM, v3.RIGHT_COL_MM], wspace=0.0)
    r2, r4, r6 = (outer[i].subgridspec(1, 3, **cols) for i in (2, 4, 6))
    specs = {"a": r0[0], "b": r0[2], "c": r2[0], "d": r2[2], "e": r4[0], "f": r4[2],
             "g": r6[0], "h": r6[2]}
    w, h = fig.get_size_inches()
    for letter, spec in specs.items():
        dy = 7.0 if letter in SECTION_TITLE else 4.5
        _letter(fig, spec, letter, dy_mm=dy)
        if letter in SECTION_TITLE:
            box = spec.get_position(fig)
            fig.text(box.x0 - sp.mm_to_in(4.5) / w, box.y1 + sp.mm_to_in(dy) / h,
                     SECTION_TITLE[letter], fontsize=TICK_PT + 1, fontweight="bold",
                     ha="left", va="bottom")
        PANELS[letter](fig, spec)
    print("house style:", hs.harmonise(fig, RELABEL))
    # panel g's partner keys sat beside a 6-pt title; the 7-pt one needs them further right,
    # and only panel letters are bold in the house style
    keys = [t for ax in fig.axes for t in ax.texts
            if t.get_text().startswith("With ") and hasattr(t, "xyann")]
    _expect("panel g: partner keys found", len(keys), 4)
    for t in keys:
        t.set_fontweight("regular")
        t.xyann = (t.xyann[0] + 8, t.xyann[1])
    heads = [t for ax in fig.axes for t in ax.texts
             if t.get_fontweight() == "bold" and len(t.get_text()) > 1]
    _expect("bold texts left (panel g's rat headers)", sorted(t.get_text() for t in heads),
            ["Rat 630", "Rat 631"])
    for t in heads:
        t.set_fontweight("regular")
    return fig


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--name", default="fig3_v4_identity_group")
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

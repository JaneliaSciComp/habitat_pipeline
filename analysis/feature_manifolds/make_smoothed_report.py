#!/usr/bin/env python3
"""A full version of the feature-manifold report computed on Gaussian-smoothed counts.

For each declared width (``run_feature_manifolds.SMOOTH_SIGMAS_S``) this writes
``results/feature_manifolds/smooth_<ms>ms/REPORT.md``, with every number taken from that
width's CSVs (families 29/30 or 31/32). Scope, Methods and the follow-ups are taken from the
primary ``REPORT.md``, because the design, folds and nulls are identical; only the
neural-signal description changes. The primary report stays the main result.

    python -m analysis.feature_manifolds.make_smoothed_report            # both widths
    python -m analysis.feature_manifolds.make_report_pdf --smooth-s 0.5  # then the PDF
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.feature_manifolds import run_feature_manifolds as rfm  # noqa: E402
from analysis.feature_manifolds.plot_feature_manifolds import LABEL  # noqa: E402

ALPHA = rfm.ALPHA
RATS = list(rfm.RATS)
SHORT = {r: r.removeprefix("rat") for r in RATS}
COHORT9 = [r for r in RATS if r not in rfm.COHORT7]
GROUP_ORDER = ["movement", "posture", "space", "proximity", "bearing", "identity_nearest", "events",
               "identity_event", "state"]


# ---------------------------------------------------------------------------
# formatting

def f2(v):
    return f"{v:.2f}"


def f3(v):
    return f"{v:.3f}"


def fr(a, b, f=f2):
    return f"{f(a)}–{f(b)}"


def qfmt(q):
    s = f"{q:.3f}" if q < 0.06 else f"{q:.2f}"
    return s.lstrip("0") if s.startswith("0") else s


def lab(g):
    return LABEL.get(g, g)


def rng(series, f=f2):
    s = pd.Series(series).dropna()
    return fr(s.min(), s.max(), f)


def rats_list(rs):
    rs = [SHORT[r] for r in rs]
    return "none" if not rs else rs[0] if len(rs) == 1 else ", ".join(rs[:-1]) + " and " + rs[-1]


# ---------------------------------------------------------------------------
# data

def load(smooth_s):
    d = rfm.out_dir(smooth_s)
    t = {k: pd.read_csv(d / f"{k}.csv") for k in
         ("encoding", "overlap", "sharing", "specialisation", "ceilings", "units", "multiplicity")}
    t["overlap"]["mv"] = (t["overlap"].a == "movement") | (t["overlap"].b == "movement")
    t["overlap"]["sig"] = t["overlap"].q_family < ALPHA
    t["sharing"]["sig"] = t["sharing"].q_family < ALPHA
    t["units"]["joint"] = t["units"].r2_full - t["units"].r2_nuisance
    return t


def headline(t):
    """The handful of numbers the comparison table shows, for one run."""
    o, s, sp, e, u = t["overlap"], t["sharing"], t["specialisation"], t["encoding"], t["units"]
    jm = u.groupby("rat").joint.mean()
    by = o.groupby("rat")
    below = sp[(sp.q_family < ALPHA) & (sp.specialisation < sp.null_mean)].rat.tolist()
    above = sp[(sp.q_family < ALPHA) & (sp.specialisation > sp.null_mean)].rat.tolist()
    return {
        "enc_pass": int((e.q_family < ALPHA).sum()), "enc_n": len(e),
        "enc_pass_keys": set(e[e.q_family < ALPHA].key),
        "joint": fr(jm.min(), jm.max(), f3),
        "aligned": int((o.sig & (o.alignment > o.null_mean)).sum()),
        "orth": int((o.sig & (o.alignment < o.null_mean)).sum()), "n_pairs": len(o),
        "mv_sig": int((o.sig & o.mv).sum()), "mv_n": int(o.mv.sum()),
        "other_sig": int((o.sig & ~o.mv).sum()), "other_n": int((~o.mv).sum()),
        "align_med": rng(by.alignment.median(), f3), "null_med": rng(by.null_mean.median(), f3),
        "ratio_med": rng((o.alignment / o.null_mean).groupby(o.rat).median(), lambda v: f"{v:.1f}"),
        "share_sig": int(s.sig.sum()), "share_pos": int((s.sig & (s.rho > 0)).sum()),
        "share_neg": int((s.sig & (s.rho < 0)).sum()),
        "spec_below": below, "spec_above": above,
    }


# ---------------------------------------------------------------------------
# sections

def sec_header(sm, t, h, h0):
    ms = int(round(sm * 1000))
    fe, fg = (29, 30) if sm == 0.25 else (31, 32)
    it = "187–196" if sm == 0.25 else "197–206"
    other = [x for x in rfm.SMOOTH_SIGMAS_S if x != sm][0]
    return f"""# Feature manifolds on smoothed counts (σ = {sm:g} s): subpopulations and subspace overlap (merge day, five rats)

2026-12-08. **This is a sensitivity version.** The main result is the unsmoothed report, `results/feature_manifolds/REPORT.md`.
- **The one difference:** the 0.2 s spike counts are smoothed with a symmetric Gaussian, σ = {sm:g} s ({sm / rfm.DT:g} bins), before the sqrt and z-score. Design, test keys, seeds, folds, penalties and nulls are the primary run's.
- **Why:** smoothing was proposed after the primary results (decision 2026-12-08). The two widths, {min(rfm.SMOOTH_SIGMAS_S):g} s and {max(rfm.SMOOTH_SIGMAS_S):g} s, were declared as their own families before any smoothed result was computed. The σ = {other:g} s version is in `smooth_{int(round(other * 1000))}ms/REPORT.md`.
- **Code:** `analysis/feature_manifolds/` (`run_feature_manifolds.py --smooth-s {sm:g}`, `make_smoothed_report.py`); `tests/test_feature_manifolds.py` (16 tests).
- **Notebook:**
  - family {fe}, encoding: {h['enc_n']} tests, clean;
  - family {fg}, geometry: {len(t['overlap']) + len(t['sharing']) + len(t['specialisation'])} tests, clean;
  - iterations {it}.
- **Outputs:** `results/feature_manifolds/smooth_{ms}ms/` (CSVs, Figures 1–4); Figure 5 is in the parent directory.

"""


def sec_answer(sm, t, h, h0):
    e, o, s, sp, c = t["encoding"], t["overlap"], t["sharing"], t["specialisation"], t["ceilings"]
    fails = e[e.q_family >= ALPHA]
    same = h["enc_pass_keys"] == h0["enc_pass_keys"]
    ie = e[e.group == "identity_event"]
    ie_pass = ie[ie.q_family < ALPHA]
    idn = e[e.group == "identity_nearest"]
    mvc = c[c.group == "movement"].ceiling
    mo = o[o.mv]
    nm = o[~o.mv]
    ev = o[((o.a == "events") & (o.b == "identity_event")) | ((o.b == "events") & (o.a == "identity_event"))]
    evs = s[((s.a == "events") & (s.b == "identity_event")) | ((s.b == "events") & (s.a == "identity_event"))]
    neg = s[s.sig & (s.rho < 0)]
    present = lambda g: [SHORT[r] for r in RATS if ((e.rat == r) & (e.group == g)).any()]  # noqa: E731
    passes_all = [g for g in GROUP_ORDER if (e.group == g).any()
                  and (e[e.group == g].q_family < ALPHA).all()]
    lines = ["## Answer", "",
             "1. **The features are encoded, but by overlapping, mixed populations, not by separate subpopulations.**",
             f"   - Encoded in every rat where the feature exists: {', '.join(lab(g) for g in passes_all)}. "
             f"{h['enc_pass']} of {h['enc_n']} encoding tests pass"
             + (", the same tests as without smoothing." if same else "; the set differs from the unsmoothed run (see Comparison)."),
             f"   - **Identity has almost none.** Nearest-partner identity: q "
             + ", ".join(f"{qfmt(q)} ({SHORT[r]})" for r, q in idn[["rat", "q_family"]].values)
             + f". Event-opponent identity passes in {rats_list(ie_pass.rat.tolist())}"
             + (f", and its mean unique R² there is {', '.join(f'{v:+.4f}' for v in ie_pass.mean_delta_r2)}."
                if len(ie_pass) else "."),
             "   - **No specialised subpopulations:**",
             f"     - The specialisation index is below its null in {rats_list(h['spec_below'])} "
             f"and above it in {rats_list(h['spec_above'])}; the other rats sit inside it.",
             f"     - Where unit sharing is significant ({h['share_sig']} of {len(s)} pairs), "
             f"{h['share_pos']} are positive: the same units encode both features."
             + (f" The negative ones: " + "; ".join(f"{SHORT[r]} {lab(a)} × {lab(b)} (ρ {v:+.2f})"
                                                     for r, a, b, v in neg[["rat", "a", "b", "rho"]].values) + "."
                if len(neg) else " None is negative."),
             "2. **No two feature subspaces are orthogonal beyond chance. Many overlap more than chance, but only a little in absolute terms.**",
             f"   - **{h['orth']} of {h['n_pairs']}** pairs are more orthogonal than random subspaces drawn from the "
             f"activity covariance; {h['aligned']} of {h['n_pairs']} are more aligned (q < .05).",
             f"   - The cross-half alignment index is {rng(o.alignment)} (0 = orthogonal, 1 = identical). "
             f"Ceiling-normalised, its median is {f2(o[o.rat.isin(COHORT9)].normalised.median())} in cohort 9 and "
             f"{rng(o[o.rat.isin(rfm.COHORT7)].groupby('rat').normalised.median())} in cohort 7.",
             f"   - The smallest principal angles have per-rat medians of "
             f"{rng(o.groupby('rat').min_angle_deg.median(), lambda v: f'{v:.0f}')}°.",
             "3. **Movement occupies the most distinct and most reliable subspace.**",
             f"   - Its split-half ceiling is {rng(mvc)}, the highest of any group.",
             f"   - Its alignment with every other group is {rng(mo.alignment)} (normalised {rng(mo.normalised)}); "
             f"only {int(mo.sig.sum())} of its {len(mo)} pairs are distinguishable from chance alignment.",
             f"   - The other features share a subspace more strongly: {int(nm.sig.sum())} of {len(nm)} "
             f"non-movement pairs are aligned beyond chance, with a median normalised alignment of "
             f"{f2(nm.normalised.median())}.",
             f"   - Social events with event identity: normalised alignment {rng(ev.normalised)}, and in "
             f"{int(evs.sig.sum())} of {len(evs)} rats the same units encode both (partly by construction: both are "
             "locked to the same events).",
             "", "**Against the unsmoothed run:** see *Comparison with the unsmoothed run* below.", ""]
    return "\n".join(lines) + "\n"


def sec_results(sm, t, h, h0):
    e, o, s, sp, c, u, m = (t[k] for k in ("encoding", "overlap", "sharing", "specialisation", "ceilings",
                                           "units", "multiplicity"))
    tag = (29, 30) if sm == 0.25 else (31, 32)
    out = [f"## Results", "", f"### Unique encoding (family {tag[0]}; Figure 1)", "",
           "| group | " + " | ".join(SHORT[r] for r in RATS) + " |", "|---" * (len(RATS) + 1) + "|"]
    for g in GROUP_ORDER:
        if not (e.group == g).any():
            continue
        cells = []
        for r in RATS:
            row = e[(e.rat == r) & (e.group == g)]
            if row.empty:
                cells.append("—")
                continue
            row = row.iloc[0]
            pct = f"{100 * row.frac_units_p05:.0f} %"
            cells.append(f"✔ {pct}" if row.q_family < ALPHA else f"q {qfmt(row.q_family)}, {pct}")
        out.append(f"| {lab(g)} | " + " | ".join(cells) + " |")
    mr = lambda g, rats=RATS: e[(e.group == g) & e.rat.isin(rats)].mean_delta_r2  # noqa: E731
    jm = u.groupby("rat", sort=False).joint
    du = [col for col in u.columns if col.startswith("dr2_")]
    summed = u[du].sum(1, skipna=True).groupby(u.rat).mean()
    out += ["",
            "- ✔ means q_family < .05. Percentages are the units whose own shift p < .05 (5 % expected by chance).",
            f"- **{h['enc_pass']} of {h['enc_n']} tests pass.**",
            "- **Mean unique R² per unit:**",
            f"  - movement: {rng(mr('movement', COHORT9), f3)} in cohort 9, {rng(mr('movement', list(rfm.COHORT7)), f3)} in cohort 7;",
            f"  - space: {rng(mr('space'), f3)};",
            f"  - state: {rng(mr('state'), lambda v: f'{v:.4f}')};",
            f"  - social events: {rng(mr('events'), lambda v: f'{v:.4f}')}.",
            "- **All features jointly** (cross-validated R² of the full model minus the time-in-session nuisance model; descriptive, no null):",
            "  - mean per unit: " + ", ".join(f"{SHORT[r]} {v:.3f}" for r, v in jm.mean().items())
            + f" (medians {rng(jm.median(), f3)});",
            f"  - the top 10 % of units reach {rng(jm.quantile(0.9), f2)};",
            f"  - it is positive in {rng(100 * jm.apply(lambda v: (v > 0).mean()), lambda v: f'{v:.0f}')} % of units;",
            f"  - the summed unique R² of the groups is {rng(100 * summed / jm.mean(), lambda v: f'{v:.0f}')} % of the joint value; "
            "the rest is shared between groups and credited to none of them.",
            "", f"### Subspace overlap (family {tag[1]}; Figure 2)", "",
            "| rat | pairs | aligned > chance | orthogonal < chance | alignment (range, median) | normalised median | smallest angle median |",
            "|---|---|---|---|---|---|---|"]
    for r in RATS:
        x = o[o.rat == r]
        out.append(f"| {SHORT[r]} | {len(x)} | {int((x.sig & (x.alignment > x.null_mean)).sum())} | "
                   f"{int((x.sig & (x.alignment < x.null_mean)).sum())} | {rng(x.alignment)}, {f2(x.alignment.median())} | "
                   f"{f2(x.normalised.median())} | {x.min_angle_deg.median():.0f}° |")
    cg = c.groupby("group")
    ie_c = c[c.group == "identity_event"]
    over1 = o[o.normalised > 1]
    out += ["", "**Ceilings (each group with itself across halves):** "
            + ", ".join(f"{lab(g)} {rng(cg.get_group(g).ceiling)}" for g in GROUP_ORDER if g in cg.groups) + ".",
            f"Identity (event)'s ceiling null is {rng(ie_c.ceiling_null_mean)}."
            + (" Normalised alignment exceeds 1 for " + "; ".join(
                f"{SHORT[r]} {lab(a)} × {lab(b)} ({v:.2f})" for r, a, b, v in over1[["rat", "a", "b", "normalised"]].values)
               + ", a sign of the weak groups' imprecise ceilings." if len(over1) else ""),
            "", f"### Unit sharing and specialisation (family {tag[1]}; Figure 3)", ""]
    big = s.loc[s.rho.abs().idxmax()]
    pos = s[s.sig & (s.rho > 0)]
    rec = pos.assign(pair=pos.a.map(lab) + " × " + pos.b.map(lab)).groupby("pair").rat.apply(list)
    rec = rec[rec.apply(len) >= 2]
    out += ["- **Sharing:**",
            f"  - {h['share_sig']} of {len(s)} pairs are significant: {h['share_pos']} positive, {h['share_neg']} negative.",
            f"  - |ρ| has a median of {f2(s.rho.abs().median())} and a maximum of {f2(abs(big.rho))} "
            f"({SHORT[big.rat]}: {lab(big.a)} × {lab(big.b)}).",
            "  - Significant positive pairs in ≥ 2 rats: "
            + ("; ".join(f"{p} ({', '.join(SHORT[r] for r in rs)})" for p, rs in rec.items()) if len(rec) else "none") + ".",
            "- **Specialisation (index, null 95 %):**"]
    for r in sp.itertuples():
        mark = " (q < .05)" if r.q_family < ALPHA else ""
        out.append(f"  - {SHORT[r.rat]}: {f2(r.specialisation)} ({f2(r.null_lo)}–{f2(r.null_hi)}){mark};")
    out[-1] = out[-1].rstrip(";") + "."
    k = [int(col[4:]) for col in m.columns if col.startswith("obs_")]
    obs = m[[f"obs_{i}" for i in k]].fillna(0).to_numpy(float)
    exp = m[[f"exp_{i}" for i in k]].fillna(0).to_numpy(float)
    frac = np.abs(obs - exp).sum(1) / obs.sum(1)
    worst = m.rat.iloc[int(frac.argmax())]
    dev = float(frac.max())
    out += [f"- **Multiplicity** (Figure 4, descriptive): the number of groups each unit encodes stays close to "
            f"independence: summed over k, |observed − expected| is at most {100 * dev:.0f} % of a rat's units ({SHORT[worst]}).", ""]
    return "\n".join(out) + "\n"


def sec_comparison(sm, t, t0, h, h0, hother, other):
    rows = [("encoding tests passing (of {n})".format(n=h0["enc_n"]), "enc_pass"),
            ("joint R² of all features, mean per unit", "joint"),
            ("overlap pairs aligned beyond chance (of {n})".format(n=h0["n_pairs"]), "aligned"),
            ("… movement pairs (of {n})".format(n=h0["mv_n"]), "mv_sig"),
            ("… other pairs (of {n})".format(n=h0["other_n"]), "other_sig"),
            ("pairs more orthogonal than chance", "orth"),
            ("median alignment, per rat", "align_med"),
            ("median null-mean alignment, per rat", "null_med"),
            ("median alignment / null mean, per rat", "ratio_med"),
            ("unit-sharing pairs significant (of {n})".format(n=h0["n_pairs"]), "share"),
            ("specialisation below null", "spec_below")]
    cols = [("unsmoothed", h0), (f"**σ {sm:g} s (this report)**", h), (f"σ {other:g} s", hother)]

    def cell(hh, key):
        if key == "share":
            return f"{hh['share_sig']} ({hh['share_pos']} +, {hh['share_neg']} −)"
        if key == "spec_below":
            return rats_list(hh[key])
        return str(hh[key])

    out = ["## Comparison with the unsmoothed run (Figure 5)", "",
           "| | " + " | ".join(c for c, _ in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, key in rows:
        out.append(f"| {name} | " + " | ".join(cell(hh, key) for _, hh in cols) + " |")
    lost = sorted(h0["enc_pass_keys"] - h["enc_pass_keys"])
    gained = sorted(h["enc_pass_keys"] - h0["enc_pass_keys"])
    c0 = t0["ceilings"].set_index(["rat", "group"]).ceiling
    dc = (t["ceilings"].set_index(["rat", "group"]).ceiling - c0).dropna()
    big = dc.abs().idxmax()
    lost_mv, lost_ot = h0["mv_sig"] - h["mv_sig"], h0["other_sig"] - h["other_sig"]
    out += ["", "Ranges are across rats.",
            "- **Encoding:** " + ("the same tests pass as without smoothing." if not lost and not gained else
                                  f"lost {', '.join(lost) or 'none'}; gained {', '.join(gained) or 'none'}.")
            + " R² rises because smoothing removes spiking noise the features could never predict, not because more is encoded.",
            f"- **Ceilings** change by at most {abs(dc[big]):.2f} ({SHORT[big[0]]} {lab(big[1])}), so the weak groups' "
            "subspaces are no sharper.",
            "- **Overlap:** the observed alignment barely changes while the covariance null rises. Smoothing concentrates "
            "activity in fewer slow dimensions, so random subspaces already overlap any group more. "
            f"Significant pairs fall {h0['aligned']} → {h['aligned']}: movement pairs {h0['mv_sig']} → {h['mv_sig']} "
            f"of {h0['mv_n']} ({100 * lost_mv / max(h0['mv_sig'], 1):.0f} % lost), the others {h0['other_sig']} → "
            f"{h['other_sig']} of {h0['other_n']} ({100 * lost_ot / max(h0['other_sig'], 1):.0f} % lost). "
            f"{h['orth']} pairs are more orthogonal than chance.",
            "- **Subpopulations:** specialisation is "
            + ("never above its null" if not h["spec_above"] else f"above its null in {rats_list(h['spec_above'])}")
            + f"; it is below it in {rats_list(h['spec_below'])} here and in {rats_list(h0['spec_below'])} without smoothing.",
            ""]
    return "\n".join(out) + "\n"


def sec_caveats(sm, t, h, h0):
    c = t["ceilings"]
    ie = c[c.group == "identity_event"].ceiling
    return f"""## Caveats

1. **Smoothing was chosen after the primary results were seen.** The widths were declared, as separate families, before any smoothed result existed, but the decision to look at smoothing at all was not pre-planned. The unsmoothed report is the main result; this one is a sensitivity check.
2. **Smoothing raises the chance level of the overlap test.** It concentrates population activity in slow shared fluctuations, which random subspaces drawn from the activity covariance then also capture. A smaller margin over chance here therefore does not mean the feature subspaces moved apart.
3. **A common modulation axis could create the above-chance alignment.** Smoothing emphasises exactly such slow shared signals. This analysis cannot separate "a shared social–spatial code" from "a shared gain axis" (follow-up 1).
4. **Weak groups have unreliable subspaces.** Event identity (ceiling {rng(ie)}), partner distance and nearest identity have low ceilings, so their alignments are attenuated and their normalised alignments imprecise. The covariance null guards the test, not the precision.
5. **Events and event identity share construction.** Both are locked to the same onsets, so some of their alignment and unit sharing is expected.
6. **Unique variance is conservative.** Correlated groups lose their shared variance; a group can be encoded yet show little *unique* variance.
7. **Cohort-7 positions are in pixels**, which affects only the basis placement.
8. **One day per rat.**

"""


def sections_from_primary():
    md = (rfm.OUT / "REPORT.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^(?=## )", md)
    return {p.splitlines()[0][3:].strip(): p for p in parts if p.startswith("## ")}


def build(sm: float) -> Path:
    prim = sections_from_primary()
    t, t0 = load(sm), load(0.0)
    other = [x for x in rfm.SMOOTH_SIGMAS_S if x != sm][0]
    h, h0, hother = headline(t), headline(t0), headline(load(other))
    scope = prim["Scope"].replace(
        "- **Neural signal:** sqrt spike count per 0.2 s, z-scored per unit.",
        f"- **Neural signal:** spike count per 0.2 s, smoothed with a Gaussian of σ = {sm:g} s (truncated at 4σ, "
        "normalised at the recording ends, over the whole grid before invalid bins are dropped), then sqrt and "
        "z-scored per unit. Firing-rate strata come from the raw counts.")
    methods = prim["Methods"].replace("(family 27)", f"(family {29 if sm == 0.25 else 31})").replace(
        "(family 28)", f"(family {30 if sm == 0.25 else 32})")
    follow = prim["Suggested follow-ups"]
    md = (sec_header(sm, t, h, h0) + scope + sec_answer(sm, t, h, h0) + methods + sec_results(sm, t, h, h0)
          + sec_comparison(sm, t, t0, h, h0, hother, other) + sec_caveats(sm, t, h, h0) + follow)
    path = rfm.out_dir(sm) / "REPORT.md"
    path.write_text(md, encoding="utf-8")
    print(f"  wrote {path}")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smooth-s", type=float, nargs="*", default=list(rfm.SMOOTH_SIGMAS_S))
    for sm in ap.parse_args(argv).smooth_s:
        build(sm)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""How the number of FDR-significant cells depends on sample size: top-2 opponents, meet-and-greet.

    python scripts/meet_and_greet/run_sample_size_top2.py              # run (resumes) + plot
    python scripts/meet_and_greet/run_sample_size_top2.py --plot_only

Request (Misha, 2026-12-03): for the top-2 opponents, the two with the most SN+EC events over
both visits, measure how the fraction of significant cells changes with sample size. Use 5
sample sizes, each built from random subsamples. The top 2 are rat5678 (54) and rat5675 (33).

Each subsample draws ``n`` events per opponent at random, without replacement
(``identity_power.subsample``). Classes are balanced, so ``n`` is the whole size axis.
``N_PER_CLASS`` = 10, 15, 20, 25, 30, which goes up to the 33 events rat5675 has. Each size is
drawn ``N_REPEATS`` times.

Every subsample then gets the per-cell decode of ``run_pairwise_topk.decode_pair``, unchanged:
- the event_decoding scheme on quality cells;
- balanced accuracy, 20000 label shuffles, add-one p;
- BH across the 550 cells within that subsample;
- the exact closed-form LDA, checked against sklearn on every cell.

The full data (54 v 33) is drawn as a reference point; it is the same decode as in
``fig_pairwise_top5``. This is a descriptive sample-size curve, not a hypothesis test, so
nothing is logged to the lab notebook.

The free shuffle is time-confounded here as well, because each opponent fills its own two
15-min blocks. The curve shows how detectable that difference is at each n, whatever its source.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "scripts" / "meet_and_greet"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_pairwise_topk as P  # noqa: E402

from analysis._paths import results_dir  # noqa: E402

OUT = results_dir("meet_and_greet")
STEM = "sample_size_top2_rat4679_20261022_155923"
N_PER_CLASS = (10, 15, 20, 25, 30)
N_REPEATS = 5
SUBSAMPLE_SEED = 1


def _slim(r: dict) -> dict:
    keep = ("pair", "n_events", "class_counts", "events_per_visit", "n_cells", "n_significant",
            "population", "resolution", "n_verified_draws", "n_degenerate_draws_sklearn")
    out = {k: r[k] for k in keep}
    out["balanced_accuracy"] = np.asarray(r["balanced_accuracy"])
    out["q_value"] = np.asarray(r["q_value"])
    out["cluster_ids"] = list(r["cluster_ids"])
    return out


def run(args) -> dict:
    from analysis.identity_power.identity_power import subsample
    from analysis.meet_and_greet.meet_and_greet import (DEFAULT_ANIMAL, DEFAULT_ROOT,
                                                        load_meet_and_greet_session)
    pkl = OUT / f"{STEM}.pkl"
    res = pickle.load(open(pkl, "rb")) if pkl.exists() else None
    s = load_meet_and_greet_session(args.root or str(DEFAULT_ROOT),
                                    args.animal_id or DEFAULT_ANIMAL,
                                    behavior_type=P.BEHAVIOR, time_window=P.WINDOW,
                                    baseline_window=None, on_thin_visit="drop")
    labels, t = np.asarray(s["labels"]), np.asarray(s["event_times"])
    visit = np.asarray(s["visit"])
    classes, counts = np.unique(labels, return_counts=True)
    order = sorted(zip(classes, counts), key=lambda kv: (-kv[1], kv[0]))
    if order[1][1] == order[2][1]:
        raise RuntimeError(f"tie at rank 2: {order[1]} v {order[2]}")
    pair = tuple(sorted(str(c) for c, _ in order[:2]))
    m = np.isin(labels, pair)
    t, labels, visit = t[m], labels[m], visit[m]
    if max(N_PER_CLASS) > min(np.sum(labels == c) for c in pair):
        raise RuntimeError("largest subsample exceeds the smaller class")
    print(f"pair {pair}: {dict(zip(*np.unique(labels, return_counts=True)))}; "
          f"{s['n_quality_cells']} quality cells", flush=True)

    if res is None or res.get("pair") != list(pair) or res.get("n_shuffles") != args.n_shuffles:
        res = {"pair": list(pair), "n_shuffles": args.n_shuffles,
               "n_quality_cells": s["n_quality_cells"], "n_per_class": list(N_PER_CLASS),
               "n_repeats": N_REPEATS, "subsample_seed": SUBSAMPLE_SEED, "runs": [],
               "full": None, "n_event_rows": s["n_event_rows"]}
    done = {(r["n_per_class"], r["repeat"]) for r in res["runs"]}

    def save():
        with open(pkl, "wb") as fh:
            pickle.dump(res, fh)

    if res["full"] is None:
        t0 = time.time()
        r = P.decode_pair(s["spike_times_list"], s["cluster_ids"], t, labels, visit, pair,
                          args.n_shuffles, P.SEED)
        res["full"] = _slim(r)
        print(f"full {r['class_counts']}: {r['n_significant']}/{r['n_cells']} "
              f"({time.time() - t0:.0f} s)", flush=True)
        save()

    rng = np.random.default_rng(SUBSAMPLE_SEED)
    for n in N_PER_CLASS:
        for rep in range(N_REPEATS):
            # Draw every subsample even when cached, so the sequence stays the same on resume.
            idx = subsample(labels, {c: n for c in pair}, rng)
            if (n, rep) in done:
                continue
            t0 = time.time()
            r = P.decode_pair(s["spike_times_list"], s["cluster_ids"], t[idx], labels[idx],
                              visit[idx], pair, args.n_shuffles, P.SEED)
            out = _slim(r)
            out.update({"n_per_class": n, "repeat": rep, "event_index": idx})
            res["runs"].append(out)
            print(f"n={n}/class rep {rep}: {r['n_significant']}/{r['n_cells']} cells q < "
                  f"{P.ALPHA}; mean bacc {r['population']['observed_mean_balanced_accuracy']:.3f}"
                  f" ({time.time() - t0:.0f} s)", flush=True)
            save()
    return res


def summarise(res: dict) -> dict:
    rows = {}
    for n in res["n_per_class"]:
        rr = [r for r in res["runs"] if r["n_per_class"] == n]
        frac = np.array([r["n_significant"] / r["n_cells"] for r in rr])
        bacc = np.array([r["population"]["observed_mean_balanced_accuracy"] for r in rr])
        rows[n] = {"n_runs": len(rr), "frac_significant": frac.tolist(),
                   "frac_mean": float(frac.mean()), "frac_min": float(frac.min()),
                   "frac_max": float(frac.max()), "mean_bacc": bacc.tolist(),
                   "n_significant": [int(r["n_significant"]) for r in rr],
                   "best_achievable_q": rr[0]["resolution"]["best_achievable_q"]}
    f = res["full"]
    return {"pair": res["pair"], "n_quality_cells": res["n_quality_cells"],
            "n_shuffles": res["n_shuffles"], "by_n_per_class": rows,
            "full": {"class_counts": f["class_counts"], "n_significant": f["n_significant"],
                     "frac_significant": f["n_significant"] / f["n_cells"],
                     "mean_bacc": f["population"]["observed_mean_balanced_accuracy"]}}


def plot(res: dict) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8})
    sm = summarise(res)
    ns = np.array(res["n_per_class"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"wspace": 0.3})
    rng = np.random.default_rng(0)
    for ax, key, ylab in ((a1, "frac_significant", "fraction of cells significant (q < .05)"),
                          (a2, "mean_bacc", "mean per-cell balanced accuracy")):
        for i, n in enumerate(ns):
            v = np.array(sm["by_n_per_class"][n][key])
            ax.scatter(n + rng.uniform(-0.6, 0.6, len(v)), v, s=14, color="skyblue",
                       edgecolor="navy", lw=0.5, zorder=3,
                       label="subsample" if i == 0 else None)
        mean = [np.mean(sm["by_n_per_class"][n][key]) for n in ns]
        ax.plot(ns, mean, color="navy", lw=1.5, marker="o", ms=4, zorder=4,
                label=f"mean of {res['n_repeats']} subsamples")
        f = sm["full"]
        cc = f["class_counts"]
        ax.scatter([np.mean(list(cc.values()))], [f[key]],
                   marker="*", s=90, color="lightcoral", edgecolor="darkred", lw=0.6, zorder=5,
                   label=f"all events ({' v '.join(str(v) for v in cc.values())})")
        ax.set_xlabel("events per opponent (subsample, balanced)")
        ax.set_ylabel(ylab)
        ax.set_xticks(list(ns) + [round(np.mean(list(cc.values())))])
        ax.grid(True, alpha=0.3)
    a1.set_ylim(0, None)
    a2.axhline(0.5, color="red", ls="--", alpha=0.7, label="chance (0.5)")
    a2.set_ylim(0.45, None)
    a1.legend(fontsize=6.5, loc="upper left")
    a2.legend(fontsize=6.5, loc="lower right")
    a, b = (x.removeprefix("rat") for x in res["pair"])
    fig.suptitle(f"rat4679 meet-and-greet 20261022: rat{a} v rat{b}, per-cell decode v sample size",
                 fontsize=8.5, x=0.08, ha="left")
    fig.text(0.08, -0.12,
             f"{res['n_quality_cells']} quality cells, SN+EC. Per-cell LDA, -1..2 s, 0.5 s bins, "
             f"stratified 5-fold (published scheme), balanced accuracy, {res['n_shuffles']} label "
             f"shuffles,\nBH across cells within each subsample. Star = all events (classes "
             f"unbalanced, plotted at their mean). Free shuffle does not control for drift.",
             fontsize=6, color="dimgray")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_sample_size_top2.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / 'fig_sample_size_top2.png'}")
    return OUT / "fig_sample_size_top2.png"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=None)
    ap.add_argument("--animal_id", default=None)
    ap.add_argument("--n_shuffles", type=int, default=P.N_SHUFFLES)
    ap.add_argument("--n_verify", type=int, default=50,
                    help="permutations per cell checked against sklearn in each run")
    ap.add_argument("--plot_only", action="store_true")
    args = ap.parse_args(argv)
    if args.plot_only:
        res = pickle.load(open(OUT / f"{STEM}.pkl", "rb"))
    else:
        P.N_VERIFY = args.n_verify
        t0 = time.time()
        res = run(args)
        print(f"runs done in {time.time() - t0:.0f} s", flush=True)
    (OUT / f"{STEM}_summary.json").write_text(json.dumps(P._jsonable(summarise(res)), indent=1))
    plot(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())

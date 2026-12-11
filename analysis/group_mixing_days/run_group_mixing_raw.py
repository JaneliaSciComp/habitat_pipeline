"""Group decoding v group mixing without the block-shuffle null (cohort 7, Dec 16-21).

Variant of ``run_group_mixing_days`` asked for by Misha (2026-12-10): read raw balanced
accuracy against chance (0.5) instead of "observed minus block-shuffle null mean", and
use only recording blocks with at least ``MIN_PER_CLASS`` (30) FERAL reciprocal EC
encounters with each group.

What stays the same: the cached encounters, labels and spikes (``load`` stage), the
population decoder (LDA on 10 PCs of [0, 2) s rates) and the time-contiguous folds.
The matched-n numbers are the 30-per-class draws already cached by the ``decode`` stage
(their observed accuracy does not depend on the null). New here: per block at full n, a
*free* label shuffle (labels permuted across the whole block, ``N_PERM``), which gives a
p-value whose null mean is ~0.5. This null assumes encounters are exchangeable across
the block, which the label/time clustering (Cramer's V 0.3-0.5) says is not quite true,
so it is anti-conservative where slow drift lines up with the partner mix.

    python -m analysis.group_mixing_days.run_group_mixing_raw [--jobs 4]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis.group_mixing_days import group_mixing_days as gm  # noqa: E402
from analysis.group_mixing_days import run_group_mixing_days as rg  # noqa: E402

MIN_PER_CLASS = 30
N_PERM = 1000
FAMILY = ("group mixing days: per-block own-v-other group decoding, raw balanced accuracy "
          "v free label shuffle, blocks with >= 30 encounters per group")
OUT = rg.OUT / "raw"


def _free_test(b: Dict) -> Dict:
    from analysis.identity_controls import identity_controls as ic
    t, labels, spikes = b["event_times"], b["labels"], b["spikes"]
    folds = ic.time_block_folds(t, rg.N_SPLITS)
    perms = ic.free_label_permutations(labels, N_PERM, seed=rg.SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pop = ic.time_resolved_population_test(spikes, t, labels, folds, perms,
                                               np.array([np.mean(rg.WINDOW)]),
                                               win_s=rg.WINDOW[1] - rg.WINDOW[0],
                                               n_components=rg.N_COMPONENTS)
    return {"animal": b["animal"], "recording": b["recording"], "source": b["source"],
            "observed": float(pop["observed"][0]),
            "free_null_mean": float(pop["null_mean"][0]),
            "p_free": float(pop["p_pointwise"][0]), "n_perm": N_PERM}


def _worker(b: Dict) -> Dict:
    t0 = time.time()
    r = _free_test(b)
    r["seconds"] = time.time() - t0
    return r


def eligible(source: str):
    out = []
    for b in rg.all_blocks(source):
        if "error" in b:
            continue
        if min(b["class_counts"].get(gm.OWN, 0), b["class_counts"].get(gm.OTHER, 0)) \
                >= MIN_PER_CLASS:
            out.append(b)
    return out


def _cache_path(b: Dict) -> Path:
    return rg.CACHE / "decode_free" / f"{b['source']}_{b['animal']}_{b['recording']}.pkl"


def run(jobs: int, refresh: bool) -> None:
    feral, scored = eligible("feral"), eligible("scored")
    keys = [f"{b['animal']}|{b['recording']}|group_raw_free" for b in feral]
    fam = rg._declare(FAMILY, keys, notes=(
        f"One test per (rat 630/631, recording block) with >= {MIN_PER_CLASS} FERAL "
        "reciprocal EC encounters in each group, Dec 16-21 (Dec 19/22 held out): own v other "
        f"housing group, population LDA on {rg.N_COMPONENTS} PCs of [0, 2) s rates, "
        f"time-contiguous folds ({rg.N_SPLITS}), free label shuffle ({N_PERM}); p = pointwise "
        "population p, add-one. Requested 2026-12-10 as a version without the block-shuffle "
        "null. Exploratory: the same blocks' block-shuffle results (family 38) had been seen."))
    todo = [b for b in feral + scored if refresh or not _cache_path(b).exists()]
    print(f"{len(feral)} FERAL + {len(scored)} scored blocks; {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futs = {pool.submit(_worker, b): b for b in todo}
        for fut in as_completed(futs):
            r = fut.result()
            rg._save(_cache_path(futs[fut]), r)
            print(f"  {r['source']} {r['animal']} {r['recording']}: acc {r['observed']:.3f} "
                  f"free null {r['free_null_mean']:.3f} p {r['p_free']:.3f} "
                  f"({r['seconds']:.0f} s)", flush=True)

    nb = rg._notebook()
    from database.lab_notebook import FamilyTest
    for b in feral:
        key = f"{b['animal']}|{b['recording']}|group_raw_free"
        with nb.get_db_session() as db:
            ft = db.query(FamilyTest).filter(FamilyTest.test_family_id == fam,
                                             FamilyTest.test_key == key).first()
            open_ = ft is None or ft.status == "declared"
        if not open_:
            continue
        r = rg._load(_cache_path(b))
        it = nb.log_iteration(
            rg.MODULE, {"animal_id": rg._aid(b["animal"]), "session_id": b["recording"],
                        "labels": "housing_group_own_v_other", "events": b["events_file"],
                        "window": list(rg.WINDOW), "n_components": rg.N_COMPONENTS,
                        "n_splits": rg.N_SPLITS, "null": "free_label_shuffle",
                        "n_shuffles": N_PERM, "min_per_class": MIN_PER_CLASS},
            {"status": "success", "p_value": r["p_free"], **r,
             "class_counts": b["class_counts"], "n_cells": b["n_cells"]},
            animal_id=rg._aid(b["animal"]), session_id=b["recording"], test_family_id=fam,
            seed=rg.SEED, dataset_fingerprint=(b.get("fingerprint") or (None, None))[0],
            fingerprint_method=(b.get("fingerprint") or (None, None))[1])
        nb.record_family_test(fam, key, iteration_id=it.id, p_value=r["p_free"])
    fdr = nb.family_fdr(fam)
    summarise(feral, scored, fam, fdr)


def _q_lookup(fdr) -> Dict[str, float]:
    return {k: v["q_value"] for k, v in (fdr or {}).get("per_test", {}).items()}


def summarise(feral, scored, fam: int, fdr) -> None:
    keep = {(b["animal"], b["recording"]) for b in feral}
    tab = rg.block_table("feral")
    tab = tab[[(a, r) in keep for a, r in zip(tab["animal"], tab["recording"])]].copy()
    sc = rg.block_table("scored")
    keep_s = {(b["animal"], b["recording"]) for b in scored}
    sc = sc[[(a, r) in keep_s for a, r in zip(sc["animal"], sc["recording"])]].copy()
    qs = _q_lookup(fdr)
    for df, src in ((tab, "feral"), (sc, "scored")):
        acc, lo, hi, obs, nm, p, q = ([] for _ in range(7))
        for _, row in df.iterrows():
            b = {"animal": row["animal"], "recording": row["recording"], "source": src}
            d = rg._load(rg._decode_path(b))["draws_hi"]["pop_observed"]
            acc.append(d.median()), lo.append(d.quantile(0.025)), hi.append(d.quantile(0.975))
            r = rg._load(_cache_path(b))
            obs.append(r["observed"]), nm.append(r["free_null_mean"]), p.append(r["p_free"])
            q.append(qs.get(f"{row['animal']}|{row['recording']}|group_raw_free", np.nan)
                     if src == "feral" else np.nan)
        df["acc30"], df["acc30_lo"], df["acc30_hi"] = acc, lo, hi
        df["acc_full"], df["free_null_mean"], df["p_free"], df["q_free"] = obs, nm, p, q
        df["block_null_mean"] = df["pop_null_mean"]
    if tab["q_free"].isna().all():          # fall back to BH over the family's p-values
        from analysis._common._stats_utils import benjamini_hochberg
        tab["q_free"] = benjamini_hochberg(tab["p_free"].to_numpy())

    stats = {}
    for rat in rg.RATS:
        s = tab[tab["animal"] == rat]
        stats[rat] = {
            "n_blocks": int(len(s)),
            "acc30_v_behaviour": gm.spearman_permutation(s["acc30"], s["beh_own_minus_other"]),
            "acc30_v_days": gm.spearman_permutation(s["acc30"], s["x_days"], alternative="less"),
            "accfull_v_behaviour": gm.spearman_permutation(s["acc_full"],
                                                           s["beh_own_minus_other"]),
            "n_q05": int((s["q_free"] < 0.05).sum())}
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["animal", "recording", "start_local", "x_days", "n_own", "n_other", "n_cells",
            "acc30", "acc30_lo", "acc30_hi", "acc_full", "free_null_mean", "p_free", "q_free",
            "block_null_mean", "time_only_ba", "label_time_v", "beh_own_minus_other"]
    tab[cols].to_csv(OUT / "blocks_raw_feral.csv", index=False)
    sc[[c for c in cols if c != "q_free"]].to_csv(OUT / "blocks_raw_scored_dec16.csv",
                                                   index=False)
    days = rg.day_behaviour()
    with open(OUT / "summary_raw.json", "w") as fh:
        json.dump({"family": fam, "fdr": fdr, "stats": stats, "min_per_class": MIN_PER_CLASS},
                  fh, indent=2, default=rg._json_default)
    from analysis.group_mixing_days.group_mixing_plots import plot_raw
    plot_raw(tab, days, sc, OUT / "group_mixing_raw")
    print(tab[cols].round(3).to_string())
    print(json.dumps(stats, indent=2, default=rg._json_default))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--refresh", action="store_true")
    a = p.parse_args(argv)
    t0 = time.time()
    run(a.jobs, a.refresh)
    print(f"[raw] {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

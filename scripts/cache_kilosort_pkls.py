#!/usr/bin/env python3
"""Write a ``kilosort_processed_*.pkl`` for every recording that lacks one.

``load_kilosort_data`` short-circuits the raw load (spike files plus a
memory-mapped ``*.timestamps.dat`` on the share) when a ``kilosort_*.pkl``
sits in the recording's ``kilosort4/`` folder. This script finds the
recordings with spike files and no pkl, loads each one raw
(``force_reload=True``), and saves it with ``exclude_large_arrays=True``, the
same "processed" form the loader prefers and the existing pkls use.

Recordings that already have a pkl are left alone. The loader does no staleness
check (decision 2026-10-30), so a pkl is only as current as the code that wrote
it; ``--refresh`` rewrites those too. Recordings without ``*.timestamps.dat``
cannot be loaded raw and are listed as skipped.

Dry run by default (lists what would be written); pass ``--write`` to save.

    python scripts/cache_kilosort_pkls.py                       # list
    python scripts/cache_kilosort_pkls.py --write --jobs 4      # write
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CONFIGS = {"cohort7": "config/default_paths.json",
           "cohort9": "config/cohort9_paths.json",
           "cohort5": "config/cohort5_paths.json"}


def survey(cohorts: List[str], refresh: bool) -> List[Dict]:
    from ingestion.data_paths import get_animals_and_sessions
    from ingestion.kilosort_data_import import _locate_ks_folder

    rows = []
    for cohort in cohorts:
        df = get_animals_and_sessions(config_path=str(REPO_ROOT / CONFIGS[cohort]))
        for r in df.itertuples():
            row = {"cohort": cohort, "animal": r.animal, "recording": r.recording_id,
                   "kilosort_path": str(r.kilosort_path)}
            ks = _locate_ks_folder(Path(r.kilosort_path)) if r.kilosort_path else None
            if ks is None or not (ks / "spike_times.npy").exists():
                row["action"] = "skip: no spike files"
            elif not list(ks.parent.glob("*.timestamps.dat")):  # where the loader looks
                row["action"] = "skip: no *.timestamps.dat"
            elif list(ks.glob("kilosort_*.pkl")) and not refresh:
                row["action"] = "has pkl"
            else:
                row["action"] = "write"
            row["ks_folder"] = str(ks) if ks else None
            rows.append(row)
    return rows


def write_one(row: Dict) -> Dict:
    from ingestion.kilosort_data_import import load_kilosort_data, save_kilosort_data

    t0 = time.time()
    try:
        ks = load_kilosort_data(row["kilosort_path"], force_reload=True)
        path = save_kilosort_data(ks, Path(row["ks_folder"]), exclude_large_arrays=True)
        return {**row, "result": f"wrote {Path(path).name} ({len(ks.ks_ids)} clusters, "
                                 f"{time.time() - t0:.0f} s)"}
    except Exception as exc:  # noqa: BLE001 - one recording must not stop the rest
        return {**row, "result": f"FAILED {exc!r}", "traceback": traceback.format_exc()}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cohorts", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    p.add_argument("--write", action="store_true", help="Save the pkls (default: dry run).")
    p.add_argument("--refresh", action="store_true",
                   help="Also rewrite recordings that already have a pkl.")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args(argv)

    rows = survey(args.cohorts, args.refresh)
    for r in rows:
        print(f"{r['cohort']:<8}{r['animal']:<9}{r['recording']:<18}{r['action']}", flush=True)
    todo = [r for r in rows if r["action"] == "write"]
    counts: Dict[str, int] = {}
    for r in rows:
        counts[r["action"]] = counts.get(r["action"], 0) + 1
    print(f"\n{len(rows)} recordings: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())),
          flush=True)
    if not args.write or not todo:
        return 0

    n_fail = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for fut in as_completed([pool.submit(write_one, r) for r in todo]):
            r = fut.result()
            n_fail += r["result"].startswith("FAILED")
            print(f"  {r['animal']} {r['recording']}: {r['result']}", flush=True)
    print(f"done: {len(todo) - n_fail} written, {n_fail} failed", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())

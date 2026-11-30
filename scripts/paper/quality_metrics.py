"""Per-cluster unit-quality metrics for every loadable cohort-7 recording.

One row per (animal, recording, cluster): firing rate, presence ratio, CV of
the inter-spike interval and Fano factor exactly as
``KilosortData.calculate_firing_pattern_metrics`` computes them (so the
"quality cell" flag here is the one every analysis uses), plus
``fano_factor_short`` (the same Fano factor in ``FANO_BIN_S`` = 0.5 s bins, the
decoding bin; the figure shows this one) and two refractory-violation measures
the pipeline does not have:

  ``rpv_frac``   fraction of a cluster's inter-spike intervals shorter than
                 ``REFRACTORY_S`` (2 ms)
  ``rpv_ratio``  the Hill et al. (2011) contamination estimate used by the
                 Allen/IBL pipelines: violations / (2 * (t_ref - t_min) * N^2 / T),
                 i.e. the violation rate relative to that of an uncorrelated
                 contaminating unit with the same rate. 0 = clean, 1 = as many
                 violations as a fully contaminated cluster.

Reads spikes from the share (cached Kilosort pickles), so it takes minutes.

    python scripts/paper/quality_metrics.py            # writes results/paper/data/quality_metrics_cohort7.pkl
"""

from __future__ import annotations

import logging
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

REFRACTORY_S = 0.002          # refractory period
FANO_BIN_S = 0.5              # the decoding bin; ``fano_factor`` stays at the pipeline's 1 s
MIN_ISI_S = 0.0               # Kilosort 4 already drops duplicate spikes
OUT = REPO / "results" / "paper" / "data" / "quality_metrics_cohort7.pkl"


def refractory_violations(st: np.ndarray, duration: float) -> tuple[float, float, int]:
    """(fraction of ISIs < REFRACTORY_S, Hill contamination ratio, n violations)."""
    n = len(st)
    if n < 2 or duration <= 0:
        return np.nan, np.nan, 0
    isi = np.diff(st)
    viol = int(np.sum(isi < REFRACTORY_S))
    violation_time = 2 * n * (REFRACTORY_S - MIN_ISI_S)
    rate = n / duration
    ratio = (viol / violation_time) / rate if violation_time > 0 and rate > 0 else np.nan
    return viol / (n - 1), float(ratio), viol


def recordings() -> list[tuple[str, str]]:
    """(animal, recording) pairs the session index marks loadable."""
    with open(REPO / ".gui_cache" / "session_browser" / "index_cohort7.pkl", "rb") as fh:
        idx = pickle.load(fh)
    out = []
    for rec, det in idx["details"].items():
        for a in det.get("animals") or []:
            if a.get("loadable"):
                out.append((a["animal"], rec))
    return sorted(out, key=lambda x: (x[1], x[0]))


def one_recording(animal: str, rec: str) -> pd.DataFrame:
    from ingestion.data_paths import DataStorageManager
    from ingestion.kilosort_data_import import load_kilosort_data
    dsm = DataStorageManager(animal.replace("rat", ""), rec, auto_load=True)
    ks = load_kilosort_data(dsm.get_kilosort_path())
    res = ks.filter_cells_by_firing_patterns()
    passed = set(res["passed_clusters"])
    dur = ks.duration_seconds
    fano_short = ks.calculate_fano_factor(bin_size_sec=FANO_BIN_S)
    rows = []
    for i, cid in enumerate(ks.ks_ids):
        m = res["metrics"][cid]
        frac, ratio, viol = refractory_violations(np.asarray(ks.spike_times_by_cell[i]), dur)
        rows.append({
            "animal": animal, "recording": rec, "date": rec[:8], "cluster_id": int(cid),
            "n_spikes": len(ks.spike_times_by_cell[i]), "duration_s": dur,
            "firing_rate": m["firing_rate"], "presence_ratio": m["presence_ratio"],
            "cv_isi": m["cv_isi"], "fano_factor": m["fano_factor"],
            "fano_factor_short": fano_short[cid],
            "rpv_frac": frac, "rpv_ratio": ratio, "rpv_n": viol,
            "quality": cid in passed,
            "depth": float(ks.DV[i]) if ks.DV is not None and len(ks.DV) > i else np.nan,
            "channel": int(ks.channel[i]) if ks.channel is not None and len(ks.channel) > i else -1,
        })
    return pd.DataFrame(rows)


def main() -> int:
    logging.basicConfig(level=logging.WARNING)
    todo = recordings()
    print(f"{len(todo)} loadable animal-recordings", flush=True)
    frames, failed = [], []
    for k, (animal, rec) in enumerate(todo):
        t0 = time.time()
        try:
            df = one_recording(animal, rec)
        except Exception as exc:                       # noqa: BLE001 - report and continue
            failed.append((animal, rec, repr(exc)))
            print(f"[{k + 1}/{len(todo)}] {animal} {rec}: FAILED {exc!r}", flush=True)
            continue
        frames.append(df)
        print(f"[{k + 1}/{len(todo)}] {animal} {rec}: {len(df)} clusters, "
              f"{int(df.quality.sum())} quality, {time.time() - t0:.0f} s", flush=True)
    out = {"table": pd.concat(frames, ignore_index=True), "failed": failed,
           "refractory_s": REFRACTORY_S, "min_isi_s": MIN_ISI_S, "fano_bin_s": FANO_BIN_S}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "wb") as fh:
        pickle.dump(out, fh)
    print(f"wrote {OUT.relative_to(REPO)}; {len(failed)} failed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

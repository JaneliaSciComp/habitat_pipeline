"""Per-rat data behind Figures 3 and 4 of the manuscript (the five merge-day recordings).

For each recorded rat this caches, from the share, everything the descriptive
panels need and nothing else:

  ``events``   every scored event the rat took part in that has a partner and
               lies inside the quality cells' recording window (type, partner,
               onset and offset on the ephys clock)
  ``counts``   spike counts of every quality cell around every such onset,
               ``(n_events, n_cells, n_bins)`` in ``BIN_S`` bins over ``WINDOW``
  ``spikes``   full spike trains of the cells named in ``EXAMPLES`` (rasters)
  ``waveform`` each quality cell's Kilosort template on its largest channel
               (un-whitened) and its trough-to-peak width

No labels are tested here; it is a cache of spikes and scored events. The
holdout gate (``LabNotebook.assert_not_held_out``) runs before anything is read.

    python scripts/paper/fig34_data.py            # writes results/paper/data/fig34/<rat>.pkl
    python scripts/paper/fig34_data.py --refresh
    python scripts/paper/fig34_data.py --refresh --rats rat4679
"""

from __future__ import annotations

import argparse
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

OUT = REPO / "results" / "paper" / "data" / "fig34"

# (rat, session, cohort) - the five recordings of the manuscript's Sections 2.5 and 2.6
RATS = [("rat631", "20251216", "cohort 7"), ("rat630", "20251216", "cohort 7"),
        ("rat4678", "20260929", "cohort 9"), ("rat4679", "20260929", "cohort 9"),
        ("rat5675", "20260929", "cohort 9")]
# units whose spike trains are kept for rasters: the ones the manuscript names (Section
# 2.5), the v2 figure's examples, the candidates compared for Figure 3 panel e, and
# Figure 3 version 2's panel a (rat4679 unit 760), and Figure 3 version 4's group examples
# (rat631 units 955 and 1107)
EXAMPLES = {"rat631": [1140, 862, 669, 1016, 955, 1170, 1119, 1107], "rat630": [414, 321, 366],
            "rat4678": [237, 95, 96], "rat4679": [918, 924, 272, 816, 761, 115, 760],
            "rat5675": [599, 961, 348, 700]}
WINDOW = (-3.0, 4.0)          # s around encounter onset
BIN_S = 0.05
SAMPLE_RATE = 30000.0


def _ks_folder(path) -> Path:
    p = Path(path)
    if p.name.lower() == "kilosort4":
        return p
    if (p / "kilosort4").exists():
        return p / "kilosort4"
    for q in p.iterdir():
        if q.is_dir() and "kilosort" in q.name.lower() and (q / "kilosort4").exists():
            return q / "kilosort4"
    raise FileNotFoundError(f"no kilosort4 folder under {p}")


def trough_to_peak_ms(w: np.ndarray, upsample: int = 10) -> float:
    """Time from the trough of a negative-going spike to the following peak."""
    from scipy.interpolate import CubicSpline
    x = np.arange(len(w))
    xf = np.linspace(0, len(w) - 1, (len(w) - 1) * upsample + 1)
    wf = CubicSpline(x, w)(xf)
    i = int(np.argmin(wf))
    if i >= len(wf) - 2:
        return np.nan
    j = i + int(np.argmax(wf[i:]))
    return float((xf[j] - xf[i]) / SAMPLE_RATE * 1e3)


def waveforms(folder: Path, cluster_ids) -> dict:
    """Template waveform of each cluster on its largest channel, un-whitened.

    A cluster id below the template count is its own template (Kilosort 4
    numbering); a curated merge or split has no single template and gets NaN.
    """
    templates = np.load(folder / "templates.npy")                 # (n_templates, n_time, n_sites)
    winv_path = folder / "whitening_mat_inv.npy"
    winv = np.load(winv_path) if winv_path.exists() else None
    out = {"waveform": {}, "width_ms": {}, "positive": {}, "unwhitened": winv is not None,
           "n_templates": int(templates.shape[0])}
    for cid in cluster_ids:
        cid = int(cid)
        if cid >= templates.shape[0]:
            out["waveform"][cid], out["width_ms"][cid], out["positive"][cid] = None, np.nan, False
            continue
        t = templates[cid]
        if winv is not None and winv.shape[0] == t.shape[1]:
            t = t @ winv
        w = t[:, int(np.ptp(t, axis=0).argmax())].astype(float)
        # These recordings store the spike as a positive deflection (97% of templates),
        # so each waveform is oriented with its largest deflection downwards before the
        # trough-to-peak time is measured; ``positive`` records which were flipped.
        positive = bool(abs(w.max()) > abs(w.min()))
        w = -w if positive else w
        out["waveform"][cid] = w
        out["positive"][cid] = positive
        out["width_ms"][cid] = trough_to_peak_ms(w)
    return out


def one_rat(animal: str, session: str, cohort: str) -> dict:
    from analysis.event_decoding.plot_decoding_accuracy_violins import resolve_cohort_config
    from database.lab_notebook import LabNotebook
    from ingestion.data_paths import DataStorageManager
    from ingestion.ephys_sync import DataSyncManager
    from ingestion.kilosort_data_import import load_kilosort_data
    from video.behavioral_events import load_behavioral_events
    from video.tracking_import import canonical_rat_id

    aid = animal.replace("rat", "")
    LabNotebook().assert_not_held_out(session, aid, purpose="exploratory")
    dsm = DataStorageManager(aid, session, config_path=resolve_cohort_config(session, None))
    ks = load_kilosort_data(dsm.get_kilosort_path())
    beh = load_behavioral_events(dsm.get_behavioral_event_files(), session_id=dsm.session_id)
    n_rows = int(len(beh.events_data))
    sync = DataSyncManager(dsm, dio_channel=1)
    if not beh.synchronize_with_ephys(sync, create_new_columns=True):
        raise RuntimeError("could not synchronize events with the ephys clock")

    cids, spikes = ks.get_filtered_cells_spike_times()
    cids = [int(c) for c in cids]
    lo, hi = ks.quality_ephys_window()
    ids = [int(c) for c in ks.ks_ids]
    depth = {c: float(ks.DV[ids.index(c)]) for c in cids}

    me = canonical_rat_id(aid)
    df = beh.events_data
    df = df[df[["initiator", "victim"]].eq(me).any(axis=1)].copy()
    df["partner"] = np.where(df["initiator"].values == me, df["victim"].values, df["initiator"].values)
    df = df[pd.notna(df["partner"])]
    t0 = df["ts_start_ephys"].to_numpy(float)
    keep = np.isfinite(t0) & (t0 + WINDOW[0] >= lo) & (t0 + WINDOW[1] <= hi)
    cols = [c for c in ("type", "initiator", "victim", "winner", "loser", "partner",
                        "ts_start_ephys", "ts_end_ephys") if c in df.columns]
    ev = df.loc[keep, cols].sort_values("ts_start_ephys").reset_index(drop=True)
    t0 = ev["ts_start_ephys"].to_numpy(float)

    edges = np.arange(WINDOW[0], WINDOW[1] + 1e-9, BIN_S)
    n_bins = len(edges) - 1
    grid = (t0[:, None] + edges[None, :]).ravel()
    counts = np.zeros((len(t0), len(cids), n_bins), dtype=np.uint8)
    for k, st in enumerate(spikes):
        c = np.diff(np.searchsorted(np.asarray(st), grid).reshape(len(t0), n_bins + 1), axis=1)
        counts[:, k, :] = np.clip(c, 0, 255)

    rate = np.array([len(s) for s in spikes]) / (hi - lo)
    out = {"animal": animal, "session": session, "cohort": cohort, "recording": dsm.recording_id,
           "me": me, "cluster_ids": cids, "depth": depth, "rate_hz": rate,
           "ephys_window": (float(lo), float(hi)), "events": ev, "n_event_rows": n_rows,
           "events_file": [str(f) for f in beh.event_files], "counts": counts, "edges": edges,
           "bin_s": BIN_S, "window": WINDOW,
           "spikes": {c: np.asarray(spikes[cids.index(c)]) for c in EXAMPLES[animal] if c in cids},
           "examples_missing": [c for c in EXAMPLES[animal] if c not in cids]}
    try:
        out["waveform"] = waveforms(_ks_folder(dsm.get_kilosort_path()), cids)
    except Exception as exc:                                   # noqa: BLE001 - optional panel
        out["waveform"] = {"error": repr(exc)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--rats", nargs="+", default=None, help="only these rats, e.g. rat4679")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    for animal, session, cohort in RATS:
        if args.rats and animal not in args.rats:
            continue
        f = OUT / f"{animal}.pkl"
        if f.exists() and not args.refresh:
            print(f"{animal}: cached", flush=True)
            continue
        t = time.time()
        d = one_rat(animal, session, cohort)
        with open(f, "wb") as fh:
            pickle.dump(d, fh)
        ev = d["events"]
        wf = d["waveform"]
        print(f"{animal} {d['recording']}: {len(d['cluster_ids'])} quality cells, {len(ev)} events "
              f"with a partner of {d['n_event_rows']} rows {ev['type'].value_counts().to_dict()}, "
              f"examples missing {d['examples_missing']}, "
              f"waveform {'error ' + wf['error'] if 'error' in wf else 'ok, unwhitened=' + str(wf['unwhitened'])}, "
              f"{time.time() - t:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

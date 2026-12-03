"""Sorting-quality metrics for Supplementary Figure S1 version 2: L-ratio,
spike amplitude (µV, amplitude cutoff) and Hill et al. (2011) contamination
for every sorted cluster of the figure's 45 cohort-7 animal-recordings
(rat613 left out, as in the figure), plus the six example units.

Per recording (cached in ``results/paper/data/sorting_metrics_cache/``, resumable):

``amp_median_uv`` / ``amp_cutoff``   per-spike amplitude = Kilosort ``amplitudes`` /
        template norm x peak-to-peak of the un-whitened template x
        ``spikeScalingToUv`` from the recording's ``.trodesconf``
        (``sorting_quality.spike_amplitudes_uv``); Hill/Allen amplitude cutoff on
        those. ``amp_template_uv`` is the template's own peak-to-peak in µV, which
        is exactly phy's ``amp`` x µV/bit.
``hill_k`` / ``hill_fp``   from the quality table's ``rpv_n`` (ISIs < 2 ms),
        ``n_spikes`` and ``duration_s``, with tau_C = Kilosort's
        ``duplicate_spike_ms`` from ``ops.npy``. fp is NaN where k > 0.25.
``l_ratio``   PCs 1-3 on the cluster's 4 nearest channels (df = 12), on 20
        evenly spaced contiguous chunks holding 5 % of all spikes of the
        recording (every cluster, mua and noise included, as "other" spikes).

``amp_drift_pct``   range of the 5-min median spike amplitude (windows with
        >= 100 spikes) as % of the unit's median (``unit_stability.amplitude_drift``);
        a lighter second pass, cached in ``sorting_metrics_drift_cache/``. Units
        with fewer than 12 such windows (< 1 h, mostly short recordings) get NaN;
        the uncut value is kept as ``amp_drift_pct_raw``.

Example units: accepted (quality) clusters with >= 1000 spikes, ranked by
``amp_cutoff`` (amplitude section, see ``pick_amplitude``), ``hill_fp`` (ISI
section) and ``amp_drift_pct`` (stability section): best = lowest, ok =
median, worst = highest (ties: most spikes).

The held-out days are read for unit QA only; no events are read.

``--cohorts cohort7 cohort9`` (2026-12-03, Figure S1 version 3) pools both cohorts'
quality tables and picks the examples over the pool; the output is then
``sorting_metrics_cohort7_cohort9.pkl``, and the cohort-7-only file is untouched.
Cohort 9 has no Trodes config with neural channels on the share (its session ``.rec``
holds the controller alone), so its µV scale is cohort 7's ``spikeScalingToUv``
(``ASSUMED_UV_PER_BIT``); each row says which (``uv_source``). Same probe (Neuropixels
1.0) and Kilosort settings, and the raw noise from ``whitening_mat_inv`` is 900-980
bits per channel on cohort 9 against 585-1308 on cohort 7, so the gain is the same.

    python scripts/paper/sorting_metrics.py                 # all 45 (~30-40 min)
    python scripts/paper/sorting_metrics.py --cohorts cohort7 cohort9
    python scripts/paper/sorting_metrics.py --check rat631 20251216_094334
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

from analysis.unit_stability import sorting_quality as sq            # noqa: E402
from analysis.unit_stability import unit_stability as us             # noqa: E402

DATA = REPO / "results" / "paper" / "data"
CACHE = DATA / "sorting_metrics_cache"
DRIFT_CACHE = DATA / "sorting_metrics_drift_cache"
CONFIG = {"cohort7": None, "cohort9": "config/cohort9_paths.json"}
# cohort 7's Trodes spikeScalingToUv, used where a cohort has no config with neural channels
ASSUMED_UV_PER_BIT = {"cohort9": 0.018311105685598315}


def quality_path(cohort: str) -> Path:
    return DATA / f"quality_metrics_{cohort}.pkl"


def out_path(cohorts) -> Path:
    return DATA / ("sorting_metrics_" + "_".join(cohorts) + ".pkl")


OUT = out_path(["cohort7"])
EXCLUDED = ("rat613",)                    # as make_figure_v2.QUALITY_EXCLUDED
FRAC = 0.05
N_CHUNKS = 20
MIN_EXAMPLE_SPIKES = 1000
MIN_DRIFT_WINDOWS = 12                   # >= 1 h of 5-min windows; a range over 2-10 windows is not comparable


def quality_table(cohorts=("cohort7",)) -> pd.DataFrame:
    frames = []
    for c in cohorts:
        with open(quality_path(c), "rb") as fh:
            t = pickle.load(fh)["table"]
        if "cohort" not in t:
            t.insert(0, "cohort", c)
        frames.append(t)
    t = pd.concat(frames, ignore_index=True)
    return t[~t.animal.isin(EXCLUDED)].copy()


def ks_folder_of(animal: str, rec: str, cohort: str = "cohort7") -> Path:
    from ingestion.data_paths import DataStorageManager
    from ingestion.kilosort_data_import import _locate_ks_folder
    cfg = CONFIG[cohort]
    dsm = DataStorageManager(animal.replace("rat", ""), rec,
                             config_path=str(REPO / cfg) if cfg else None)
    return _locate_ks_folder(Path(dsm.get_kilosort_path()))


def uv_per_bit(ks: Path, cohort: str) -> tuple:
    """(µV per bit, source): the recording's ``.trodesconf``, else the cohort's assumed value."""
    try:
        return sq.trodes_uv_per_bit(sq.find_trodesconf(ks).read_text(errors="ignore")), "trodesconf"
    except FileNotFoundError:
        if cohort in ASSUMED_UV_PER_BIT:
            return ASSUMED_UV_PER_BIT[cohort], "assumed (cohort 7 trodesconf)"
        raise


def load_ops_full(ks: Path) -> dict:
    with us._posix_paths_loadable():
        return np.load(ks / "ops.npy", allow_pickle=True).item()


def _ranges(rows: np.ndarray):
    breaks = np.flatnonzero(np.diff(rows) != 1) + 1
    for part in np.split(rows, breaks):
        yield int(part[0]), int(part[-1]) + 1


def one_recording(animal: str, rec: str, rows: pd.DataFrame, frac: float = FRAC,
                  cohort: str = "cohort7") -> pd.DataFrame:
    ks = ks_folder_of(animal, rec, cohort)
    ops = load_ops_full(ks)
    tau_c = float(ops.get("duplicate_spike_ms", 0.25)) / 1000.0
    uvpb, uv_source = uv_per_bit(ks, cohort)

    clu = np.load(ks / "spike_clusters.npy").ravel()
    tmpl = np.load(ks / "spike_templates.npy").ravel()
    amps = np.load(ks / "amplitudes.npy").ravel()
    winv_f = ks / "whitening_mat_inv.npy"
    templates = np.load(ks / "templates.npy")
    ptp = sq.unwhitened_peak_ptp(templates, np.load(winv_f) if winv_f.exists() else None)
    tnorm = sq.template_norms(templates)
    del templates
    amp_uv = sq.spike_amplitudes_uv(amps, tmpl, ptp, uvpb, tnorm)
    del amps
    pc_ind = np.load(ks / "pc_feature_ind.npy")

    # subsample of PC features: contiguous chunks, read sequentially
    sub = sq.chunk_rows(len(clu), frac, N_CHUNKS)
    pcm = np.load(ks / "pc_features.npy", mmap_mode="r")
    if pcm.shape[0] != len(clu):
        raise ValueError(f"pc_features has {pcm.shape[0]} rows for {len(clu)} spikes")
    pc_sub = np.concatenate([np.asarray(pcm[a:b]) for a, b in _ranges(sub)])
    del pcm
    clu_s, tmpl_s = clu[sub], tmpl[sub]
    by_t = np.argsort(tmpl_s, kind="stable")                    # sampled spikes grouped by template
    t_sorted = tmpl_s[by_t]
    t_start = np.searchsorted(t_sorted, np.arange(pc_ind.shape[0]))
    t_end = np.searchsorted(t_sorted, np.arange(pc_ind.shape[0]), side="right")

    order = np.argsort(clu, kind="stable")
    c_sorted = clu[order]
    out = []
    for _, r in rows.iterrows():
        cid = int(r.cluster_id)
        b, e = np.searchsorted(c_sorted, cid), np.searchsorted(c_sorted, cid, side="right")
        idx = order[b:e]
        row = {"animal": animal, "recording": rec, "cluster_id": cid, "uv_per_bit": uvpb,
               "uv_source": uv_source,
               "tau_c_s": tau_c, "amp_n": len(idx)}
        if len(idx) == 0:
            out.append(row)
            continue
        a = amp_uv[idx]
        row["amp_median_uv"] = float(np.median(a))
        row["amp_mean_uv"] = float(np.mean(a))
        row["amp_cutoff"] = us.amplitude_cutoff(a)
        t_c = int(np.bincount(tmpl[idx]).argmax())
        row["template"] = t_c
        row["amp_template_uv"] = float(ptp[t_c] * uvpb)
        chans = pc_ind[t_c][:sq.L_RATIO_N_CHAN]
        pos = sq.template_channel_positions(pc_ind, chans)
        ok_t = np.flatnonzero((pos >= 0).all(axis=1))
        sel = np.concatenate([by_t[t_start[t]:t_end[t]] for t in ok_t]) if len(ok_t) else np.array([], int)
        if len(sel):
            keep, f = sq.pc_neighbourhood_features(pc_sub[sel], pc_ind, tmpl_s[sel], chans)
            in_c = clu_s[sel][keep] == cid
            row["l_ratio"] = sq.l_ratio(f[in_c], f[~in_c])
            row["l_ratio_n_c"], row["l_ratio_n_other"] = int(in_c.sum()), int((~in_c).sum())
        out.append(row)
    df = pd.DataFrame(out)
    h = sq.hill_contamination(rows.rpv_n.to_numpy(), rows.n_spikes.to_numpy(),
                              rows.duration_s.to_numpy(), sq.TAU_R, tau_c)
    df["hill_k"], df["hill_fp"], df["hill_undefined"] = h["k"], h["fp"], h["undefined"]
    return df


def drift_recording(animal: str, rec: str, rows: pd.DataFrame, cohort: str = "cohort7") -> pd.DataFrame:
    """Amplitude drift of every cluster: range of 5-min median µV amplitude, % of median.

    Times are Kilosort's sample index / 30 kHz (time within the recording);
    mapping all ~35 M spikes onto the absolute clock would read the whole
    timestamps file, and window medians don't need it.
    """
    from ingestion._conventions import SAMPLE_RATE
    ks = ks_folder_of(animal, rec, cohort)
    uvpb = uv_per_bit(ks, cohort)[0]
    st = np.load(ks / "spike_times.npy").ravel().astype(np.int64)
    clu = np.load(ks / "spike_clusters.npy").ravel()
    tmpl = np.load(ks / "spike_templates.npy").ravel()
    amps = np.load(ks / "amplitudes.npy").ravel()
    winv_f = ks / "whitening_mat_inv.npy"
    templates = np.load(ks / "templates.npy")
    ptp = sq.unwhitened_peak_ptp(templates, np.load(winv_f) if winv_f.exists() else None)
    tnorm = sq.template_norms(templates)
    del templates
    order = np.lexsort((st, clu))
    c_sorted = clu[order]
    out = []
    for cid in rows.cluster_id.astype(int):
        b, e = np.searchsorted(c_sorted, cid), np.searchsorted(c_sorted, cid, side="right")
        idx = order[b:e]
        d = us.amplitude_drift(st[idx] / SAMPLE_RATE,
                               sq.spike_amplitudes_uv(amps[idx], tmpl[idx], ptp, uvpb, tnorm))
        out.append({"animal": animal, "recording": rec, "cluster_id": int(cid),
                    "amp_drift_pct": d["range_pct"], "amp_drift_log2": d["log2_last_first"],
                    "amp_drift_n_windows": d["n_windows"]})
    return pd.DataFrame(out)


def pick(cand: pd.DataFrame, col: str) -> dict:
    """best (lowest), ok (median), worst (highest) of ``col`` among ``cand``.

    Candidates need a finite ``col`` and L-ratio. Many units tie at the ends
    (cutoff 0 or the 0.5 cap, f_p = 0), so within a tie the unit with the most
    spikes is taken: the clearest example of that value.
    """
    c = cand[np.isfinite(cand[col]) & np.isfinite(cand.l_ratio)].copy()
    c = c.sort_values([col, "n_spikes"], ascending=[True, False]).reset_index(drop=True)
    lo, hi = c[col].iloc[0], c[col].iloc[-1]
    worst = c[c[col] == hi].sort_values("n_spikes", ascending=False).iloc[0]
    return {"best": c[c[col] == lo].iloc[0], "ok": c.iloc[(len(c) - 1) // 2], "worst": worst}


def pick_amplitude(cand: pd.DataFrame, quality_amp: pd.Series) -> dict:
    """Amplitude examples by cutoff, with typical amplitudes (Misha, 2026-12-02: h below g).

    best   lowest cutoff (ties: most spikes), as ``pick``.
    ok     cutoff in the 45-55th percentile band, defined f_p, median amplitude
           closest to the quality cells' median (ties: most spikes).
    worst  highest cutoff (the 0.5 cap) and median amplitude below the quality
           cells' 25th percentile: a small unit cut by the detection threshold
           (ties: most spikes).
    """
    c = cand[np.isfinite(cand.amp_cutoff) & np.isfinite(cand.l_ratio)].copy()
    best = pick(cand, "amp_cutoff")["best"]
    lo, hi = np.percentile(c.amp_cutoff, [45, 55])
    band = c[(c.amp_cutoff >= lo) & (c.amp_cutoff <= hi) & np.isfinite(c.hill_fp)].copy()
    band["_d"] = (band.amp_median_uv - quality_amp.median()).abs().round(0)
    ok = band.sort_values(["_d", "n_spikes"], ascending=[True, False]).iloc[0]
    capped = c[(c.amp_cutoff == c.amp_cutoff.max()) & (c.amp_median_uv <= quality_amp.quantile(0.25))]
    worst = capped.sort_values("n_spikes", ascending=False).iloc[0]
    if not worst.amp_median_uv < ok.amp_median_uv:
        raise RuntimeError("amplitude examples: worst is not smaller than ok")
    return {"best": best, "ok": ok, "worst": worst}


def example_payload(r: pd.Series) -> dict:
    ks = ks_folder_of(r.animal, r.recording, r.cohort)
    winv_f = ks / "whitening_mat_inv.npy"
    templates = np.load(ks / "templates.npy")
    ptp = sq.unwhitened_peak_ptp(templates, np.load(winv_f) if winv_f.exists() else None)
    tnorm = sq.template_norms(templates)
    p = us.load_per_spike(ks, [int(r.cluster_id)], with_positions=False, with_templates=True)[int(r.cluster_id)]
    return {"cohort": r.cohort, "animal": r.animal, "recording": r.recording, "cluster_id": int(r.cluster_id),
            "t": p["t"], "amp_uv": sq.spike_amplitudes_uv(p["amp"], p["template"], ptp, r.uv_per_bit, tnorm),
            "isi": np.diff(p["t"]), "metrics": r.to_dict()}


def check(animal: str, rec: str) -> None:
    """Real-data checks: µV against phy's ``amp``, L-ratio at 5 % against 20 %."""
    from scipy import stats
    t = quality_table()
    rows = t[(t.animal == animal) & (t.recording == rec)]
    t0 = time.time()
    a = one_recording(animal, rec, rows, 0.05)
    print(f"5 %: {time.time() - t0:.0f} s")
    t0 = time.time()
    b = one_recording(animal, rec, rows, 0.20)
    print(f"20 %: {time.time() - t0:.0f} s")
    ks = ks_folder_of(animal, rec)
    info = ks / "cluster_info.tsv"
    if info.exists():
        ci = pd.read_csv(info, sep="\t")[["cluster_id", "amp"]]
        m = a.merge(ci, on="cluster_id")
        m = m[np.isfinite(m.amp) & np.isfinite(m.amp_mean_uv)]
        phy = m.amp * m.uv_per_bit
        for col in ("amp_template_uv", "amp_mean_uv"):
            print(f"{col} vs phy amp x uV/bit: r = {np.corrcoef(m[col], phy)[0, 1]:.4f}, "
                  f"median ratio {np.median(m[col] / phy):.3f} (n = {len(m)})")
    ok = np.isfinite(a.l_ratio) & np.isfinite(b.l_ratio)
    rho = stats.spearmanr(a.l_ratio[ok], b.l_ratio[ok])[0]
    ratio = np.median((a.l_ratio[ok] + 1e-6) / (b.l_ratio[ok] + 1e-6))
    print(f"L-ratio 5 % vs 20 %: Spearman {rho:.3f}, median ratio {ratio:.2f}, n = {ok.sum()}, "
          f"NaN at 5 %: {int(a.l_ratio.isna().sum())}")
    q = rows.set_index("cluster_id").quality
    a["quality"] = a.cluster_id.map(q)
    print(a.groupby("quality")[["l_ratio", "amp_median_uv", "amp_cutoff", "hill_fp"]].median())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", nargs=2, metavar=("ANIMAL", "RECORDING"))
    ap.add_argument("--cohorts", nargs="+", default=["cohort7"], choices=sorted(CONFIG))
    args = ap.parse_args(argv)
    out_file = out_path(args.cohorts)
    logging.basicConfig(level=logging.WARNING)
    if args.check:
        check(*args.check)
        return 0
    t = quality_table(args.cohorts)
    CACHE.mkdir(parents=True, exist_ok=True)
    groups = list(t.groupby(["cohort", "animal", "recording"], sort=True))
    print(f"{len(groups)} animal-recordings (held-out days included, QA only)", flush=True)
    frames, failed = [], []
    for k, ((cohort, animal, rec), rows) in enumerate(groups):
        f = CACHE / f"{animal}_{rec}.pkl"
        t0 = time.time()
        if f.exists():
            df = pd.read_pickle(f)
            how = "cached"
        else:
            try:
                df = one_recording(animal, rec, rows, cohort=cohort)
            except Exception as exc:                          # noqa: BLE001 - report and continue
                failed.append((animal, rec, repr(exc)))
                print(f"[{k + 1}/{len(groups)}] {animal} {rec}: FAILED {exc!r}", flush=True)
                continue
            df.to_pickle(f)
            how = f"{time.time() - t0:.0f} s"
        frames.append(df)
        print(f"[{k + 1}/{len(groups)}] {animal} {rec}: {len(df)} clusters, median L-ratio "
              f"{df.l_ratio.median():.3g}, median amp {df.amp_median_uv.median():.0f} µV ({how})", flush=True)
    m = pd.concat(frames, ignore_index=True)
    if "uv_source" not in m:                                   # caches written before 2026-12-03
        m["uv_source"] = np.nan
    m["uv_source"] = m.uv_source.fillna("trodesconf")
    DRIFT_CACHE.mkdir(parents=True, exist_ok=True)
    drifts = []
    for k, ((cohort, animal, rec), rows) in enumerate(groups):
        f = DRIFT_CACHE / f"{animal}_{rec}.pkl"
        t0 = time.time()
        if f.exists():
            dd = pd.read_pickle(f)
        else:
            try:
                dd = drift_recording(animal, rec, rows, cohort)
            except Exception as exc:                          # noqa: BLE001 - report and continue
                failed.append((animal, rec, f"drift: {exc!r}"))
                print(f"[drift {k + 1}/{len(groups)}] {animal} {rec}: FAILED {exc!r}", flush=True)
                continue
            dd.to_pickle(f)
            print(f"[drift {k + 1}/{len(groups)}] {animal} {rec}: median drift "
                  f"{dd.amp_drift_pct.median():.1f} % ({time.time() - t0:.0f} s)", flush=True)
        drifts.append(dd)
    m = m.merge(pd.concat(drifts, ignore_index=True), on=["animal", "recording", "cluster_id"], how="left")
    full = t.merge(m, on=["animal", "recording", "cluster_id"], how="left")
    full["amp_drift_pct_raw"] = full.amp_drift_pct
    short = full.amp_drift_n_windows.fillna(0) < MIN_DRIFT_WINDOWS
    full.loc[short, "amp_drift_pct"] = np.nan
    cand = full[full.quality & (full.n_spikes >= MIN_EXAMPLE_SPIKES)]
    examples = {"amplitude": pick_amplitude(cand, full[full.quality].amp_median_uv),
                "isi": pick(cand, "hill_fp"), "drift": pick(cand, "amp_drift_pct")}
    payload = {sec: {rank: example_payload(r) for rank, r in ex.items()} for sec, ex in examples.items()}
    out = {"table": full, "examples": payload, "failed": failed,
           "settings": {"frac": FRAC, "n_chunks": N_CHUNKS, "l_ratio_n_pcs": sq.L_RATIO_N_PCS,
                        "l_ratio_n_chan": sq.L_RATIO_N_CHAN, "l_ratio_df": sq.L_RATIO_N_PCS * sq.L_RATIO_N_CHAN,
                        "cohorts": list(args.cohorts), "tau_r_s": sq.TAU_R, "min_example_spikes": MIN_EXAMPLE_SPIKES,
                        "min_drift_windows": MIN_DRIFT_WINDOWS,
                        "n_quality_drift_excluded": int((full.quality & short).sum()),
                        "n_accepted_fp_undefined": int((full.quality & full.hill_undefined.fillna(False).astype(bool)).sum())}}
    with open(out_file, "wb") as fh:
        pickle.dump(out, fh)
    for sec, ex in payload.items():
        for rank, e in ex.items():
            mtr = e["metrics"]
            print(f"{sec:9s} {rank:5s}: {e['animal']} {e['recording']} unit {e['cluster_id']}, "
                  f"cutoff {mtr['amp_cutoff']:.3f}, fp {mtr['hill_fp']:.4f}, L {mtr['l_ratio']:.3g}, "
                  f"drift {mtr['amp_drift_pct']:.1f} %")
    print(f"wrote {out_file.relative_to(REPO)}; {len(failed)} failed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

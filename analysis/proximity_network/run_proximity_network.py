"""Cohort 7 proximity network over the days before and after the merge (APT tracking only).

Question (Misha, 2026-12-10): how does the 12-rat proximity network change across the
merge (door opened Dec 16), shown with simple network measures and a video.

Stages (each caches under ``results/proximity_network/cache/``; ``--refresh`` recomputes):

  tracking  per APT chunk, Dec 9-22: per-rat centres and speed at 5 Hz and the
            nose-to-tail-base length. Tracking only: no ephys and no events. Reading the
            reserved days (Dec 12, 15, 19, 22) was Misha's decision of 2026-12-10, and
            each one is logged to the notebook as a behaviour-only read.
  wall      fits the pre-merge wall as a linear separator of the two groups' positions,
            measures cross-wall "together" time before the merge, and reads the
            door-opening time off the data
  network   per chunk: together/valid seconds per pair (all contact and resting contact);
            then per day and per 5-chunk sliding window, the edge weights and the
            measures in ``proximity_network.py``
  figures   summary figure and REPORT.md

    python -m analysis.proximity_network.run_proximity_network tracking --jobs 4
    python -m analysis.proximity_network.run_proximity_network wall network figures
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pickle
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis._paths import results_dir  # noqa: E402
from analysis.group_mixing_days import group_mixing_days as gm  # noqa: E402
from analysis.proximity_network import proximity_network as pn  # noqa: E402

OUT = results_dir("proximity_network")
CACHE = OUT / "cache"
MODULE = "behavior.proximity_network"

DAYS = tuple(f"202512{d:02d}" for d in range(9, 23))       # every APT day of cohort 7
RESERVED_DAYS = ("20251212", "20251215", "20251219", "20251222")
MERGE_DAY = "20251216"
TZ = "America/New_York"
FRAME_STEP = 8                     # 40 Hz APT -> 5 Hz, as group_mixing_days
MIN_VALID_S = 120.0                # a pair needs >= 2 min of joint tracking in a window
STILL_PX_S = 20.0                  # resting: both rats below this speed
SPEED_SMOOTH_S = 2.0
WINDOW_CHUNKS = 5                  # sliding window: 5 x 30-min chunks centred on each chunk
CROSS_WALL_MAX = 0.02              # pre-merge cross-group share of together-time allowed
WALL_MIN_ACCURACY = 0.99
DOOR_MIN_RUN_S = 10.0              # a crossing counts after 10 s on the other side
WALL_MARGIN_PX = 150.0             # ... and this far past the line


def _save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh)
    tmp.replace(path)


def _load(path: Path):
    if not path.exists():
        return None
    with open(path, "rb") as fh:
        return pickle.load(fh)


def groups() -> Dict[str, str]:
    from analysis.event_decoding.plot_all_sessions_accuracy import GROUPS
    return GROUPS["cohort7"]


def day_index(date: str) -> int:
    """Days relative to the merge (Dec 16 = 0)."""
    return (dt.date(int(date[:4]), int(date[4:6]), int(date[6:])) -
            dt.date(int(MERGE_DAY[:4]), int(MERGE_DAY[4:6]), int(MERGE_DAY[6:]))).days


def local_time(unix_s: float) -> pd.Timestamp:
    return pd.Timestamp(unix_s, unit="s", tz="UTC").tz_convert(TZ)


# --------------------------------------------------------------------------
# tracking
# --------------------------------------------------------------------------
def apt_chunks(date: str) -> List[Path]:
    from ingestion.data_paths import get_tracking_files_by_date
    from video.tracking_import import (detect_tracking_format, is_apt_format,
                                       read_tracking_header)
    out = []
    for f in get_tracking_files_by_date(date):
        if Path(f).suffix.lower() != ".csv":       # manual-tracking side files (.npz etc.)
            continue
        if is_apt_format(detect_tracking_format(read_tracking_header(f))):
            out.append(Path(f))
    return out


def tracking_chunk(path: Path) -> Dict:
    """Per-rat centres, speed (5 Hz) and nose-to-tail-base lengths for one APT chunk."""
    from video.tracking_import import load_tracking_data
    td = load_tracking_data(path)
    if td.timestamps is None:
        raise RuntimeError(f"{path}: no frame timestamps")
    ts = np.asarray(td.timestamps, dtype=np.int64)
    grid = np.arange(0, ts.size, FRAME_STEP)
    t = ts[grid] / 1e9
    names = sorted(td.get_object_names())
    xy = np.full((len(names), grid.size, 2), np.nan, np.float32)
    speed = np.full((len(names), grid.size), np.nan, np.float32)
    body = {}
    for i, name in enumerate(names):
        d = td.get_object_data(name)
        frames = d["frame"].to_numpy(np.int64)
        full = np.full((ts.size, 2), np.nan)
        ok = (frames >= 0) & (frames < ts.size)
        full[frames[ok], 0] = d["center_x"].to_numpy(float)[ok]
        full[frames[ok], 1] = d["center_y"].to_numpy(float)[ok]
        xy[i] = full[grid]
        speed[i] = pn.speed_on_grid(full[grid], t, SPEED_SMOOTH_S)
        nose = d[[f"kp{gm.NOSE_KP}_x", f"kp{gm.NOSE_KP}_y"]].to_numpy(float)
        tail = d[[f"kp{gm.TAIL_KP}_x", f"kp{gm.TAIL_KP}_y"]].to_numpy(float)
        try:
            body[name] = (gm.body_length_px(nose, tail), int(len(d)))
        except ValueError:
            pass
    return {"movie": path.parent.name, "date": path.parent.name.split("_")[1],
            "path": str(path), "t_unix": t, "names": names, "xy": xy, "speed": speed,
            "body": body, "timestamp_source": td.timestamp_source, "frame_step": FRAME_STEP}


def _log_reserved_reads(dates: List[str]) -> None:
    """One behaviour-only notebook iteration per reserved date read (once per date)."""
    from database.lab_notebook import LabNotebook
    marker_dir = CACHE / "reserved_read_logged"
    nb = None
    for date in dates:
        marker = marker_dir / date
        if date not in RESERVED_DAYS or marker.exists():
            continue
        nb = nb or LabNotebook()
        it = nb.log_iteration(
            MODULE,
            {"reads": "APT tracking only (no ephys, no events)", "date": date,
             "frame_step": FRAME_STEP,
             "authorised": "Misha Proskurin, 2026-12-10 (plan approval)"},
            {"status": "tracking_read",
             "note": "behaviour-only proximity network; reserved day read with approval"},
            session_id=date, held_out=True, seed=0)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(str(it.id))
        print(f"  notebook: logged reserved-day tracking read {date} (iteration {it.id})",
              flush=True)


def stage_tracking(refresh: bool, jobs: int) -> None:
    todo = []
    for date in DAYS:
        for f in apt_chunks(date):
            out = CACHE / "tracking" / f"{f.parent.name}.pkl"
            if refresh or not out.exists():
                todo.append((f, out))
    print(f"tracking: {len(todo)} chunks to process", flush=True)
    failed = 0
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futs = {pool.submit(tracking_chunk, f): (f, out) for f, out in todo}
        for k, fut in enumerate(as_completed(futs), 1):
            f, out = futs[fut]
            try:
                _save(out, fut.result())
                print(f"  [{k}/{len(todo)}] {f.parent.name}", flush=True)
            except Exception as exc:               # noqa: BLE001 - one chunk must not stop the rest
                failed += 1
                print(f"  [{k}/{len(todo)}] {f.parent.name}: FAILED {exc!r}", flush=True)
                traceback.print_exc()
    read = sorted({p.stem.split("_")[1] for p in (CACHE / "tracking").glob("*.pkl")})
    _log_reserved_reads(read)
    print(f"tracking: done, {failed} failed", flush=True)


def load_chunks(dates=DAYS) -> List[Dict]:
    chunks = [_load(p) for p in sorted((CACHE / "tracking").glob("*.pkl"))]
    chunks = [c for c in chunks if c is not None and c["date"] in dates]
    return sorted(chunks, key=lambda c: float(c["t_unix"][0]))


def body_length(chunks: List[Dict]) -> float:
    """Cohort body length: median of per-rat-per-chunk medians (as group_mixing_days)."""
    g = groups()
    lengths = [v[0] for c in chunks for r, v in c["body"].items() if r in g and v[1] > 1000]
    return float(np.median(lengths))


def _own_side(name: str) -> int:
    return 1 if groups().get(name) == "A" else -1


# --------------------------------------------------------------------------
# wall
# --------------------------------------------------------------------------
def stage_wall(refresh: bool) -> Dict:
    out = CACHE / "wall.pkl"
    if out.exists() and not refresh:
        return _load(out)
    g = groups()
    chunks = load_chunks()
    pre = [c for c in chunks if day_index(c["date"]) < 0]
    rng = np.random.default_rng(0)
    pts = {"A": [], "B": []}
    for c in pre:
        for i, n in enumerate(c["names"]):
            if n not in g:
                continue
            xy = c["xy"][i, ::5].astype(float)
            pts[g[n]].append(xy[np.all(np.isfinite(xy), 1)])
    xa, xb = np.concatenate(pts["A"]), np.concatenate(pts["B"])
    sub = lambda x: x[rng.choice(len(x), min(len(x), 200_000), replace=False)]  # noqa: E731
    wall = pn.fit_wall(sub(xa), sub(xb))
    norm = float(np.linalg.norm(wall["w"]))
    print(f"wall: accuracy {wall['accuracy']:.4f} (A {wall['accuracy_a']:.4f}, "
          f"B {wall['accuracy_b']:.4f}) on {len(xa) + len(xb)} pre-merge samples", flush=True)

    # per-rat pre-merge fraction of samples on the wrong side, beyond the margin
    wrong_pre = {}
    for c in pre:
        for i, n in enumerate(c["names"]):
            if n not in g:
                continue
            xy = c["xy"][i].astype(float)
            sd = (xy @ wall["w"] + wall["b"]) / norm * _own_side(n)
            ok = np.isfinite(sd)
            w = wrong_pre.setdefault(n, [0, 0])
            w[0] += int(np.sum(sd[ok] < -WALL_MARGIN_PX))
            w[1] += int(ok.sum())
    wrong_pre = {n: v[0] / v[1] for n, v in wrong_pre.items() if v[1]}

    # door opening: first sustained crossing on or after the merge day
    min_run = int(round(DOOR_MIN_RUN_S / (FRAME_STEP / 40.0)))
    first = []
    for c in chunks:
        if day_index(c["date"]) != 0:
            continue
        for i, n in enumerate(c["names"]):
            if n not in g:
                continue
            xy = c["xy"][i].astype(float)
            sd = (xy @ wall["w"] + wall["b"]) / norm * _own_side(n)
            t0 = pn.door_opening(c["t_unix"], np.nan_to_num(sd, nan=0.0) < -WALL_MARGIN_PX,
                                 min_run)
            if np.isfinite(t0):
                first.append((t0, n, c["movie"]))
    first.sort()
    res = {"wall": wall, "n_samples": int(len(xa) + len(xb)), "wrong_side_pre": wrong_pre,
           "door_open_unix": first[0][0] if first else float("nan"),
           "first_crossings": first[:12]}
    if first:
        print(f"door: first sustained crossing {local_time(first[0][0])} by {first[0][1]} "
              f"({first[0][2]})", flush=True)
    worst = max(wrong_pre.items(), key=lambda kv: kv[1])
    print(f"pre-merge wrong-side fraction, worst rat: {worst[0]} {worst[1]:.4f}", flush=True)
    if wall["accuracy"] < WALL_MIN_ACCURACY:
        print(f"WARNING: wall accuracy {wall['accuracy']:.4f} < {WALL_MIN_ACCURACY}; a single "
              f"straight wall does not describe the pre-merge separation", flush=True)
    _save(out, res)
    return res


# --------------------------------------------------------------------------
# network
# --------------------------------------------------------------------------
def chunk_pairs(c: Dict, threshold: float, wall: Dict) -> Dict:
    """Seconds together / resting together / valid per pair for one chunk, plain and wall-aware."""
    g = groups()
    t = c["t_unix"]
    dt_s = float(np.median(np.diff(t))) if t.size > 1 else 0.0
    names = [n for n in c["names"] if n in g]
    idx = [c["names"].index(n) for n in names]
    xy = c["xy"][idx].astype(float)
    still = c["speed"][idx].astype(float) < STILL_PX_S          # NaN -> False
    side = pn.side_of_wall(xy, wall)
    out = {"pairs": [], "together": [], "rest": [], "valid": [], "together_wall": [],
           "rest_wall": []}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            d = np.linalg.norm(xy[i] - xy[j], axis=1)
            valid = np.isfinite(d)
            tog = valid & (d < threshold)
            rest = tog & still[i] & still[j]
            same = side[i] == side[j]
            out["pairs"].append((names[i], names[j]))
            out["valid"].append(valid.sum() * dt_s)
            out["together"].append(tog.sum() * dt_s)
            out["rest"].append(rest.sum() * dt_s)
            out["together_wall"].append((tog & same).sum() * dt_s)
            out["rest_wall"].append((rest & same).sum() * dt_s)
    for k in list(out):
        if k != "pairs":
            out[k] = np.asarray(out[k], float)
    med = {}
    for k, n in enumerate(names):
        ok = np.all(np.isfinite(xy[k]), 1)
        if ok.sum() > 0.1 * ok.size:
            med[n] = np.median(xy[k][ok], axis=0)
    out.update({"movie": c["movie"], "date": c["date"], "t0": float(t[0]),
                "t1": float(t[-1]), "median_xy": med,
                "tracked_frac": {n: float(np.mean(np.all(np.isfinite(xy[k]), 1)))
                                 for k, n in enumerate(names)}})
    return out


def _sum(cps: List[Dict], key: str) -> Tuple[Dict, Dict]:
    tog, val = {}, {}
    for cp in cps:
        for p, a, v in zip(cp["pairs"], cp[key], cp["valid"]):
            tog[p] = tog.get(p, 0.0) + a
            val[p] = val.get(p, 0.0) + v
    return tog, val


def measures(cps: List[Dict], key: str, n_seeds: int) -> Dict:
    g = groups()
    tog, val = _sum(cps, key)
    w = pn.edge_weights(tog, val, MIN_VALID_S)
    null = pn.modularity_null(w, g)
    cs = pn.cross_group_share(w, g)
    lv = pn.louvain_ari(w, g, n_seeds=n_seeds)
    pref = gm.preference_index(tog, val, g, min_valid=MIN_VALID_S)
    return {"weights": w, "Q": null["observed"], "Q_null_lo": null["null_lo"],
            "Q_null_hi": null["null_hi"], "Q_null_mean": null["null_mean"], "Q_p": null["p"],
            "n_rats": null["n_rats"], "cross_share": cs["share"],
            "cross_expected": cs["expected"], "ari": lv["ari"],
            "n_communities": lv["n_communities"], "partition": lv["partition"],
            "own": pref["own"], "other": pref["other"],
            "own_minus_other": pref["own_minus_other"],
            "per_rat": pn.per_rat_cross_share(w, g),
            "mean_weight": float(np.mean(list(w.values()))) if w else float("nan")}


def stage_network(refresh: bool) -> None:
    out = CACHE / "network.pkl"
    if out.exists() and not refresh:
        return
    wallres = stage_wall(False)
    chunks = load_chunks()
    bl = body_length(chunks)
    threshold = gm.TOGETHER_BODY_LENGTHS * bl
    print(f"network: {len(chunks)} chunks, body length {bl:.1f} px, threshold "
          f"{threshold:.1f} px", flush=True)
    cps = [chunk_pairs(c, threshold, wallres["wall"]) for c in chunks]

    # wall check decides the primary definition
    pre = [cp for cp in cps if day_index(cp["date"]) < 0]
    g = groups()
    tog = sum(float(np.sum(cp["together"])) for cp in pre)
    cross = sum(float(a) for cp in pre for p, a in zip(cp["pairs"], cp["together"])
                if g[p[0]] != g[p[1]])
    cross_pre = cross / tog if tog else float("nan")
    wall_aware = cross_pre >= CROSS_WALL_MAX
    print(f"pre-merge cross-group share of together-time (plain): {cross_pre:.4f} -> "
          f"primary definition: {'wall-aware' if wall_aware else 'plain (Fig 1g)'}",
          flush=True)

    layers = {"all": "together", "rest": "rest", "all_wall": "together_wall",
              "rest_wall": "rest_wall"}
    dates = sorted({cp["date"] for cp in cps})
    days = {}
    for date in dates:
        sel = [cp for cp in cps if cp["date"] == date]
        days[date] = {lay: measures(sel, key, n_seeds=100) for lay, key in layers.items()}
        days[date]["n_chunks"] = len(sel)
        d = days[date]["all"]
        print(f"  {date} (day {day_index(date):+d}, {len(sel)} chunks): Q {d['Q']:.3f} "
              f"[null {d['Q_null_lo']:.3f}-{d['Q_null_hi']:.3f}, p {d['Q_p']:.3f}]  "
              f"cross {d['cross_share']:.3f}/{d['cross_expected']:.3f}  ARI {d['ari']:.2f}",
              flush=True)

    wins = pn.sliding_windows([0.5 * (cp["t0"] + cp["t1"]) for cp in cps],
                              [cp["date"] for cp in cps], WINDOW_CHUNKS)
    windows = []
    for k, idx in enumerate(wins):
        sel = [cps[i] for i in idx]
        row = {lay: measures(sel, key, n_seeds=20) for lay, key in layers.items()}
        med = {}
        for n in g:
            pts = [cp["median_xy"][n] for cp in sel if n in cp["median_xy"]]
            if pts:
                med[n] = np.median(np.asarray(pts), axis=0)
        row.update({"movie": cps[k]["movie"], "date": cps[k]["date"],
                    "t_mid": 0.5 * (cps[k]["t0"] + cps[k]["t1"]), "n_chunks": len(idx),
                    "median_xy": med})
        windows.append(row)
        if k % 40 == 0:
            print(f"  window {k}/{len(wins)}", flush=True)

    # reproduction check against group_mixing_days (its body length and days)
    from analysis.group_mixing_days import run_group_mixing_days as rg
    gm_chunks = [c for c in chunks if c["date"] in rg.DAYS]
    gm_thr = gm.TOGETHER_BODY_LENGTHS * body_length(gm_chunks)
    repro = {}
    for date in rg.DAYS:
        sel = [chunk_pairs(c, gm_thr, wallres["wall"]) for c in chunks if c["date"] == date]
        tg, vl = _sum(sel, "together")
        pr = gm.preference_index(tg, vl, g, min_valid=rg.MIN_VALID_S)
        repro[date] = {"own": pr["own"], "other": pr["other"]}
    _save(out, {"threshold_px": threshold, "body_length_px": bl, "cross_wall_pre": cross_pre,
                "wall_aware": wall_aware, "chunks": cps, "days": days, "windows": windows,
                "repro": repro, "repro_threshold_px": gm_thr})
    print("network: done", flush=True)


# --------------------------------------------------------------------------
# figures and report
# --------------------------------------------------------------------------
# reference palette, slots 1-3 (pass the all-pairs CVD checks in light and dark)
COLORS = {"light": {"A": "#257de0", "B": "#f47230", "cross": "#00b894",
                    "ink": "#191919", "ink2": "#666666", "grid": "#e6e6e6", "bg": "#ffffff"},
          "dark": {"A": "#338ced", "B": "#e76624", "cross": "#00a888",
                   "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#383838", "bg": "#191919"}}


def primary_layers(net: Dict) -> Tuple[str, str]:
    return ("all_wall", "rest_wall") if net["wall_aware"] else ("all", "rest")


def draw_network(ax, weights: Dict, pos: Dict, scale: float, mode: str = "light",
                 present=None, node_size: float = 60, label_size: float = 5,
                 width_max: float = 4.0) -> None:
    """Edges (width and alpha by weight, cross-group in the third colour), then nodes."""
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgba
    c = COLORS[mode]
    g = groups()
    segs, widths, cols = [], [], []
    for (a, b), w in sorted(weights.items(), key=lambda kv: kv[1]):
        if a not in pos or b not in pos or not np.isfinite(w) or w <= 0:
            continue
        f = min(w / scale, 1.0)
        segs.append([pos[a], pos[b]])
        widths.append(0.2 + width_max * f)
        rgb = c["cross"] if g[a] != g[b] else c[g[a]]
        cols.append(to_rgba(rgb, 0.15 + 0.85 * f))
    if segs:
        ax.add_collection(LineCollection(segs, linewidths=widths, colors=cols, zorder=1,
                                         capstyle="round"))
    present = set(pos) if present is None else set(present)
    for n, (x, y) in pos.items():
        on = n in present
        ax.scatter([x], [y], s=node_size, color=c[g[n]] if on else c["grid"],
                   edgecolors=c["bg"], linewidths=1.0, zorder=2)
        ax.text(x, y, n.replace("rat", ""), ha="center", va="center", fontsize=label_size,
                color="#ffffff" if on else c["ink2"], zorder=3, fontweight="bold")


def within_group_correlation(D: Dict, dates: List[str], lay: str) -> np.ndarray:
    """Day x day Spearman of edge weights over within-group pairs only.

    Between-group pairs are structurally 0 before the merge (the wall), and those tied
    zeros would inflate any correlation that includes them; within-group pairs exist on
    every day.
    """
    g = groups()

    def within(d):
        return {p: w for p, w in D[d][lay]["weights"].items() if g[p[0]] == g[p[1]]}
    return np.array([[pn.edge_correlation(within(a), within(b)) for b in dates]
                     for a in dates])


def stage_figures(refresh: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    net = _load(CACHE / "network.pkl")
    wallres = _load(CACHE / "wall.pkl")
    lay, rest = primary_layers(net)
    g = groups()
    c = COLORS["light"]
    dates = sorted(net["days"])
    x = np.array([day_index(d) for d in dates])
    D = net["days"]
    allw = [w for d in dates for w in D[d][lay]["weights"].values()]
    scale = float(np.percentile(allw, 95))
    rats = sorted(g, key=lambda n: (g[n], n))
    layout = pn.circle_layout(rats, g)

    plt.rcParams.update({"font.size": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": c["ink2"],
                         "axes.labelcolor": c["ink"], "xtick.color": c["ink2"],
                         "ytick.color": c["ink2"]})
    fig = plt.figure(figsize=(7.2, 7.4))
    outer = fig.add_gridspec(3, 1, height_ratios=[1.12, 1.0, 1.15], hspace=0.36,
                             left=0.075, right=0.975, top=0.925, bottom=0.06)
    # a: small multiples
    ga = outer[0].subgridspec(2, 7, wspace=0.05, hspace=0.22)
    for k, d in enumerate(dates[:14]):
        ax = fig.add_subplot(ga[k // 7, k % 7])
        present = {r for p in D[d][lay]["weights"] for r in p}
        draw_network(ax, D[d][lay]["weights"], layout, scale, present=present,
                     node_size=55, label_size=3.6, width_max=2.5)
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect("equal")
        ax.axis("off")
        di = day_index(d)
        ax.set_title(f"day {di:+d} · {int(d[6:])} Dec" + ("*" if d in RESERVED_DAYS else ""),
                     fontsize=5.5, pad=1, color=c["cross"] if di == 0 else c["ink"],
                     fontweight="bold" if di == 0 else "normal")
    fig.text(0.01, 0.968, "a", fontsize=9, fontweight="bold")
    fig.text(0.04, 0.962, "Daily proximity network. Edge = fraction of tracked time within "
             "1.5 body lengths; blue within group A, orange within group B, aqua between "
             "groups;\ngrey = rat not tracked; *reserved day (tracking only).",
             fontsize=5.5, color=c["ink"])

    def _merge(ax, labels=True):
        ax.axvline(-0.5, color=c["ink2"], lw=0.8, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:+d}" if v % 2 == 0 else "" for v in x], fontsize=5.5)
        ax.set_xlabel("Day relative to merge", fontsize=6)
        ax.grid(axis="y", color=c["grid"], lw=0.5)
        ax.tick_params(labelsize=5.5)

    gb = outer[1].subgridspec(1, 3, wspace=0.38)
    # b: modularity
    ax = fig.add_subplot(gb[0])
    lo = np.array([D[d][lay]["Q_null_lo"] for d in dates])
    hi = np.array([D[d][lay]["Q_null_hi"] for d in dates])
    ax.fill_between(x, lo, hi, color=c["grid"], lw=0, label="random split, 95%")
    for L, col, lab in ((lay, c["ink"], "all contact"), (rest, c["ink2"], "resting contact")):
        ax.plot(x, [D[d][L]["Q"] for d in dates], "-o", color=col, lw=1.2, ms=2.5, label=lab)
    _merge(ax)
    ax.set_ylabel("Group modularity Q", fontsize=6)
    ax.legend(frameon=False, fontsize=4.8, loc="center right", bbox_to_anchor=(1.03, 0.6),
              handlelength=1.3, borderaxespad=0)
    ax.text(-0.3, 1.04, "b", transform=ax.transAxes, fontsize=9, fontweight="bold")
    # c: cross-group share
    ax = fig.add_subplot(gb[1])
    for L, col in ((lay, c["ink"]), (rest, c["ink2"])):
        ax.plot(x, [D[d][L]["cross_share"] for d in dates], "-o", color=col, lw=1.2, ms=2.5)
    ax.plot(x, [D[d][lay]["cross_expected"] for d in dates], color=c["cross"], lw=1, ls=":")
    ax.text(x[0], 0.57, "random mixing", color=c["cross"], fontsize=5, va="bottom")
    _merge(ax)
    ax.set_ylabel("Between-group share of contact", fontsize=6)
    ax.set_ylim(0, 0.7)
    ax.text(-0.3, 1.04, "c", transform=ax.transAxes, fontsize=9, fontweight="bold")
    # d: Louvain ARI
    ax = fig.add_subplot(gb[2])
    for L, col in ((lay, c["ink"]), (rest, c["ink2"])):
        ax.plot(x, [D[d][L]["ari"] for d in dates], "-o", color=col, lw=1.2, ms=2.5)
    _merge(ax)
    ax.set_ylabel("Communities v housing groups (ARI)", fontsize=6)
    ax.set_ylim(-0.2, 1.05)
    ax.text(-0.3, 1.04, "d", transform=ax.transAxes, fontsize=9, fontweight="bold")

    ge = outer[2].subgridspec(1, 2, wspace=0.45, width_ratios=[1.15, 1])
    # e: per-rat cross share minus expected, post-merge days
    post = [d for d in dates if day_index(d) >= 0]
    xp = [day_index(d) for d in post]
    ax = fig.add_subplot(ge[0])
    M = np.full((len(rats), len(post)), np.nan)
    for j, d in enumerate(post):
        for i, r in enumerate(rats):
            v = D[d][lay]["per_rat"].get(r)
            if v:
                M[i, j] = v["share"] - v["expected"]
    keep = ~np.all(np.isnan(M), axis=1)
    M, rr = M[keep], [r for r, k in zip(rats, keep) if k]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    cmap.set_bad("#ffffff")
    vmax = 0.3
    im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="none")
    for i, j in zip(*np.where(np.isnan(M))):
        ax.text(j, i, "–", ha="center", va="center", fontsize=5, color=c["ink2"])
    ax.set_yticks(range(len(rr)))
    ax.set_yticklabels([f"{r.replace('rat', '')} ({g[r]})" for r in rr], fontsize=5)
    ax.set_xticks(range(len(post)))
    ax.set_xticklabels([f"{v:+d}" for v in xp], fontsize=5.5)
    ax.set_xlabel("Day relative to merge", fontsize=6)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("Between-group share − random\n(red: prefers own group)", fontsize=5.5)
    cb.ax.tick_params(labelsize=5)
    ax.text(-0.2, 1.04, "e", transform=ax.transAxes, fontsize=9, fontweight="bold")
    # f: day x day edge correlation over within-group pairs (they exist on every day)
    ax = fig.add_subplot(ge[1])
    C = within_group_correlation(D, dates, lay)
    seq = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#257de0", "#0e3d7e"])
    im = ax.imshow(C, cmap=seq, vmin=0, vmax=1, interpolation="none")
    ax.set_xticks(range(len(dates)))
    ax.set_xticklabels([f"{v:+d}" if v % 2 == 0 else "" for v in x], fontsize=5)
    ax.set_yticks(range(len(dates)))
    ax.set_yticklabels([f"{v:+d}" if v % 2 == 0 else "" for v in x], fontsize=5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    k0 = np.searchsorted(x, 0) - 0.5
    ax.axvline(k0, color="#ffffff", lw=1.0)
    ax.axhline(k0, color="#ffffff", lw=1.0)
    ax.set_xlabel("Day relative to merge", fontsize=6)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Spearman ρ of within-group\nedge weights", fontsize=5.5)
    cb.ax.tick_params(labelsize=5)
    ax.text(-0.2, 1.04, "f", transform=ax.transAxes, fontsize=9, fontweight="bold")
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"proximity_network.{ext}", dpi=300)
    plt.close(fig)

    # tables
    rows = []
    for d in dates:
        for L in ("all", "rest", "all_wall", "rest_wall"):
            m = D[d][L]
            rows.append({"date": d, "day": day_index(d), "layer": L,
                         "held_out_day": d in RESERVED_DAYS, "n_chunks": D[d]["n_chunks"],
                         "n_rats": m["n_rats"], "Q": m["Q"], "Q_null_lo": m["Q_null_lo"],
                         "Q_null_hi": m["Q_null_hi"], "Q_p": m["Q_p"],
                         "cross_share": m["cross_share"], "cross_expected": m["cross_expected"],
                         "louvain_ari": m["ari"], "n_communities": m["n_communities"],
                         "own_index": m["own"], "other_index": m["other"],
                         "own_minus_other": m["own_minus_other"],
                         "mean_edge": m["mean_weight"]})
    days_df = pd.DataFrame(rows)
    days_df.to_csv(OUT / "days.csv", index=False)
    wrows = []
    for w in net["windows"]:
        for L in ("all", "rest", "all_wall", "rest_wall"):
            m = w[L]
            wrows.append({"movie": w["movie"], "date": w["date"], "day": day_index(w["date"]),
                          "local_mid": local_time(w["t_mid"]).strftime("%Y-%m-%d %H:%M"),
                          "n_chunks": w["n_chunks"], "layer": L, "Q": m["Q"], "Q_p": m["Q_p"],
                          "cross_share": m["cross_share"],
                          "cross_expected": m["cross_expected"], "louvain_ari": m["ari"]})
    pd.DataFrame(wrows).to_csv(OUT / "windows.csv", index=False)
    erows = [{"date": d, "a": a, "b": b, "group_a": g[a], "group_b": g[b], "layer": L,
              "weight": w}
             for d in dates for L in ("all", "rest", "all_wall", "rest_wall")
             for (a, b), w in D[d][L]["weights"].items()]
    pd.DataFrame(erows).to_csv(OUT / "edges_by_day.csv", index=False)
    write_report(net, wallres, days_df, C, dates)


def write_report(net: Dict, wallres: Dict, days_df: pd.DataFrame, C: np.ndarray,
                 dates: List[str]) -> None:
    lay, rest = primary_layers(net)
    g = groups()
    wl = wallres["wall"]
    x = np.array([day_index(d) for d in dates])
    pre, post = x < 0, x >= 0
    iu = np.triu_indices(len(dates), 1)
    same_pre = [C[i, j] for i, j in zip(*iu) if pre[i] and pre[j]]
    same_post = [C[i, j] for i, j in zip(*iu) if post[i] and post[j] and x[i] >= 2 and x[j] >= 2]
    across = [C[i, j] for i, j in zip(*iu) if pre[i] != pre[j]]
    D = net["days"]
    later = [d for d in dates if day_index(d) >= 2]
    post_all = [pn.edge_correlation(D[a][lay]["weights"], D[b][lay]["weights"])
                for i, a in enumerate(later) for b in later[i + 1:]]
    present = {d: {r for p in D[d][lay]["weights"] for r in p} for d in dates}
    t = days_df[days_df.layer == lay].set_index("date")
    tr = days_df[days_df.layer == rest].set_index("date")
    lines = [
        "# Cohort 7 proximity network across the merge",
        "",
        f"Built {dt.date.today()} by `analysis/proximity_network/run_proximity_network.py`. "
        "APT tracking only (no ephys, no events), every APT day Dec 9-22. Reading the "
        "reserved days Dec 12, 15, 19 and 22 was Misha's decision (2026-12-10); each read is "
        "logged in the notebook as a behaviour-only iteration.",
        "",
        "## Numbers first",
        "",
        f"- Body length {net['body_length_px']:.1f} px (median of per-rat-per-chunk "
        f"nose-to-tail-base medians); together = centres within {net['threshold_px']:.1f} px "
        "(1.5 body lengths, the Fig 1g definition).",
        f"- Wall: a straight line separates the groups' pre-merge positions at "
        f"{wl['accuracy']:.4f} (A {wl['accuracy_a']:.4f}, B {wl['accuracy_b']:.4f}; "
        f"{wallres['n_samples']:,} samples). Worst rat on the wrong side by more than "
        f"{WALL_MARGIN_PX:.0f} px before the merge: "
        + ", ".join(f"{k} {v:.4f}" for k, v in sorted(wallres["wrong_side_pre"].items(),
                                                       key=lambda kv: -kv[1])[:3]) + ".",
        f"- First sustained crossing of the wall on merge day: "
        f"{local_time(wallres['door_open_unix']).strftime('%Y-%m-%d %H:%M:%S %Z')} "
        f"({wallres['first_crossings'][0][1]}, {wallres['first_crossings'][0][2]})."
        if wallres["first_crossings"] else "- No sustained crossing found on merge day.",
        f"- Pre-merge share of together-time on between-group pairs (plain definition): "
        f"{net['cross_wall_pre']:.4f}. Rule: below {CROSS_WALL_MAX} keep the Fig 1g "
        f"definition; otherwise count only pairs on the same side of the wall. **Primary "
        f"definition: {'wall-aware' if net['wall_aware'] else 'plain (Fig 1g)'}.**",
        f"- Day-to-day similarity of within-group edge weights (Spearman; between-group pairs "
        f"are left out because they are structurally 0 before the merge): within pre-merge "
        f"days median {np.nanmedian(same_pre):.2f}; within days +2 onwards "
        f"{np.nanmedian(same_post):.2f}; pre v post {np.nanmedian(across):.2f}. Over all "
        f"pairs, within days +2 onwards: {np.nanmedian(post_all):.2f}.",
        "- Rats with an edge each day: " + "; ".join(
            f"{d[6:]} Dec {len(present[d])}" + (f" (absent: {', '.join(sorted(set(g) - present[d]))})"
                                                 if set(g) - present[d] else "")
            for d in dates) + ".",
        "- Before the merge Q, ARI and the between-group share are fixed by the wall "
        "(between-group contact is impossible), so they are the reference state, not a "
        "finding. The finding is the post-merge time course.",
        "",
        f"## Per day (primary layer `{lay}`; resting = both rats < {STILL_PX_S:.0f} px/s)",
        "",
        "| date | day | chunks | rats | Q | null 95% | p | between-group share | random | "
        "ARI | Q rest | share rest | own − other |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for d in dates:
        r, rr = t.loc[d], tr.loc[d]
        lines.append(
            f"| {d}{' (reserved)' if d in RESERVED_DAYS else ''} | {int(r.day):+d} | "
            f"{int(r.n_chunks)} | {int(r.n_rats)} | {r.Q:.3f} | {r.Q_null_lo:.3f}–"
            f"{r.Q_null_hi:.3f} | {r.Q_p:.4f} | {r.cross_share:.3f} | {r.cross_expected:.3f} | "
            f"{r.louvain_ari:.2f} | {rr.Q:.3f} | {rr.cross_share:.3f} | "
            f"{r.own_minus_other:+.2f} |")
    lines += [
        "",
        "## Reproduction check against group_mixing_days (same body length and days)",
        "",
        f"Threshold {net['repro_threshold_px']:.1f} px. Manuscript Dec 17: own 1.150, other 0.872.",
        "",
        "| date | own | other |",
        "|---|---|---|",
    ]
    ref = REPO / "results" / "group_mixing_days" / "days_behaviour.csv"
    refdf = pd.read_csv(ref, dtype={"date": str}).set_index("date") if ref.exists() else None
    for d, v in net["repro"].items():
        extra = ""
        if refdf is not None and d in refdf.index:
            extra = (f" (group_mixing_days {refdf.loc[d, 'own']:.3f} / "
                     f"{refdf.loc[d, 'other']:.3f})")
        lines.append(f"| {d} | {v['own']:.3f} | {v['other']:.3f}{extra} |")
    lines += [
        "",
        "## Definitions",
        "",
        "- Edge weight: a pair's together-time divided by its jointly tracked time over the "
        f"window. A pair with < {MIN_VALID_S:.0f} s of joint tracking has no edge.",
        "- Q: Newman's weighted modularity of the housing-group split. Null: every split of "
        "the rats present into groups of the same sizes, enumerated exactly; p = fraction of "
        "splits with Q at least the observed one (the observed split and its mirror are in "
        "the null, so with 12 rats the smallest p is 2/924).",
        "- Between-group share: summed between-group edge weight over summed edge weight. "
        "Random mixing: the share of between-group pairs among the pairs with an edge "
        "(36/66 = 0.545 with all 12 rats).",
        "- ARI: the modal Louvain partition over 100 seeds against the housing groups.",
        "- Own − other: the Fig 1g preference index (`gm.preference_index`). Before the merge "
        "the between-group fraction is near 0, so the index is degenerate there.",
        "",
        "## Caveats",
        "",
        "- Rats 621 and 633 were removed before the merge (Misha, 2026-12-10); 615 lost its "
        "implant on merge day and is not tracked after the first ~1.5 h of Dec 16. The merged colony "
        "is 10 rats on day 0 and 9 from day +1.",
        "- Positions are in APT pixels, not cm (no calibration for the APT frame).",
        "- Each day covers only the tracked chunks (24 x 30 min, 10 on Dec 9), mostly daytime.",
        "- Rats not tracked in a window are not nodes of that window; the null and the "
        "random-mixing value use only the rats present (see the `rats` column and the "
        "presence line above). With 10 rats the random-mixing share is 25/45 = 0.556.",
        "- APT frame times come from the FERAL-anchored clock for most movies "
        "(median error <= 1 ms, worst 182 ms), which does not matter at 30-min resolution.",
        "- Descriptive: nothing here is a declared test. The p values are per day and "
        "uncorrected.",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT / 'REPORT.md'}", flush=True)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
POS_BIN_PX = 50.0                  # occupancy grid for the most-visited spot
POS_SIGMA_BINS = 1.5               # smoothing (75 px, about a third of a body length)
ARENA_W_PX, ARENA_H_PX = 4696, 2048


def stage_positions(refresh: bool) -> None:
    """Each rat's most-visited spot per sliding window (display positions for the video).

    Same windows and the same inclusion rule as ``median_xy`` (a rat counts in a chunk when it
    is tracked in more than 10% of its samples); the window's occupancy is summed over its
    chunks, smoothed, and its peak taken.
    """
    out_p = CACHE / "mode_xy.pkl"
    if out_p.exists() and not refresh:
        print("positions: cached")
        return
    chunks = load_chunks()
    hists = []
    for c in chunks:
        h = {}
        for k, n in enumerate(c["names"]):
            ok = np.all(np.isfinite(c["xy"][k]), 1)
            if ok.sum() > 0.1 * ok.size:
                h[n] = pn.occupancy_hist(c["xy"][k], POS_BIN_PX, ARENA_W_PX, ARENA_H_PX)
        hists.append(h)
    wins = pn.sliding_windows([0.5 * (float(c["t_unix"][0]) + float(c["t_unix"][-1]))
                               for c in chunks], [c["date"] for c in chunks], WINDOW_CHUNKS)
    out = {}
    for k, idx in enumerate(wins):
        pos = {}
        for n in {n for i in idx for n in hists[i]}:
            peak = pn.occupancy_peak(sum(hists[i][n] for i in idx if n in hists[i]),
                                     POS_BIN_PX, POS_SIGMA_BINS)
            if peak is not None:
                pos[n] = peak
        out[chunks[k]["movie"]] = pos
    _save(out_p, {"bin_px": POS_BIN_PX, "sigma_bins": POS_SIGMA_BINS, "mode_xy": out})
    print(f"positions: {len(out)} windows -> {out_p}")


STAGES = {"tracking": None, "wall": stage_wall, "network": stage_network,
          "figures": stage_figures, "positions": stage_positions}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stages", nargs="+", choices=list(STAGES))
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args(argv)
    for s in a.stages:
        if s == "tracking":
            stage_tracking(a.refresh, a.jobs)
        else:
            STAGES[s](a.refresh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Video of the cohort 7 proximity network changing over the days before and after the merge.

One step per 30-min APT chunk, each showing the 5-chunk (2.5 h) window centred on it, with
interpolated frames between steps. Left: the arena (the median raw-video frame of the window,
from ``arena_frames``; one fixed APT frame where none exists), each
rat at its median position in the window, and edges whose width and opacity follow the
fraction of time the pair spent within 1.5 body lengths. Right: the same edges on a fixed
two-group circle. Bottom: group modularity and the between-group share over all days, with
a cursor. Reads only ``results/proximity_network/cache/`` (run the ``network`` stage first).
Written with OpenCV, MPEG-4 Part 2 by default (``--codec avc1`` for H.264); no ffmpeg needed.

    python -m analysis.proximity_network.proximity_network_video
    python -m analysis.proximity_network.proximity_network_video --frames-per-step 4 --fps 30
    python -m analysis.proximity_network.proximity_network_video --days -2 2 --theme light
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis.proximity_network import arena_frames as af  # noqa: E402
from analysis.proximity_network import proximity_network as pn  # noqa: E402
from analysis.proximity_network import run_proximity_network as rp  # noqa: E402

W_PX, H_PX, DPI = 1920, 1080, 100
ARENA_W, ARENA_H = 4696, 2048      # cohort-7 APT input video (social_videos4APT)
NODE_MIN_D = 120.0                 # arena px; overlapping home positions are nudged apart
# Display only: rats drawn as gone from this day (relative to the merge) onward. 621's
# tracking turns intermittent on day -1 before it stops (removed before the merge), so it
# would flicker; it fades out over the step into that day. Q and the shares are unchanged.
FADE_FROM_DAY = {"rat621": -1}


def _interp_weights(a: dict, b: dict, f: float) -> dict:
    out = {}
    for p in set(a) | set(b):
        wa, wb = a.get(p), b.get(p)
        if wa is None:
            wa = wb
        if wb is None:
            wb = wa
        out[p] = (1 - f) * wa + f * wb
    return out


def _interp_pos(a: dict, b: dict, f: float) -> dict:
    out = {}
    for n in set(a) | set(b):
        pa, pb = a.get(n), b.get(n)
        if pa is None:
            pa = pb
        if pb is None:
            pb = pa
        out[n] = (1 - f) * np.asarray(pa, float) + f * np.asarray(pb, float)
    return out


def _spread(pos: dict, min_d: float, n_iter: int = 60) -> dict:
    """Push nodes closer than ``min_d`` apart (display only; rats that huddle share a spot)."""
    names = sorted(pos)
    if len(names) < 2:
        return pos
    p = np.array([pos[n] for n in names], float)
    # a fixed, tiny per-rat offset gives coincident points a direction to separate in
    ang = np.arange(len(names)) * 2.399963
    p += np.c_[np.cos(ang), np.sin(ang)]
    off_diag = ~np.eye(len(names), dtype=bool)
    for _ in range(n_iter):
        d = p[:, None, :] - p[None, :, :]
        r = np.maximum(np.linalg.norm(d, axis=-1), 1e-6)
        close = (r < min_d) & off_diag
        if not close.any():
            break
        step = np.where(close, (min_d - r) / r * 0.25, 0.0)
        p += (d * step[..., None]).sum(1)
    return {n: p[i] for i, n in enumerate(names)}


def _open_writer(out: Path, fps: int, codecs=("mp4v", "avc1")):
    """mp4v (MPEG-4 Part 2) first: ~50 MB for the full video and plays in VLC/PowerPoint/
    Windows players; OpenCV's H.264 (avc1) is browser-playable but ~10x larger, since its
    bitrate cannot be set."""
    import cv2
    for code in codecs:
        w = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*code), fps, (W_PX, H_PX))
        if w.isOpened():
            return w, code
        w.release()
    raise SystemExit(f"could not open {out} for writing")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=None,
                   help="default: results/proximity_network/proximity_network[_days<lo>_<hi>].mp4")
    p.add_argument("--days", type=int, nargs=2, default=None, metavar=("FIRST", "LAST"),
                   help="only these days relative to the merge, inclusive (e.g. -2 2)")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--frames-per-step", type=int, default=6)
    p.add_argument("--hold-s", type=float, default=2.0, help="pause at the end")
    p.add_argument("--positions", choices=["median", "mode"], default="median",
                   help="where rats are drawn: median x/y over the window, or the most-"
                        "visited spot (run the positions stage of run_proximity_network)")
    p.add_argument("--background", choices=["median", "static"], default="median",
                   help="median: each window's median raw-video frame (run arena_frames "
                        "first); static: one fixed APT frame")
    p.add_argument("--layer", default=None, help="default: the primary layer of the network stage")
    p.add_argument("--max-frames", type=int, default=None, help="for a quick test")
    p.add_argument("--codec", choices=["mp4v", "avc1"], default="mp4v",
                   help="mp4v: small, not browser-playable; avc1: H.264, ~10x larger")
    p.add_argument("--theme", choices=["dark", "light"], default="dark",
                   help="light: white background, washed-out arena photo")
    p.add_argument("--preview", default=None, metavar="K1,K2",
                   help="write PNG stills of these window steps next to --out and stop")
    a = p.parse_args(argv)

    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgba

    net = rp._load(rp.CACHE / "network.pkl")
    wallres = rp._load(rp.CACHE / "wall.pkl")
    if net is None or wallres is None:
        raise SystemExit("run the wall and network stages first")
    lay = a.layer or rp.primary_layers(net)[0]
    g = rp.groups()
    c = dict(rp.COLORS[a.theme])
    # grey for rats not in the arena: the light grid grey is too faint on white
    c["absent"] = c["grid"] if a.theme == "dark" else "#c4c4c4"
    wins = net["windows"]
    # edge scale from every window, so a day range is drawn on the same scale as the full video
    allw = [w for win in wins for w in win[lay]["weights"].values()]
    scale = float(np.percentile(allw, 95))
    if a.days:
        lo_d, hi_d = a.days
        wins = [w for w in wins if lo_d <= rp.day_index(w["date"]) <= hi_d]
        if not wins:
            raise SystemExit(f"no windows on days {lo_d}..{hi_d}")
    if a.out is None:
        tag = f"_days{a.days[0]:+d}_{a.days[1]:+d}" if a.days else ""
        tag += "_light" if a.theme == "light" else ""
        tag += "_mode" if a.positions == "mode" else ""
        a.out = rp.OUT / f"proximity_network{tag}.mp4"
    n_w = len(wins)
    if a.positions == "mode":
        mp = rp._load(rp.CACHE / "mode_xy.pkl")
        if mp is None:
            raise SystemExit("run: python -m analysis.proximity_network.run_proximity_network "
                             "positions")
        # same rats as median_xy, so who is drawn does not change, only where
        wins = [dict(w, median_xy={n: mp["mode_xy"][w["movie"]][n] for n in w["median_xy"]
                                   if n in mp["mode_xy"].get(w["movie"], {})})
                for w in wins]
    rats = sorted(g, key=lambda n: (g[n], n))
    circle = {n: np.array(v) for n, v in pn.circle_layout(rats, g).items()}
    day = np.array([rp.day_index(w["date"]) for w in wins])
    Q = np.array([w[lay]["Q"] for w in wins])
    Qlo = np.array([w[lay]["Q_null_lo"] for w in wins])
    Qhi = np.array([w[lay]["Q_null_hi"] for w in wins])
    cs = np.array([w[lay]["cross_share"] for w in wins])
    ce = np.array([w[lay]["cross_expected"] for w in wins])
    merge_x = float(np.argmax(day >= 0)) - 0.5
    door_t = wallres["door_open_unix"]

    plt.rcParams.update({"font.size": 11, "text.color": c["ink"], "axes.labelcolor": c["ink"],
                         "xtick.color": c["ink2"], "ytick.color": c["ink2"],
                         "axes.edgecolor": c["ink2"]})
    fig = plt.figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI, facecolor=c["bg"])
    fig.text(0.02, 0.955, "Cohort 7: who spends time near whom, before and after the two "
             "groups merge", fontsize=19, fontweight="bold", color=c["ink"])
    fig.text(0.02, 0.925, "Edge = fraction of a 2.5-h window two rats spent within 1.5 body "
             "lengths (APT tracking).  Rats sit at their "
             + ("most-visited spot" if a.positions == "mode" else "median position")
             + " in the window (nudged apart where they overlap).",
             fontsize=11.5, color=c["ink2"])

    # arena
    ax_a = fig.add_axes([0.02, 0.405, 0.66, 0.66 * W_PX / H_PX / (ARENA_W / ARENA_H)])
    def prep_bg(gray):
        gray = cv2.resize(gray, (af.OUT_W, af.OUT_H), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(gray, (0, 0), 1.5)   # less texture: clearer marks, smaller file
        gray = gray.astype(np.float32)
        # dark: dimmed photo; light: photo washed out toward white, so marks stay on top
        return gray * 0.42 if a.theme == "dark" else 255 * 0.6 + gray * 0.4

    static = cv2.imread(str(rp.OUT / "arena_frame.png"), cv2.IMREAD_GRAYSCALE)
    static = prep_bg(static) if static is not None else None
    bgs = [static] * n_w
    if a.background == "median":
        movies = af.tracked_movies()
        for i, w in enumerate(wins):
            im = af.window_frame(movies, w["movie"])
            if im is not None:
                bgs[i] = prep_bg(im)
        n_real = sum(b is not static for b in bgs)
        print(f"background: median frames for {n_real} of {n_w} windows", flush=True)
    bg_img = None
    if bgs[0] is not None:
        bg_img = ax_a.imshow(bgs[0], cmap="gray", vmin=0, vmax=255,
                             extent=[0, ARENA_W, ARENA_H, 0], interpolation="bilinear")
    ax_a.set_xlim(0, ARENA_W)
    ax_a.set_ylim(ARENA_H, 0)
    ax_a.axis("off")
    # drawn vertical, at the x where the fitted wall crosses the arena's mid-height
    # (display only: the fitted line tilts by ~2 deg, within the wall's own thickness)
    wl = wallres["wall"]
    x_wall = -(wl["b"] + wl["w"][1] * ARENA_H / 2) / wl["w"][0]
    seg = np.array([[x_wall, 0.0], [x_wall, ARENA_H]])
    (wall_line,) = ax_a.plot(seg[:, 0], seg[:, 1], color=c["ink"], lw=2.0, alpha=0.8)
    wall_txt = ax_a.text(seg[:, 0].mean() + 40, ARENA_H - 60, "", color=c["ink"], fontsize=11,
                         ha="left", va="bottom")
    edges_a = LineCollection([], capstyle="round", zorder=2)
    ax_a.add_collection(edges_a)
    nodes_a = ax_a.scatter([], [], s=520, edgecolors=c["bg"], linewidths=1.5, zorder=3)
    labels_a = {n: ax_a.text(0, 0, n.replace("rat", ""), ha="center", va="center",
                             fontsize=9, color="#ffffff", fontweight="bold", zorder=4,
                             visible=False) for n in rats}

    # circle graph
    ax_g = fig.add_axes([0.705, 0.40, 0.27, 0.27 * W_PX / H_PX])
    ax_g.set_xlim(-1.3, 1.3)
    ax_g.set_ylim(-1.3, 1.3)
    ax_g.set_aspect("equal")
    ax_g.axis("off")
    edges_g = LineCollection([], capstyle="round", zorder=1)
    ax_g.add_collection(edges_g)
    xy_c = np.array([circle[n] for n in rats])
    nodes_g = ax_g.scatter(xy_c[:, 0], xy_c[:, 1], s=900, edgecolors=c["bg"], linewidths=1.5,
                           zorder=2)
    for n in rats:
        ax_g.text(*circle[n], n.replace("rat", ""), ha="center", va="center", fontsize=11,
                  color="#ffffff", fontweight="bold", zorder=3)
    ax_g.text(-1.0, 1.22, "group A", color=c["A"], fontsize=13, ha="center", fontweight="bold")
    ax_g.text(1.0, 1.22, "group B", color=c["B"], fontsize=13, ha="center", fontweight="bold")

    # info panel
    t_day = fig.text(0.71, 0.33, "", fontsize=24, fontweight="bold", color=c["ink"])
    t_time = fig.text(0.71, 0.295, "", fontsize=14, color=c["ink2"])
    t_phase = fig.text(0.71, 0.25, "", fontsize=16, fontweight="bold")
    t_vals = fig.text(0.71, 0.17, "", fontsize=13, color=c["ink"], linespacing=1.6)
    fig.text(0.71, 0.095, "Edges:  ", fontsize=12, color=c["ink2"])
    fig.text(0.755, 0.095, "within A", fontsize=12, color=c["A"], fontweight="bold")
    fig.text(0.815, 0.095, "within B", fontsize=12, color=c["B"], fontweight="bold")
    fig.text(0.875, 0.095, "between groups", fontsize=12, color=c["cross"], fontweight="bold")
    fig.text(0.71, 0.04, "Grey: not in the arena (621 and 633 removed before the merge;\n"
             "615 lost its implant on day 0 and is not tracked after).\n"
             + ("Background: the window's median video frame (moving rats average out)."
                if a.background == "median" else
                "Days 12, 15, 19, 22 are reserved for neural tests; tracking only."),
             fontsize=8.5, color=c["ink2"], va="center", linespacing=1.4)

    # timeline strips
    def strip(rect, y, label, ylim):
        ax = fig.add_axes(rect, facecolor=c["bg"])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(-0.5, n_w - 0.5)
        ax.set_ylim(*ylim)
        ax.set_ylabel(label, fontsize=11)
        ax.axvline(merge_x, color=c["cross"], lw=1.5, ls="--")
        for k in np.flatnonzero(np.diff(day)) + 0.5:
            ax.axvline(k, color=c["grid"], lw=0.8)
        ax.plot(np.arange(n_w), y, color=c["ink2"], lw=1.2, alpha=0.35)
        (live,) = ax.plot([], [], color=c["ink"], lw=2.2)
        cur = ax.axvline(0, color=c["ink"], lw=1.2)
        ax.tick_params(labelsize=9)
        return ax, live, cur

    ax_q, live_q, cur_q = strip([0.055, 0.215, 0.625, 0.135], Q, "Group modularity",
                                (min(-0.05, np.nanmin(Qlo)), max(0.55, np.nanmax(Q) + 0.03)))
    ax_q.fill_between(np.arange(n_w), Qlo, Qhi, color=c["grid"], lw=0, zorder=0)
    ax_q.text(n_w - 1, np.nanmax(Qhi), "random split 95%", color=c["ink2"], fontsize=8,
              ha="right", va="bottom")
    ax_q.set_xticks([])
    ax_s, live_s, cur_s = strip([0.055, 0.06, 0.625, 0.135], cs, "Between-group\nshare",
                                (0, 0.75))
    ax_s.plot(np.arange(n_w), ce, color=c["cross"], lw=1.2, ls=":")
    ax_s.text(n_w - 1, np.nanmax(ce) + 0.02, "random mixing", color=c["cross"], fontsize=8,
              ha="right", va="bottom")
    centres, labs = [], []
    for d in np.unique(day):
        idx = np.flatnonzero(day == d)
        centres.append(idx.mean())
        labs.append(f"{d:+d}")
    ax_s.set_xticks(centres)
    ax_s.set_xticklabels(labs)
    ax_s.set_xlabel("Day relative to merge", fontsize=11)
    ax_q.text(merge_x + 2, ax_q.get_ylim()[1] * 0.92, "door opens", color=c["cross"],
              fontsize=10, va="top")

    # frame schedule: (step, fraction) with holds at the start of the merge day and the end
    sched = []
    hold = int(round(a.hold_s * a.fps))
    for k in range(n_w - 1):
        sched += [(k, i / a.frames_per_step) for i in range(a.frames_per_step)]
    sched += [(n_w - 1, 0.0)] * hold
    if a.max_frames:
        sched = sched[:a.max_frames]
    if a.preview:
        sched = [(int(k), 0.0) for k in a.preview.split(",")]

    a.out.parent.mkdir(parents=True, exist_ok=True)
    writer, codec = (None, "png") if a.preview else _open_writer(
        a.out, a.fps, (a.codec,) + tuple(c for c in ("mp4v", "avc1") if c != a.codec))
    print(f"{len(sched)} frames, {len(sched) / a.fps:.0f} s, codec {codec}, layer {lay}",
          flush=True)
    try:
        for fi, (k, f) in enumerate(sched):
            k2 = min(k + 1, n_w - 1)
            w0, w1 = wins[k], wins[k2]
            keep = {}
            for n, d0 in FADE_FROM_DAY.items():
                v0, v1 = float(day[k] < d0), float(day[k2] < d0)
                keep[n] = (1 - f) * v0 + f * v1
            weights = _interp_weights(w0[lay]["weights"], w1[lay]["weights"], f)
            weights = {pr: w * keep.get(pr[0], 1.0) * keep.get(pr[1], 1.0)
                       for pr, w in weights.items()}
            weights = {pr: w for pr, w in weights.items() if w > 0}
            pos = _interp_pos(w0["median_xy"], w1["median_xy"], f)
            pos = _spread({n: v for n, v in pos.items() if keep.get(n, 1.0) > 0}, NODE_MIN_D)
            t_now = (1 - f) * w0["t_mid"] + f * w1["t_mid"]
            xk = k + f

            # edges (drawn weakest first, so strong edges sit on top)
            arena = {"segs": [], "w": [], "c": []}
            graph = {"segs": [], "w": [], "c": []}
            for (r1, r2), w in sorted(weights.items(), key=lambda kv: kv[1]):
                if not np.isfinite(w) or w <= 0.002:
                    continue
                s = min(w / scale, 1.0)
                col = to_rgba(c["cross"] if g[r1] != g[r2] else c[g[r1]], 0.12 + 0.88 * s)
                graph["segs"].append([circle[r1], circle[r2]])
                graph["w"].append(0.3 + 9.0 * s)
                graph["c"].append(col)
                if r1 in pos and r2 in pos:          # arena: both rats need a position
                    arena["segs"].append([pos[r1], pos[r2]])
                    arena["w"].append(0.3 + 9.0 * s)
                    arena["c"].append(col)
            for coll, d in ((edges_a, arena), (edges_g, graph)):
                coll.set_segments(d["segs"])
                coll.set_linewidths(d["w"])
                coll.set_colors(d["c"])

            present = [n for n in rats if n in pos]
            nodes_a.set_offsets(np.array([pos[n] for n in present]) if present
                                else np.zeros((0, 2)))
            nodes_a.set_facecolors([to_rgba(c[g[n]], keep.get(n, 1.0)) for n in present])
            nodes_a.set_edgecolors([to_rgba(c["bg"], keep.get(n, 1.0)) for n in present])
            for n in rats:
                labels_a[n].set_visible(n in pos)
                if n in pos:
                    labels_a[n].set_position(pos[n])
                    labels_a[n].set_alpha(keep.get(n, 1.0))
            active = {r for pr in weights for r in pr}

            def node_colour(n):
                if n not in active:
                    return to_rgba(c["absent"])
                kn = keep.get(n, 1.0)                # blend toward grey while fading
                return tuple(kn * x + (1 - kn) * y
                             for x, y in zip(to_rgba(c[g[n]]), to_rgba(c["absent"])))
            nodes_g.set_facecolors([node_colour(n) for n in rats])

            if bg_img is not None and bgs[k] is not None and bgs[k2] is not None:
                bg_img.set_data(bgs[k] if f == 0 or bgs[k] is bgs[k2]
                                else (1 - f) * bgs[k] + f * bgs[k2])

            opened = np.isfinite(door_t) and t_now >= door_t
            wall_line.set_linestyle((0, (4, 4)) if opened else "-")
            wall_line.set_alpha(0.45 if opened else 0.85)
            wall_txt.set_text("door open" if opened else "wall, door closed")

            dnow = rp.day_index(w0["date"] if f < 0.5 else w1["date"])
            date = w0["date"] if f < 0.5 else w1["date"]
            lt = rp.local_time(t_now)
            t_day.set_text(f"Day {dnow:+d}   ({int(date[6:])} Dec 2025)")
            t_time.set_text(f"window centred on {lt.strftime('%H:%M')}")
            if dnow < 0:
                t_phase.set_text("Before the merge: groups apart")
                t_phase.set_color(c["ink2"])
            else:
                t_phase.set_text("After the merge: one arena")
                t_phase.set_color(c["cross"])
            qv = (1 - f) * Q[k] + f * Q[k2]
            sv = (1 - f) * cs[k] + f * cs[k2]
            ev = (1 - f) * ce[k] + f * ce[k2]
            t_vals.set_text(f"Group modularity  {qv:5.2f}\n"
                            f"Between-group share  {sv * 100:4.0f}%   (random {ev * 100:.0f}%)")

            n_live = int(np.floor(xk)) + 1
            xs = np.arange(n_live)
            live_q.set_data(xs, Q[:n_live])
            live_s.set_data(xs, cs[:n_live])
            cur_q.set_xdata([xk, xk])
            cur_s.set_xdata([xk, xk])

            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            if writer is None:
                still = a.out.with_name(f"{a.out.stem}_step{k:03d}.png")
                cv2.imwrite(str(still), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR))
                print(f"  wrote {still}", flush=True)
                continue
            writer.write(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR))
            if fi % 200 == 0:
                print(f"  frame {fi}/{len(sched)}", flush=True)
    finally:
        if writer is not None:
            writer.release()
        plt.close(fig)
    if not a.preview:
        print(f"wrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

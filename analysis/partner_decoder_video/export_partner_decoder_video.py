"""'Who is it?' - a live partner-decoder video over rat631's arena footage (talk closing slide).

At each encounter in the 09:55-10:50 window it shows the partner the decoder guesses from
rat631's neurons (an **out-of-fold** prediction from ``partner_decoder.py``), the partner who
was actually there, and a running score against the whole-block majority-class baseline.

Inputs (no share access):
* the arena prepare cache of ``export_arena_video.py``
  (``results/trajectory_exports/cache/arena_rat631_20251216_094334_0955-1050_50x_30fps.pkl``):
  video frames, tracks, partner palette;
* the Part-1 outputs ``results/partner_decoder_video/oof_rat631_20251216_094334.pkl`` and
  ``summary.json``.

``prepare`` builds the encounter table and writes every on-screen number into
``summary.json['video']``; ``render`` draws only from those, so the video and the JSON agree.

    python -m analysis.partner_decoder_video.partner_decoder            # Part 1, first
    python -m analysis.partner_decoder_video.export_partner_decoder_video --preview 0,600,1400,1979,2099
    python -m analysis.partner_decoder_video.export_partner_decoder_video
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis.trajectory_exports import export_arena_video as av  # noqa: E402
from analysis.partner_decoder_video import partner_decoder as pdec  # noqa: E402

OUT = pdec.OUT
CACHE = OUT / "cache"
WALL = "-".join(pdec.VIDEO_WALL)                 # '09:55-10:50'
END_S = 4.0                                      # hold on the final frame at the end
BAR_EASE = 6                                     # frames for the probability bars to ease in
FLASH = av.POP_FRAMES                            # frames the encounter line fades over
CAVEAT = "Caveat: guesses fail for partners rarely met at that time of day."
TRAIL_S = 60.0                                   # rat631's recent trail (recording s)
LOG_ROWS = 6
MIN_PT = 13                                      # 13 pt = 18 px at 100 dpi

THEME_EXTRA = {
    "light": {"good": "#1e8e3e", "bad": "#d32f2f", "panel": "#f5f5f5", "dim": 0.90},
    "dark": {"good": "#3ccf6a", "bad": "#ff5b5b", "panel": "#242424", "dim": 0.90},
}


def _arena_cache(speed: float, fps: int) -> Path:
    return av._cache_path(pdec.ANIMAL, pdec.SESSION, 0.0, speed, fps, WALL)


def _prep_path(speed: float, fps: int) -> Path:
    return CACHE / f"partner_video_rat{pdec.ANIMAL}_{WALL.replace(':', '')}_{speed:g}x_{fps}fps.pkl"


def _local(unix_s: float) -> str:
    return pd.Timestamp(unix_s, unit="s", tz="UTC").tz_convert(av.TZ).strftime("%H:%M:%S")


def pct(x: float, nd: int = 1) -> str:
    """'47.7 %' (space before %, as on the slides)."""
    return f"{100 * x:.{nd}f} %"


def confusion(true, pred, classes) -> np.ndarray:
    """Counts, rows = actual partner, columns = predicted partner, in ``classes`` order."""
    ix = {c: i for i, c in enumerate(classes)}
    m = np.zeros((len(classes), len(classes)), int)
    for t, p in zip(true, pred):
        m[ix[t], ix[p]] += 1
    return m


def fmt_p(p: float, n_shuffles: int) -> str:
    """On-screen p-value; at the add-one floor say so instead of rounding toward 0."""
    if np.isclose(p, 1.0 / (n_shuffles + 1)):
        return f"p = {p:.3f} (the smallest possible with {n_shuffles:,} shuffles)"
    return f"p = {p:.3f}"


# --------------------------------------------------------------------------
# prepare
# --------------------------------------------------------------------------
def prepare(speed: float = 50.0, fps: int = 30) -> Path:
    arena = _arena_cache(speed, fps)
    with open(arena, "rb") as fh:
        A = pickle.load(fh)
    with open(OUT / f"oof_rat{pdec.ANIMAL}_{pdec.SESSION}.pkl", "rb") as fh:
        D = pickle.load(fh)
    S = D["summary"]
    M = A["meta"]
    t0, t1 = M["t0"], M["t1"]
    w = S["video_window"]
    if abs(t0 - w["t0_ephys"]) > 1 or abs(t1 - w["t1_ephys"]) > 1:
        raise SystemExit(f"arena window [{t0}, {t1}] != Part 1 window "
                         f"[{w['t0_ephys']}, {w['t1_ephys']}]")
    if M["n_units"] != S["n_cells"]:
        raise SystemExit(f"arena cache has {M['n_units']} units, Part 1 used {S['n_cells']}")
    if M["n_event_rows"] != S["event_file_rows"]:
        raise SystemExit("arena cache and Part 1 used different event files")

    focal = M["focal"]
    classes = [str(c) for c in D["classes"]]
    t = np.asarray(D["event_t_ephys"], float)
    inwin = np.flatnonzero((t >= t0) & (t <= t1) & np.isin(D["y_true"], classes))
    F = A["tracks"][focal]
    j, ok = av.nearest_index(F["t"], t[inwin], av.EVENT_SNAP_S)
    shown = inwin[ok]
    n_skipped = int((~ok).sum())
    T = A["frames"]["T"]
    rows = []
    for k, i in enumerate(shown):
        jf, _ = av.nearest_index(F["t"], [t[i]], av.EVENT_SNAP_S)
        true = str(D["y_true"][i])
        ox = oy = np.nan
        if true in A["tracks"]:
            tr = A["tracks"][true]
            jo, oko = av.nearest_index(tr["t"], [t[i]], av.EVENT_SNAP_S)
            if oko[0]:
                ox, oy = float(tr["x"][jo[0]]), float(tr["y"][jo[0]])
        rows.append({"k": k + 1, "idx": int(i), "t": float(t[i]),
                     "frame": int(np.searchsorted(T, t[i], side="left")),
                     "clock": _local(float(D["event_t_unix"][i])),
                     "true": true, "pred": str(D["y_pred"][i]),
                     "correct": bool(D["y_pred"][i] == D["y_true"][i]),
                     "proba": np.asarray(D["proba"][i], float),
                     "fx": float(F["x"][jf[0]]), "fy": float(F["y"][jf[0]]), "ox": ox, "oy": oy})
    ev = pd.DataFrame(rows)
    ev["frame"] = ev["frame"].clip(upper=M["n_frames"] - 1)
    ev["n_correct"] = ev["correct"].cumsum()
    ev["cum_acc"] = ev["n_correct"] / ev["k"]
    n, nc = int(len(ev)), int(ev["correct"].sum())

    ns = S["n_shuffles"]
    video = {
        "arena_cache": str(arena), "speed": speed, "fps": fps, "wall": WALL,
        "n_main_frames": int(M["n_frames"]), "n_end_frames": int(round(END_S * fps)),
        "n_window_events_in_class_set": int(inwin.size),
        "n_shown": n, "n_skipped_no_tracked_frame": n_skipped,
        "event_snap_s": av.EVENT_SNAP_S,
        "n_without_partner_position": int(ev["ox"].isna().sum()),
        "n_correct_shown": nc, "accuracy_shown": nc / n if n else float("nan"),
        "score_text_final": f"Correct: {nc} / {n} ({pct(nc / n, 0)})" if n else "",
        "baseline_line": S["majority_class_baseline"], "baseline_line_source": "whole block",
        "chance_line": S["chance_1_over_n"],
        "footer": ("Out-of-fold predictions: the decoder never saw the encounter it is guessing"
                   f"  ·  shrinkage LDA on {S['n_cells']} quality units, 0–1.5 s after onset  ·  "
                   f"events: {Path(S['event_file']).name} ({S['event_file_rows']} rows)"),
        "train_span_clock": [_local(float(np.min(D["event_t_unix"]))),
                             _local(float(np.max(D["event_t_unix"])))],
        "hold_s": END_S,
        "confusion_classes": classes,
        "confusion_final_rows_actual_cols_predicted": confusion(ev["true"], ev["pred"],
                                                                classes).tolist(),
    }
    summary_path = OUT / "summary.json"
    with open(summary_path) as fh:
        js = json.load(fh)
    js["video"] = video
    with open(summary_path, "w") as fh:
        json.dump(js, fh, indent=2)

    prep = {"summary": S, "video": video, "events": ev, "classes": classes,
            "arena_cache": str(arena)}
    path = _prep_path(speed, fps)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(prep, fh)
    print(f"{inwin.size} window encounters in the class set; {n} shown, {n_skipped} skipped "
          f"(no tracked {focal} frame within {av.EVENT_SNAP_S:g} s); "
          f"{video['n_without_partner_position']} without a partner position", flush=True)
    print(f"shown: {nc}/{n} correct; wrote {path} and summary.json['video']", flush=True)
    return path


# --------------------------------------------------------------------------
# render
# --------------------------------------------------------------------------
def _ffmpeg() -> Optional[str]:
    import shutil
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def render(prep_path: Path, out: Path, preview: Optional[List[int]] = None,
           theme: str = "light") -> None:
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Rectangle

    with open(prep_path, "rb") as fh:
        P = pickle.load(fh)
    with open(P["arena_cache"], "rb") as fh:
        A = pickle.load(fh)
    S, V, EV, classes = P["summary"], P["video"], P["events"], P["classes"]
    M, FR, TR = A["meta"], A["frames"], A["tracks"]
    focal = M["focal"]
    n_main, n_end, fps = V["n_main_frames"], V["n_end_frames"], V["fps"]
    n_total = n_main + n_end
    c = dict(av.THEMES[theme], **THEME_EXTRA[theme])
    pal = {n: (c["slots"][av.SLOTS.index(h)] if h in av.SLOTS else c["other"])
           for n, h in M["palette"].items()}

    def col(name):
        return pal.get(name, c["other"])

    halo = [patheffects.withStroke(linewidth=3.5, foreground=c["halo"])] if c["halo"] else None
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": MIN_PT,
                         "text.color": c["ink"], "axes.labelcolor": c["ink"],
                         "xtick.color": c["ink2"], "ytick.color": c["ink2"],
                         "axes.edgecolor": c["grid"], "xtick.labelsize": MIN_PT,
                         "ytick.labelsize": MIN_PT})
    GLYPH = "DejaVu Sans"                       # Arial has no check/cross glyphs
    W, H = av.W_PX, av.H_PX
    fig = plt.figure(figsize=(W / av.DPI, H / av.DPI), dpi=av.DPI, facecolor=c["bg"])

    # ---- title bar ---------------------------------------------------------------------
    fig.text(0.012, 0.955, f"Who is it? Decoding the partner from {focal}'s neurons",
             fontsize=28, fontweight="bold", va="center")
    clock = fig.text(0.988, 0.962, "", fontsize=30, fontweight="bold", ha="right", va="center",
                     family=["Consolas", "DejaVu Sans Mono"])
    fig.text(0.988, 0.922, f"{M['speed']:g}× speed", fontsize=16, color=c["ink2"], ha="right",
             va="center")

    # ---- arena -------------------------------------------------------------------------
    aw = 0.60
    ah = aw * W / H * av.ARENA_H / av.ARENA_W
    ay = 0.895 - ah
    ax = fig.add_axes([0.012, ay, aw, ah])
    ax.set_facecolor(c["arena_bg"])
    blank = np.full((int(av.FRAME_W * av.ARENA_H / av.ARENA_W), av.FRAME_W, 3), 255, np.uint8)
    im = ax.imshow(blank, extent=[0, av.ARENA_W, av.ARENA_H, 0], interpolation="bilinear",
                   zorder=0)
    ax.set_xlim(0, av.ARENA_W)
    ax.set_ylim(av.ARENA_H, 0)
    ax.axis("off")
    F = TR[focal]
    others = sorted(n for n in TR if n != focal)
    trail_lc = LineCollection([], linewidths=3.0, zorder=4, capstyle="round")
    ax.add_collection(trail_lc)
    rats_sc = ax.scatter([], [], s=150, edgecolors=c["mark_edge"], linewidths=1.2, zorder=6)
    rat_lab = {n: ax.text(0, 0, n.replace("rat", ""), fontsize=MIN_PT, fontweight="bold",
                          color=c["arena_ink"], zorder=7, visible=False, path_effects=halo)
               for n in others}
    flash_lc = LineCollection([], zorder=5, capstyle="round")
    ax.add_collection(flash_lc)
    ring = ax.scatter([], [], s=520, facecolors="none", edgecolors=c["accent"], linewidths=3,
                      zorder=8)
    if halo:
        ring.set_path_effects([patheffects.withStroke(linewidth=5.5, foreground=c["halo"])])
    focal_lab = ax.text(0, 0, focal, fontsize=15, fontweight="bold", color=c["accent"],
                        zorder=9, visible=False, path_effects=halo)
    acc_rgb = np.array(to_rgba(c["accent"]))

    n_cls = S["n_classes"]
    n_show = V["n_shown"]

    # ---- under the arena: running score, partner ticks, cumulative accuracy ----------------
    px0, px1 = 0.052, 0.012 + aw                 # plot spans the arena's width
    score = fig.text(0.012, ay - 0.035, "", fontsize=24, fontweight="bold", va="center")
    axt = fig.add_axes([px0, 0.33, px1 - px0, 0.035], facecolor=c["bg"])
    axs = fig.add_axes([px0, 0.10, px1 - px0, 0.22], facecolor=c["bg"], sharex=axt)
    axs.set_xlim(0.5, n_show + 0.5)
    axt.set_ylim(0, 1)
    axt.axis("off")
    axt.text(0, 0.5, "actual\npartner", transform=axt.transAxes, fontsize=MIN_PT,
             color=c["ink2"], ha="right", va="center", linespacing=1.0)
    tick_lc = LineCollection([], linewidths=6, capstyle="butt")
    axt.add_collection(tick_lc)
    tick_rgba = np.array([to_rgba(col(o)) for o in EV["true"]])
    axs.set_ylim(0, 1)
    axs.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axs.set_yticklabels(["0", "25", "50", "75", "100"])
    axs.set_ylabel("% correct so far", fontsize=MIN_PT)
    axs.set_xlabel("encounter", fontsize=MIN_PT, labelpad=1)
    axs.grid(axis="y", color=c["grid"], lw=0.8)
    for s_ in ("top", "right"):
        axs.spines[s_].set_visible(False)
    bl, ch = V["baseline_line"], V["chance_line"]
    axs.axhline(bl, color=c["ink2"], lw=1.6, ls=(0, (6, 4)))
    axs.axhline(ch, color=c["ink2"], lw=1.6, ls=(0, (2, 3)))
    axs.text(n_show + 0.5, bl + 0.015, f"majority-class baseline {pct(bl)}", fontsize=MIN_PT,
             color=c["ink2"], ha="right", va="bottom")
    axs.text(n_show + 0.5, ch - 0.015, f"chance (1/{n_cls}) {pct(ch)}", fontsize=MIN_PT,
             color=c["ink2"], ha="right", va="top")
    (acc_line,) = axs.plot([], [], color=c["ink"], lw=2.4)
    acc_dot = axs.scatter([], [], s=60, color=c["ink"], zorder=5)

    # ---- right column: guess card --------------------------------------------------------
    rx = 0.64
    fig.patches.append(Rectangle((rx - 0.008, 0.535), 0.36, 0.37, transform=fig.transFigure,
                                 facecolor=c["panel"], edgecolor="none", zorder=-1))
    card_head = fig.text(rx, 0.88, "", fontsize=18, color=c["ink2"], va="center")
    say_lab = fig.text(rx, 0.838, "Neurons say:", fontsize=22, va="center")
    say_chip = Rectangle((rx + 0.115, 0.826), 0.014, 0.024, transform=fig.transFigure,
                         visible=False, edgecolor=c["mark_edge"], lw=0.8)
    fig.patches.append(say_chip)
    say_txt = fig.text(rx + 0.135, 0.838, "", fontsize=24, fontweight="bold", va="center")
    act_lab = fig.text(rx, 0.795, "Actually:", fontsize=22, va="center")
    act_chip = Rectangle((rx + 0.115, 0.783), 0.014, 0.024, transform=fig.transFigure,
                         visible=False, edgecolor=c["mark_edge"], lw=0.8)
    fig.patches.append(act_chip)
    act_txt = fig.text(rx + 0.135, 0.795, "", fontsize=24, fontweight="bold", va="center")
    mark = fig.text(0.955, 0.815, "", fontsize=80, fontweight="bold", ha="center", va="center",
                    family=GLYPH)
    axb = fig.add_axes([rx + 0.07, 0.6, 0.265, 0.125], facecolor=c["panel"])
    yb = np.arange(len(classes))[::-1].astype(float)
    bars = axb.barh(yb, np.zeros(len(classes)), height=0.72,
                    color=[col(n) for n in classes], edgecolor=c["ink"], linewidth=0)
    axb.set_yticks(yb)
    axb.set_yticklabels(classes, fontsize=MIN_PT)
    axb.tick_params(axis="y", length=0, colors=c["ink"], pad=3)
    axb.set_xlim(0, 1.0)
    axb.set_ylim(-0.6, len(classes) - 0.4)
    axb.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    axb.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    axb.tick_params(axis="x", length=3, colors=c["ink2"], pad=2)
    axb.grid(axis="x", color=c["grid"], lw=0.8)
    axb.set_axisbelow(True)
    for s_ in ("top", "right", "left"):
        axb.spines[s_].set_visible(False)
    axb.spines["bottom"].set_color(c["ink2"])
    axb.set_xlabel("predicted probability (LDA, not calibrated)", fontsize=MIN_PT,
                   color=c["ink2"], labelpad=1)
    axb.set_title("decoder's probability for each partner (outline = actual)", fontsize=MIN_PT,
                  color=c["ink2"], loc="left", pad=4)

    # ---- right column: confusion matrix, filled in as encounters happen ------------------
    from matplotlib.colors import LinearSegmentedColormap
    nk = len(classes)
    cix = {n: i for i, n in enumerate(classes)}
    ev_ti = np.array([cix[n] for n in EV["true"]])
    ev_pi = np.array([cix[n] for n in EV["pred"]])
    final_cm = confusion(EV["true"], EV["pred"], classes)
    cm_vmax = max(int(final_cm.max()), 1)
    cm_cmap = LinearSegmentedColormap.from_list("cm", ["#e6effa", "#1c4f99"])
    cm_cmap.set_bad(c["bg"])
    fig.text(rx, 0.505, "Confusion matrix: encounters so far (diagonal = correct)",
             fontsize=MIN_PT + 2, fontweight="bold", va="center")
    axm = fig.add_axes([rx + 0.085, 0.045, 0.205, 0.36], facecolor=c["bg"])
    cm_img = axm.imshow(np.full((nk, nk), np.nan), cmap=cm_cmap, vmin=0, vmax=cm_vmax,
                        interpolation="nearest", aspect="auto")
    axm.set_xticks(range(nk))
    axm.set_yticks(range(nk))
    short = [n.replace("rat", "") for n in classes]
    axm.set_xticklabels(short, fontsize=MIN_PT + 1)
    axm.set_yticklabels(short, fontsize=MIN_PT + 1)
    axm.xaxis.tick_top()
    axm.xaxis.set_label_position("top")
    axm.tick_params(length=0, colors=c["ink"], pad=16)
    fig.text(rx + 0.085 + 0.205 / 2, 0.468, "neurons say", fontsize=MIN_PT + 1, ha="center",
             va="center")
    axm.set_ylabel("actually", fontsize=MIN_PT + 1, labelpad=4)
    for k_ in range(nk + 1):
        axm.axhline(k_ - 0.5, color=c["grid"], lw=1)
        axm.axvline(k_ - 0.5, color=c["grid"], lw=1)
    for s_ in axm.spines.values():
        s_.set_visible(False)
    for k_, n in enumerate(classes):                 # colour chips by the labels
        for xy in ((-0.5 - 0.34, k_ - 0.17), (k_ - 0.17, -0.5 - 0.34)):
            axm.add_patch(Rectangle(xy, 0.34 if xy[0] < -0.5 else 0.34, 0.34,
                                    facecolor=col(n), edgecolor=c["mark_edge"], lw=0.6,
                                    clip_on=False))
        axm.add_patch(Rectangle((k_ - 0.5, k_ - 0.5), 1, 1, facecolor="none",
                                edgecolor=c["ink"], lw=1.6, zorder=3))
    cm_txt = [[axm.text(j_, i_, "", ha="center", va="center", fontsize=17, fontweight="bold",
                        zorder=4) for j_ in range(nk)] for i_ in range(nk)]
    cm_new = Rectangle((-0.5, -0.5), 1, 1, facecolor="none", lw=0, zorder=5, visible=False)
    axm.add_patch(cm_new)

    fig.text(0.012, 0.014, V["footer"], fontsize=MIN_PT, color=c["ink2"], va="bottom")

    # ---- per-frame state ----------------------------------------------------------------
    ev_frame = EV["frame"].to_numpy(int)
    T_all = FR["T"]
    dT = (M["t1"] - M["t0"]) / (n_main - 1)

    def ease(x):
        x = float(np.clip(x, 0, 1))
        return 1 - (1 - x) ** 3

    def draw(fi: int) -> np.ndarray:
        fm = min(fi, n_main - 1)                 # the hold repeats the last main frame
        T = float(T_all[fm])
        jpg = FR["jpg"][fm]
        frame = cv2.imread(jpg) if jpg else None
        if frame is None:
            im.set_data(blank)
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32)
            mode, k_ = c["frame"]
            rgb = rgb * k_ if mode == "scale" else rgb * (1 - k_) + 255.0 * k_
            im.set_data(rgb.astype(np.uint8))

        # rat631: trail + ring
        a0 = int(np.searchsorted(F["t"], T - TRAIL_S))
        a1 = int(np.searchsorted(F["t"], T, side="right"))
        if a1 - a0 > 1:
            seg, st = av._segments(F["t"][a0:a1], F["x"][a0:a1], F["y"][a0:a1], av.MAX_GAP_S)
            rgba = np.tile(acc_rgb, (len(seg), 1))
            rgba[:, 3] = 0.15 + 0.75 * np.clip(1 - (T - st) / TRAIL_S, 0, 1)
            trail_lc.set_segments(seg)
            trail_lc.set_color(rgba)
        else:
            trail_lc.set_segments([])
        j, ok = av.nearest_index(F["t"], [T], av.MAX_GAP_S)
        if ok[0]:
            xy = (float(F["x"][j[0]]), float(F["y"][j[0]]))
            ring.set_offsets([xy])
            focal_lab.set_position((xy[0] + 80, xy[1] - 80))
            focal_lab.set_visible(True)
        else:
            ring.set_offsets(np.empty((0, 2)))
            focal_lab.set_visible(False)

        pos, cols = [], []
        for n in others:
            tr = TR[n]
            jj, okk = av.nearest_index(tr["t"], [T], av.MAX_GAP_S)
            if not okk[0]:
                rat_lab[n].set_visible(False)
                continue
            p = (float(tr["x"][jj[0]]), float(tr["y"][jj[0]]))
            pos.append(p)
            cols.append(col(n))
            rat_lab[n].set_position((p[0] + 55, p[1] - 55))
            rat_lab[n].set_visible(True)
        rats_sc.set_offsets(np.array(pos) if pos else np.empty((0, 2)))
        rats_sc.set_facecolors(cols if cols else "none")

        # encounters so far
        past = ev_frame <= fm
        n_past = int(past.sum())
        age = fm - ev_frame
        fl = past & (age < FLASH) & EV["ox"].notna().to_numpy()
        if fl.any():
            segs = np.stack([EV.loc[fl, ["fx", "fy"]].to_numpy(),
                             EV.loc[fl, ["ox", "oy"]].to_numpy()], axis=1)
            rgba = np.array([to_rgba(col(o)) for o in EV.loc[fl, "true"]])
            rgba[:, 3] = np.clip(1 - age[fl] / FLASH, 0, 1)
            flash_lc.set_segments(segs)
            flash_lc.set_color(rgba)
            flash_lc.set_linewidths(4.5)
        else:
            flash_lc.set_segments([])

        if n_past == 0:
            card_head.set_text("Waiting for the first encounter…")
            for t_ in (say_txt, act_txt, mark):
                t_.set_text("")
            say_chip.set_visible(False)
            act_chip.set_visible(False)
            for b in bars:
                b.set_width(0)
                b.set_linewidth(0)
            tick_lc.set_segments([])
            score.set_text(f"Correct: 0 / 0")
            acc_line.set_data([], [])
            acc_dot.set_offsets(np.empty((0, 2)))
        else:
            e = EV.iloc[n_past - 1]
            card_head.set_text(f"Encounter {e['k']}  ·  {e['clock']}")
            say_txt.set_text(e["pred"])
            act_txt.set_text(e["true"])
            say_chip.set_facecolor(col(e["pred"]))
            act_chip.set_facecolor(col(e["true"]))
            say_chip.set_visible(True)
            act_chip.set_visible(True)
            mark.set_text("✓" if e["correct"] else "✗")
            mark.set_color(c["good"] if e["correct"] else c["bad"])
            g = ease((fm - e["frame"] + 1) / BAR_EASE)
            for ci, b in enumerate(bars):
                b.set_width(float(e["proba"][ci]) * g)
                b.set_linewidth(3.0 if classes[ci] == e["true"] else 0)
            nc, k = int(e["n_correct"]), int(e["k"])
            score.set_text(f"Correct: {nc} / {k} ({pct(nc / k, 0)})")
            ks = EV["k"].to_numpy()[:n_past]
            acc_line.set_data(ks, EV["cum_acc"].to_numpy()[:n_past])
            acc_dot.set_offsets([[k, float(e["cum_acc"])]])
            tick_lc.set_segments([[(kk, 0.05), (kk, 0.95)] for kk in ks])
            tick_lc.set_color(tick_rgba[:n_past])

        cm = np.zeros((nk, nk))
        np.add.at(cm, (ev_ti[:n_past], ev_pi[:n_past]), 1)
        cm_img.set_data(np.where(cm > 0, cm, np.nan))
        for i_ in range(nk):
            for j_ in range(nk):
                v = int(cm[i_, j_])
                cm_txt[i_][j_].set_text(str(v) if v else "")
                cm_txt[i_][j_].set_color("#ffffff" if v > 0.55 * cm_vmax else c["ink"])
        if n_past:
            e = EV.iloc[n_past - 1]
            cm_new.set_xy((ev_pi[n_past - 1] - 0.5, ev_ti[n_past - 1] - 0.5))
            cm_new.set_edgecolor(c["good"] if e["correct"] else c["bad"])
            cm_new.set_linewidth(3.0 + 4.0 * np.exp(-(fm - e["frame"]) / 4.0))
            cm_new.set_visible(True)
        else:
            cm_new.set_visible(False)

        clock.set_text(_local(float(FR["unix"][fm])))

        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()

    # ---- output -------------------------------------------------------------------------
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        if preview:
            for fi in preview:
                if not 0 <= fi < n_total:
                    continue
                still = out.with_name(f"{out.stem}_frame{fi:04d}.png")
                cv2.imwrite(str(still), cv2.cvtColor(draw(fi), cv2.COLOR_RGB2BGR))
                print(f"  wrote {still}", flush=True)
            return
        exe = _ffmpeg()
        if exe is None:
            raise SystemExit("no ffmpeg (install imageio-ffmpeg or put ffmpeg on PATH)")
        poster_fi = int(round(n_total * 2 / 3))
        cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
               "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        print(f"{n_total} frames ({n_total / fps:.1f} s) -> {out}", flush=True)
        img = None
        for fi in range(n_total):
            if fi < n_main or img is None:
                img = draw(fi)                  # the hold repeats the last frame
            proc.stdin.write(img.tobytes())
            if fi == poster_fi:
                poster = out.with_name(f"{out.stem}_poster.png")
                cv2.imwrite(str(poster), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            if fi % 200 == 0:
                print(f"  frame {fi}/{n_total}", flush=True)
        proc.stdin.close()
        if proc.wait() != 0:
            raise SystemExit("ffmpeg failed")
        print(f"wrote {out}\nwrote {out.with_name(out.stem + '_poster.png')}", flush=True)
    finally:
        plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["prepare", "render", "all"], default="all")
    p.add_argument("--preview", default=None, metavar="I,J,...",
                   help="write PNG stills of these frames and stop (>= main frames = end card)")
    p.add_argument("--theme", choices=sorted(THEME_EXTRA), default="light")
    p.add_argument("--speed", type=float, default=50.0)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    prep = _prep_path(a.speed, a.fps)
    if a.stage in ("prepare", "all"):
        prepare(a.speed, a.fps)
    if a.stage in ("render", "all"):
        if not prep.exists():
            raise SystemExit(f"no prepared cache at {prep}; run --stage prepare first")
        out = a.out or OUT / (f"who_is_it_rat{pdec.ANIMAL}_{WALL.replace(':', '')}_{a.theme}_"
                              f"{a.speed:g}x_h264.mp4")
        preview = [int(x) for x in a.preview.split(",")] if a.preview else None
        render(prep, out, preview, a.theme)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

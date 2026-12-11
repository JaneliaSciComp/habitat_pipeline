"""Real arena images for the proximity network video: one median frame per 30-min chunk.

The positions live in the APT movie's pixel space (4696x2048, rectified and stitched), but
those movies exist only for six Dec-16 chunks. The raw 40 Hz recordings
(``<video>/social_videos/RatCity_<date>_<HHMM>_40Hz.mp4``, 2104x1684, spectrograms on top)
cover every chunk, so each arena half of a raw frame is mapped into APT space by its own
homography. The homographies are fitted once with SIFT matches between frame 100 of the raw
and the APT movie of 20251216_0859 (median error 0.2 px on both halves). The two halves are
joined at the fitted wall line; the strip at the wall repeats a little, where the views overlap.

Per chunk, ``N_FRAMES`` frames are sampled evenly over the chunk, warped and reduced to their
per-pixel median. The rats move, so the median mostly removes them and keeps the arena as it
was then: where objects had been pushed, bedding, the nest. The video takes the median of a
window's chunk medians. Some raw files are empty (262 bytes) or short; those chunks are skipped
or sampled over what is there.

Reading the reserved days (Dec 12, 15, 19, 22) reads behaviour video only, no ephys or events;
it is logged once per date to the lab notebook, like the tracking reads.

    python -m analysis.proximity_network.arena_frames --days -2 2
    python -m analysis.proximity_network.arena_frames            # every day, Dec 9-22
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis.proximity_network import run_proximity_network as rp  # noqa: E402

ARENA_W, ARENA_H = 4696, 2048          # APT pixel space
OUT_W = 1600                            # stored width; the video draws the arena ~1270 px wide
OUT_H = int(round(ARENA_H * OUT_W / ARENA_W))
N_FRAMES = 60                           # one frame every 30 s of a 30-min chunk
FIT_MOVIE, FIT_FRAME = "cohort7_20251216_0859", 100
FRAME_DIR = rp.CACHE / "arena_frames"
HOMOGRAPHY = rp.CACHE / "raw_to_apt.npz"


def _video_root() -> Path:
    cfg = json.loads((REPO / "config" / "default_paths.json").read_text())
    return Path(cfg["video"])


def raw_video(movie: str) -> Path:
    """``cohort7_20251216_0859`` -> ``<video>/social_videos/RatCity_20251216_0859_40Hz.mp4``."""
    stamp = movie.split("_", 1)[1]
    return _video_root() / "social_videos" / f"RatCity_{stamp}_40Hz.mp4"


def fit_homographies() -> Dict[str, np.ndarray]:
    """Raw-frame -> APT-frame homography for each arena half (cached)."""
    import cv2
    if HOMOGRAPHY.exists():
        z = np.load(HOMOGRAPHY)
        return {k: z[k] for k in ("L", "R", "x_seam")}
    raw_cap = cv2.VideoCapture(str(raw_video(FIT_MOVIE)))
    apt_cap = cv2.VideoCapture(str(_video_root() / "social_videos4APT" / f"{FIT_MOVIE}.avi"))
    raw_cap.set(cv2.CAP_PROP_POS_FRAMES, FIT_FRAME)
    apt_cap.set(cv2.CAP_PROP_POS_FRAMES, FIT_FRAME)
    ok1, raw = raw_cap.read()
    ok2, apt = apt_cap.read()
    if not (ok1 and ok2):
        raise SystemExit("could not read the frames the homographies are fitted on")
    rg = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    ag = cv2.cvtColor(apt, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(8000)
    mask = np.zeros_like(rg)
    mask[650:, :] = 255                     # the arena; the spectrograms are above it
    kr, dr = sift.detectAndCompute(rg, mask)
    out = {}
    for side, (x0, x1) in {"L": (0, 2150), "R": (2620, ARENA_W)}.items():
        m = np.zeros_like(ag)
        m[:, x0:x1] = 255
        ka, da = sift.detectAndCompute(ag, m)
        good = [p for p, q in cv2.BFMatcher().knnMatch(da, dr, k=2)
                if p.distance < 0.75 * q.distance]
        src = np.float32([kr[g.trainIdx].pt for g in good])
        dst = np.float32([ka[g.queryIdx].pt for g in good])
        h, inl = cv2.findHomography(src, dst, cv2.RANSAC, 8.0)
        keep = inl.ravel() == 1
        err = np.linalg.norm(cv2.perspectiveTransform(src[keep][None], h)[0] - dst[keep], axis=1)
        print(f"  homography {side}: {keep.sum()}/{len(good)} inliers, median error "
              f"{np.median(err):.2f} px", flush=True)
        out[side] = h
    wallres = rp._load(rp.CACHE / "wall.pkl")
    wl = wallres["wall"]
    out["x_seam"] = np.array(-(wl["b"] + wl["w"][1] * ARENA_H / 2) / wl["w"][0])
    HOMOGRAPHY.parent.mkdir(parents=True, exist_ok=True)
    np.savez(HOMOGRAPHY, **out)
    return out


class Warper:
    def __init__(self, H: Dict[str, np.ndarray]):
        s = OUT_W / ARENA_W
        S = np.diag([s, s, 1.0])
        self.hl, self.hr = S @ H["L"], S @ H["R"]
        self.seam = int(round(float(H["x_seam"]) * s))

    def __call__(self, frame_bgr: np.ndarray) -> np.ndarray:
        import cv2
        g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        left = cv2.warpPerspective(g, self.hl, (OUT_W, OUT_H), flags=cv2.INTER_AREA)
        right = cv2.warpPerspective(g, self.hr, (OUT_W, OUT_H), flags=cv2.INTER_AREA)
        left[:, self.seam:] = right[:, self.seam:]
        return left


def chunk_median(movie: str, warp: Warper, n_frames: int = N_FRAMES) -> Optional[np.ndarray]:
    """Per-pixel median of ``n_frames`` frames spread over the chunk; None if unreadable."""
    import cv2
    cap = cv2.VideoCapture(str(raw_video(movie)))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or n < 10:
        return None
    frames = []
    for k in np.linspace(0, n - 1, n_frames + 2)[1:-1].astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
        ok, fr = cap.read()
        if ok:
            frames.append(warp(fr))
    cap.release()
    if len(frames) < n_frames // 2:
        return None
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def frame_path(movie: str) -> Path:
    return FRAME_DIR / f"{movie}.png"


def load_chunk_frame(movie: str) -> Optional[np.ndarray]:
    import cv2
    p = frame_path(movie)
    return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) if p.exists() else None


def window_movies(movies: List[str], centre: str, n_chunks: int = rp.WINDOW_CHUNKS) -> List[str]:
    """The chunks of ``centre``'s window: same day, within n_chunks // 2 of it in time order
    (the rule of ``proximity_network.sliding_windows``)."""
    movies = sorted(movies)
    i = movies.index(centre)
    half = n_chunks // 2
    day = centre.split("_")[1]
    return [m for m in movies[max(0, i - half): i + half + 1] if m.split("_")[1] == day]


def window_frame(movies: List[str], centre: str) -> Optional[np.ndarray]:
    """Median of the window's chunk medians (None if no chunk of it has an image)."""
    imgs = [im for im in (load_chunk_frame(m) for m in window_movies(movies, centre))
            if im is not None]
    if not imgs:
        return None
    return np.median(np.stack(imgs), axis=0).astype(np.uint8)


def tracked_movies() -> List[str]:
    return sorted(p.stem for p in (rp.CACHE / "tracking").glob("*.pkl"))


def _log_reserved_video_reads(dates: List[str]) -> None:
    from database.lab_notebook import LabNotebook
    marker_dir = rp.CACHE / "reserved_video_read_logged"
    nb = None
    for date in dates:
        marker = marker_dir / date
        if date not in rp.RESERVED_DAYS or marker.exists():
            continue
        nb = nb or LabNotebook()
        it = nb.log_iteration(
            rp.MODULE,
            {"reads": "raw arena video, median background frames only (no ephys, no events)",
             "date": date, "n_frames_per_chunk": N_FRAMES,
             "authorised": "Misha Proskurin, 2026-12-11 (video background request)"},
            {"status": "video_read",
             "note": "display background for the proximity network video"},
            session_id=date, held_out=True, seed=0)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(str(it.id))
        print(f"  notebook: logged reserved-day video read {date} (iteration {it.id})",
              flush=True)


def main(argv=None) -> int:
    import cv2
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--days", type=int, nargs=2, default=None, metavar=("FIRST", "LAST"),
                   help="days relative to the merge, inclusive; default every tracked day")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--refresh", action="store_true")
    a = p.parse_args(argv)

    warp = Warper(fit_homographies())
    movies = tracked_movies()
    if a.days:
        movies = [m for m in movies if a.days[0] <= rp.day_index(m.split("_")[1]) <= a.days[1]]
    todo = [m for m in movies if a.refresh or not frame_path(m).exists()]
    _log_reserved_video_reads(sorted({m.split("_")[1] for m in todo}))
    print(f"arena frames: {len(todo)} of {len(movies)} chunks to process", flush=True)
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    missing = []

    def one(m):
        im = chunk_median(m, warp)
        if im is None:
            missing.append(m)
        else:
            cv2.imwrite(str(frame_path(m)), im)
        return m

    with ThreadPoolExecutor(a.jobs) as ex:
        for i, _ in enumerate(ex.map(one, todo), 1):
            if i % 20 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    if missing:
        print(f"  no image (raw video empty or unreadable): {', '.join(sorted(missing))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

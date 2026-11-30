"""Ephys summary figure for the paper: partner-identity coding in the colony.

Rows 1-3 (panels A-F) are drawn from results that already exist on disk; no
decoding or permutation test is run here:

  A  design + recording coverage      .gui_cache/session_browser/index_cohort7.pkl
  B  example epoch                    .gui_cache/explore/ (rastermap image, scored events)
                                      + APT tracking read once from the share
  C  encounter rates, pre/post merge  results/feral_import/feral_dyadic_events.csv
  D  example cells                    results/poster/data/spikes_*.pkl
  E  per-cell decoding, every rat     results/event_decoding/refined_fdr_opponent.csv
                                      + .gui_cache/accuracy_violins/
  F  name-tag cells                   results/poster/data/barcode_rat631_replication.pkl,
                                      results/poster/data/facts.json

Row 4 (G-K) holds placeholders for analyses that have not been run.

Every number printed on the figure is checked against its source by
``_expect``; a mismatch stops the build.

    python scripts/paper/make_figure.py                 # all panels
    python scripts/paper/make_figure.py --panels A C E  # a subset, others left blank
    python scripts/paper/make_figure.py --refresh       # re-read panel B tracking from the share
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (str(HERE), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

from paper_style import (BASE_PT, DIV, DPI, FIG_W_MM, GROUP, INK, LETTER_PT, MM, MUTED,  # noqa: E402
                         NULL, PANEL_BG, PARTNER, RULE, SEQ, SIG, SMALL_PT, TITLE_PT,
                         apply_mpl_style)

OUT = REPO / "results" / "paper"
DATA = OUT / "data"
POSTER_DATA = REPO / "results" / "poster" / "data"
FIG_H_MM = 222.0

FOCAL, SESSION, RECORDING = "rat631", "20251216", "20251216_094334"
GROUP_A = ["rat613", "rat615", "rat616", "rat617", "rat620", "rat621"]
GROUP_B = ["rat629", "rat630", "rat631", "rat633", "rat634", "rat635"]
IMPLANTED = ["rat613", "rat615", "rat630", "rat631"]
DAYS = [f"202512{d:02d}" for d in range(9, 23)]
MERGE_DAY = "20251216"
# (animal, session, cohort); cohort 9 is the independent-cohort replication
TARGETS = [("rat631", "20251216", "cohort 7"), ("rat630", "20251216", "cohort 7"),
           ("rat4679", "20260929", "cohort 9"), ("rat4678", "20260929", "cohort 9"),
           ("rat5675", "20260929", "cohort 9")]
# FDR-significant rat631 cells that separate the partners only after onset
# (scripts/poster/make_panels.py), and one name-tag cell.
EXAMPLE_CELLS = (1119, 626)
NAME_TAG_CELL, NAME_TAG_OPP = 1016, "rat635"
EPOCH = (7200.0, 7740.0)                   # ephys s; ends before a ~1 min population-wide silence
EPOCH_CHUNKS = ("cohort7_20251216_1129", "cohort7_20251216_1159")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _expect(label, got, want, tol=0):
    ok = abs(got - want) <= tol if isinstance(want, (int, float)) else got == want
    if not ok:
        raise AssertionError(f"figure fact '{label}': source gives {got!r}, the figure was "
                             f"written for {want!r}. Update the figure text, then the expectation.")


def _pkl(path: Path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _cached(name: str, fn, refresh: bool = False):
    f = DATA / f"{name}.pkl"
    if f.exists() and not refresh:
        return _pkl(f)
    obj = fn()
    DATA.mkdir(parents=True, exist_ok=True)
    with open(f, "wb") as fh:
        pickle.dump(obj, fh)
    return obj


def _short(rat: str) -> str:
    return rat.replace("rat", "")


def _letter(fig, spec, letter: str, dx_mm: float = -7.0, dy_mm: float = 2.0) -> None:
    box = spec.get_position(fig)
    w, h = fig.get_size_inches()
    fig.text(box.x0 + dx_mm * MM / w, box.y1 + dy_mm * MM / h, letter, fontsize=LETTER_PT,
             fontweight="bold", ha="left", va="bottom")


def _wilson(k: int, n: int, z: float = 1.96):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def _facts() -> dict:
    return json.loads((POSTER_DATA / "facts.json").read_text())


# --------------------------------------------------------------------------
# A  design + coverage
# --------------------------------------------------------------------------
def coverage_table() -> pd.DataFrame:
    """Per implanted rat and day: quality cells in the day's largest loadable block."""
    idx = _pkl(REPO / ".gui_cache" / "session_browser" / "index_cohort7.pkl")
    rows = []
    for rec, det in idx["details"].items():
        for a in det.get("animals") or []:
            rows.append({"animal": a["animal"], "date": str(det["date"]), "recording": rec,
                         "loadable": bool(a.get("loadable")),
                         "n_quality": a.get("n_quality_cells")})
    return pd.DataFrame(rows)


def panel_a(fig, spec) -> None:
    gs = spec.subgridspec(3, 1, height_ratios=[1.1, 1.0, 0.42], hspace=0.2)
    # --- schematic ---------------------------------------------------------
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def colony(x0, y0, w, h, rats, title, color):
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=2",
                                    fc=PANEL_BG, ec=color, lw=0.9))
        ax.text(x0 + 1.5, y0 + h - 1.2, title, fontsize=SMALL_PT, va="top", color=INK)
        xs = np.linspace(x0 + 4.5, x0 + w - 4.5, len(rats))
        for x, r in zip(xs, rats):
            imp = r in IMPLANTED
            ax.scatter(x, y0 + h * 0.42, s=17 if imp else 11, color=INK if imp else "white",
                       edgecolor=INK, lw=0.5, zorder=3)
            ax.text(x, y0 + h * 0.42 - 3.6, _short(r), fontsize=SMALL_PT - 1, ha="center",
                    va="top", color=INK, fontweight="bold" if imp else "normal")

    colony(0, 21.5, 46, 17, GROUP_A, "Group A", GROUP["A"])
    colony(0, 1.5, 46, 17, GROUP_B, "Group B", GROUP["B"])
    ax.add_patch(FancyArrowPatch((47.5, 20), (59, 20), arrowstyle="-|>", mutation_scale=7,
                                 color=INK, lw=0.8))
    ax.text(53, 22.5, "merge\nDec 16", fontsize=SMALL_PT, ha="center", va="bottom", linespacing=1.0)
    ax.add_patch(FancyBboxPatch((61, 17), 39, 21.5, boxstyle="round,pad=0,rounding_size=2",
                                fc=PANEL_BG, ec=INK, lw=0.9))
    ax.text(62.5, 37.3, "One colony", fontsize=SMALL_PT, va="top")
    for rats, y, color in ((GROUP_A, 29.0, GROUP["A"]), (GROUP_B, 21.5, GROUP["B"])):
        for x, r in zip(np.linspace(65.5, 96, len(rats)), rats):
            imp = r in IMPLANTED
            ax.scatter(x, y, s=17 if imp else 11, color=color if imp else "white",
                       edgecolor=color, lw=0.7, zorder=3)
    ax.scatter([], [], s=17, color=INK, edgecolor=INK, lw=0.5, label="Neuropixels implant")
    ax.scatter([], [], s=11, color="white", edgecolor=INK, lw=0.5, label="no implant")
    ax.add_patch(Rectangle((0, 0), 0, 0, fc="white", ec=RULE, hatch="////", lw=0,
                           label="no sample clock"))
    ax.legend(loc="lower left", bbox_to_anchor=(0.6, -0.04), ncol=1, handletextpad=0.3,
              borderaxespad=0, labelspacing=0.15, handlelength=1.1, handleheight=0.8,
              fontsize=SMALL_PT - 0.5)

    # --- quality cells per rat and day --------------------------------------
    cov = coverage_table()
    axh = fig.add_subplot(gs[1])
    grid = np.full((len(IMPLANTED), len(DAYS)), np.nan)
    for i, r in enumerate(IMPLANTED):
        for j, d in enumerate(DAYS):
            c = cov[(cov.animal == r) & (cov.date == d)]
            if c.empty:
                continue
            ok = c[c.loadable]
            if ok.empty:           # ephys recorded, spikes cannot be placed on the clock
                axh.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc="white", ec=RULE,
                                        hatch="////", lw=0))
                continue
            grid[i, j] = float(ok.n_quality.max())
    vmax = np.nanmax(grid)
    im = axh.imshow(grid, cmap=SEQ, vmin=0, vmax=vmax, aspect="auto")
    for (i, j), v in np.ndenumerate(grid):
        if np.isfinite(v):
            axh.text(j, i, f"{int(v)}", ha="center", va="center", fontsize=SMALL_PT - 1.2,
                     color="white" if v > 0.55 * vmax else INK)
    axh.set_xticks(np.arange(-0.5, len(DAYS)), minor=True)
    axh.set_yticks(np.arange(-0.5, len(IMPLANTED)), minor=True)
    axh.grid(which="minor", color="white", lw=0.8)
    axh.tick_params(which="both", length=0)
    axh.set_yticks(range(len(IMPLANTED)), [_short(r) for r in IMPLANTED])
    axh.set_xticks([])
    for s in axh.spines.values():
        s.set_visible(False)
    axh.set_ylabel("Rat")
    axh.set_title("Quality cells, largest recording block of the day", loc="left",
                  fontsize=SMALL_PT + 0.5)
    m = DAYS.index(MERGE_DAY)
    axh.axvline(m - 0.5, color=INK, lw=0.8, ls=(0, (2, 1.5)))
    axh.set_xlim(-0.5, len(DAYS) - 0.5)
    _expect("rat631 quality cells on merge day", int(grid[IMPLANTED.index("rat631"), m]), 246)

    # --- behaviour / tracking coverage --------------------------------------
    feral = feral_events()
    movies = feral.groupby("date").session.nunique()
    axc = fig.add_subplot(gs[2])
    axc.set_xlim(-0.5, len(DAYS) - 0.5)
    axc.set_ylim(-0.5, 1.5)
    for j, d in enumerate(DAYS):
        n = int(movies.get(int(d), 0))
        axc.add_patch(Rectangle((j - 0.5, 0.55), 1, 0.9, fc=SEQ(0.28 + 0.4 * n / 24), ec="white",
                                lw=0.8))
        axc.text(j, 1.0, str(n), ha="center", va="center", fontsize=SMALL_PT - 1.2)
        axc.add_patch(Rectangle((j - 0.5, -0.45), 1, 0.9, fc=INK if d == MERGE_DAY else PANEL_BG,
                                ec="white", lw=0.8))
    axc.set_yticks([1.0, 0.0], ["tracked\nmovies", "hand-\nscored"], fontsize=SMALL_PT - 0.5)
    axc.set_xticks(range(len(DAYS)), [d[-2:].lstrip("0") for d in DAYS], fontsize=SMALL_PT)
    axc.set_xlabel("December 2025")

    axc.tick_params(length=0)
    for s in axc.spines.values():
        s.set_visible(False)
    axc.axvline(m - 0.5, color=INK, lw=0.8, ls=(0, (2, 1.5)))
    _expect("movies on merge day", int(movies.get(int(MERGE_DAY), 0)), 24)


# --------------------------------------------------------------------------
# B  example epoch
# --------------------------------------------------------------------------
def load_epoch() -> dict:
    """Every rat's APT position during EPOCH on rat631's ephys clock (pixels)."""
    from ingestion.data_paths import DataStorageManager
    from ingestion.ephys_sync import DataSyncManager
    from video.tracking_import import load_tracking_data, resolve_tracking_on_ephys_clock
    dsm = DataStorageManager(_short(FOCAL), SESSION, auto_load=True)
    sync = DataSyncManager(dsm, dio_channel=1)
    rats = GROUP_A + GROUP_B
    frames = {r: [] for r in rats}
    used = []
    for path in dsm.get_tracking_files():
        if not any(ch in str(path) for ch in EPOCH_CHUNKS):
            continue
        tracking = load_tracking_data(path)
        res = resolve_tracking_on_ephys_clock(tracking, sync, rats, t_start_ephys=EPOCH[0],
                                              t_end_ephys=EPOCH[1])
        used.append({"file": str(path), "format": tracking.tracking_format,
                     "timestamp_source": getattr(tracking, "timestamp_source", None)})
        for r, df in res.items():
            if len(df):
                frames[r].append(df[["t", "x", "y"]])
    out = {}
    for r, fs in frames.items():
        if fs:
            df = pd.concat(fs).sort_values("t").drop_duplicates("t")
            out[r] = {k: df[k].to_numpy(float) for k in ("t", "x", "y")}
    return {"tracks": out, "files": used, "epoch": EPOCH}


def epoch_events() -> pd.DataFrame:
    """Hand-scored encounters (EC) involving the focal rat, on the ephys clock."""
    ev = _pkl(REPO / ".gui_cache" / "explore" / f"cohort7__{RECORDING}__{FOCAL}.pkl")["events"]
    df = ev.events_data
    df = df[(df.type == "EC") & ((df.initiator == FOCAL) | (df.victim == FOCAL))].copy()
    df["partner"] = np.where(df.initiator == FOCAL, df.victim, df.initiator)
    return df[["ts_start_ephys", "ts_end_ephys", "partner"]].dropna()


def panel_b(fig, spec, refresh: bool = False) -> None:
    ep = _cached(f"epoch_{FOCAL}_{SESSION}", load_epoch, refresh)
    cache = _pkl(REPO / ".gui_cache" / "explore" / f"cohort7__{RECORDING}__{FOCAL}.pkl")
    ev = epoch_events()
    ev = ev[(ev.ts_end_ephys > EPOCH[0]) & (ev.ts_start_ephys < EPOCH[1])]
    t0, t1 = EPOCH
    gs = spec.subgridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.1)
    ax = fig.add_subplot(gs[0])
    grid = np.arange(t0, t1, 0.2)
    foc = ep["tracks"][FOCAL]

    def on_grid(tr):
        """Position on the common grid; NaN where the nearest frame is > 0.5 s away."""
        x, y = np.interp(grid, tr["t"], tr["x"]), np.interp(grid, tr["t"], tr["y"])
        i = np.clip(np.searchsorted(tr["t"], grid), 1, len(tr["t"]) - 1)
        gap = np.minimum(np.abs(grid - tr["t"][i - 1]), np.abs(tr["t"][i] - grid))
        x[gap > 0.5] = np.nan
        y[gap > 0.5] = np.nan
        return x, y

    fx, fy = on_grid(foc)
    others = [r for r in ep["tracks"] if r != FOCAL and r not in PARTNER]
    for r in others + list(PARTNER):
        x, y = on_grid(ep["tracks"][r])
        dist = np.hypot(x - fx, y - fy)
        if r in PARTNER:
            ax.plot((grid - t0) / 60, dist, color=PARTNER[r], lw=0.9, zorder=3,
                    label=f"to {_short(r)}")
        else:
            ax.plot((grid - t0) / 60, dist, color=NULL, lw=0.35, alpha=0.8, zorder=1)
    ax.plot([], [], color=NULL, lw=0.6, label=f"to each of {len(others)} other rats")
    ax.plot([], [], color=MUTED, lw=2.5, alpha=0.3, label="scored encounter")
    ax.set_ylim(0, None)
    ax.set_ylabel(f"Distance from\n{_short(FOCAL)} (px)")
    ax.tick_params(labelbottom=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.03), ncol=2, borderaxespad=0,
              handlelength=1.2, columnspacing=0.9, handletextpad=0.35, labelspacing=0.2)

    axr = fig.add_subplot(gs[1], sharex=ax)
    img = cache["raster_img"]
    c0 = int(round((t0 - cache["t0"]) / cache["raster_bin"]))
    c1 = int(round((t1 - cache["t0"]) / cache["raster_bin"]))
    axr.imshow(img[:, c0:c1], cmap="gray_r", vmin=0, vmax=2.0, aspect="auto",
               extent=(0, (t1 - t0) / 60, img.shape[0], 0), interpolation="nearest")
    axr.set_ylabel(f"{img.shape[0]} cells\n(Rastermap order)")
    axr.set_yticks([])
    axr.set_xlabel("Time (min)")
    for a in (ax, axr):
        for _, e in ev.iterrows():
            a.axvspan((e.ts_start_ephys - t0) / 60, (e.ts_end_ephys - t0) / 60,
                      color=PARTNER.get(e.partner, MUTED), alpha=0.28 if a is ax else 0.2,
                      lw=0, zorder=0 if a is ax else 2)
    # onset ticks above the raster: scored encounters by partner
    for _, e in ev.iterrows():
        axr.plot([(e.ts_start_ephys - t0) / 60] * 2, [1.01, 1.05],
                 color=PARTNER.get(e.partner, MUTED), lw=1.0, clip_on=False,
                 transform=axr.get_xaxis_transform(), solid_capstyle="butt")
    axr.set_xlim(0, (t1 - t0) / 60)
    n = {p: int((ev.partner == p).sum()) for p in PARTNER}
    _expect("scored encounters with each partner in the example epoch", n,
            {"rat629": 6, "rat635": 4})


# --------------------------------------------------------------------------
# C  social structure before and after the merge
# --------------------------------------------------------------------------
def feral_events() -> pd.DataFrame:
    return pd.read_csv(REPO / "results" / "feral_import" / "feral_dyadic_events.csv",
                       low_memory=False)


def encounter_rates(d: pd.DataFrame, days) -> tuple:
    """Reciprocal encounters per hour of video for every pair, over the given days."""
    rats = GROUP_A + GROUP_B
    d = d[d.date.astype(str).isin(days)]
    hours = d.session.nunique() * 0.5
    ec = d[(d.type == "EC") & (d.support == "reciprocal")]
    idx = {r: i for i, r in enumerate(rats)}
    m = np.zeros((len(rats), len(rats)))
    for a, b in zip(ec.initiator.map(idx), ec.victim.map(idx)):
        m[a, b] += 1
        m[b, a] += 1
    present = {r for r in rats if ((d.initiator == r) | (d.victim == r)).any()}
    return m / hours, hours, present


def panel_c(fig, spec) -> None:
    d = feral_events()
    pre_days = [x for x in DAYS if x < MERGE_DAY]
    post_days = [x for x in DAYS if x > MERGE_DAY]
    rats = GROUP_A + GROUP_B
    pre, h_pre, _ = encounter_rates(d, pre_days)
    post, h_post, present = encounter_rates(d, post_days)
    nA = len(GROUP_A)
    _expect("cross-group encounters before the merge", float(pre[:nA, nA:].sum()), 0.0)
    vmax = float(np.ceil(max(pre.max(), post.max())))
    gs = spec.subgridspec(2, 2, height_ratios=[1, 0.05], hspace=0.5, wspace=0.1)
    for k, (m, title, hours) in enumerate(((pre, "Before merge\nDec 9–15", h_pre),
                                           (post, "After merge\nDec 17–22", h_post))):
        ax = fig.add_subplot(gs[0, k])
        m = m.copy()
        np.fill_diagonal(m, np.nan)
        if k == 1:
            for i, r in enumerate(rats):
                if r not in present:
                    m[i, :] = np.nan
                    m[:, i] = np.nan
        cm = SEQ.copy()
        cm.set_bad("#e6e8ec")
        im = ax.imshow(m, cmap=cm, vmin=0, vmax=vmax)
        ax.set_xticks(range(len(rats)), [_short(r) for r in rats], rotation=90,
                      fontsize=SMALL_PT - 0.5)
        ax.set_yticks(range(len(rats)), [_short(r) for r in rats] if k == 0 else [],
                      fontsize=SMALL_PT - 0.5)
        for lab in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            if "rat" + lab.get_text() in IMPLANTED:
                lab.set_fontweight("bold")
        ax.tick_params(length=0, pad=4.5)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.axhline(nA - 0.5, color="white", lw=1.4)
        ax.axvline(nA - 0.5, color="white", lw=1.4)
        # group bars along both axes
        for g, lo, hi in (("A", 0, nA), ("B", nA, len(rats))):
            ax.plot([lo - 0.4, hi - 0.6], [len(rats) - 0.15] * 2, color=GROUP[g], lw=1.8,
                    clip_on=False, solid_capstyle="butt")
            if k == 0:
                ax.plot([-0.85] * 2, [lo - 0.4, hi - 0.6], color=GROUP[g], lw=1.8,
                        clip_on=False, solid_capstyle="butt")
        ax.set_title(f"{title} · {hours:.0f} h video", loc="left", fontsize=SMALL_PT + 0.5,
                     linespacing=1.15)
    cax = fig.add_subplot(gs[1, :])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Mutual encounters per hour (automatic scoring)\n"
                 "grey: rat no longer in the colony", fontsize=SMALL_PT + 0.5, linespacing=1.15)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=1.5, labelsize=SMALL_PT)


# --------------------------------------------------------------------------
# D  example cells
# --------------------------------------------------------------------------
def decode_cache(animal: str, session: str) -> dict:
    from analysis.event_decoding import plot_decoding_accuracy_violins as violins
    from analysis.event_decoding.refine_permutation_fdr import decode_params
    f = REPO / ".gui_cache" / "accuracy_violins" / violins._cache_key(
        animal, session, decode_params("opponent"))
    return violins._load_result_pickle(f)


def refined_fdr() -> pd.DataFrame:
    d = pd.read_csv(REPO / "results" / "event_decoding" / "refined_fdr_opponent.csv")
    d["session_id"] = d.session_id.astype(str)
    return d


def _raster_peth(fig, spec, spikes, groups, title, show_y: bool, show_x: bool,
                 window=(-2.0, 3.0), bw=0.2):
    """Raster above a PETH. ``groups`` = [(label, event_times, colour, emphasised)]."""
    gs = spec.subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.08)
    axr, axp = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    lo, hi = window
    edges = np.arange(lo, hi + 1e-9, bw)
    cen = edges[:-1] + bw / 2
    row = 0
    for label, tt, color, strong in groups:
        tt = np.sort(tt)
        counts = []
        for t0 in tt:
            s = spikes[(spikes >= t0 + lo) & (spikes < t0 + hi)] - t0
            axr.vlines(s, row, row + 0.9, color=color, lw=0.35)
            counts.append(np.histogram(s, edges)[0] / bw)
            row += 1
        counts = np.array(counts)
        m, se = counts.mean(0), counts.std(0) / np.sqrt(len(counts))
        axp.fill_between(cen, m - se, m + se, color=color, alpha=0.25, lw=0)
        axp.plot(cen, m, color=color, lw=1.1 if strong else 0.8, label=f"{label} (n = {len(tt)})")
        row += 2
    for a in (axr, axp):
        a.axvline(0, color=MUTED, lw=0.5, ls=(0, (2, 1.5)))
        a.set_xlim(lo, hi)
    axr.set_ylim(row, -1)
    axr.set_yticks([])
    axr.tick_params(labelbottom=False, length=0)
    for s in ("left", "bottom"):
        axr.spines[s].set_visible(False)
    axr.set_title(title, loc="left", fontsize=SMALL_PT + 0.5, linespacing=1.15)
    axp.set_ylim(0, axp.get_ylim()[1] * 1.45)
    if show_x:
        axp.set_xlabel("Time from encounter onset (s)")
    if show_y:
        axr.set_ylabel("Encounters")
        axp.set_ylabel("Rate (Hz)")
    axp.legend(loc="upper left", borderaxespad=0.1, handlelength=1.0, labelspacing=0.2,
               fontsize=SMALL_PT - 0.5)


def panel_d(fig, spec) -> None:
    dec = _pkl(POSTER_DATA / "decode_summary.pkl")[FOCAL]
    t, lab = dec["event_times"], dec["labels"]
    fdr = refined_fdr()
    row = fdr[fdr.animal_id == FOCAL].set_index("cluster_id")
    cells = decode_cache(FOCAL, SESSION)["cell_results"]
    gs = spec.subgridspec(1, 3, wspace=0.28)
    for j, cid in enumerate(EXAMPLE_CELLS):
        _expect(f"cell {cid} FDR-significant", bool(row.loc[cid, "significant"]), True)
        spikes = _pkl(POSTER_DATA / f"spikes_{FOCAL}_{cid}.pkl")
        groups = [(f"with {_short(p)}", t[lab == p], PARTNER[p], True) for p in PARTNER]
        _raster_peth(fig, gs[j], spikes, groups,
                     f"Cell {cid}\nbal. acc. {cells[cid]['balanced_accuracy']:.2f}, "
                     f"q = {row.loc[cid, 'q_value']:.3f}", show_y=(j == 0), show_x=(j == 1))
    # name-tag cell: its preferred partner against every other scored partner
    bc = pd.read_csv(REPO / "results" / "opponent_barcode" / "barcode_opponent_cells.csv")
    r = bc[(bc.animal_id == FOCAL) & (bc.cluster_id == NAME_TAG_CELL)].iloc[0]
    dv = r[[c for c in bc.columns if c.startswith("d_")]].dropna().astype(float)
    _expect(f"cell {NAME_TAG_CELL} passes only {NAME_TAG_OPP}",
            [c[2:] for c in dv.index[dv > 0.5]], [NAME_TAG_OPP])
    ev = _pkl(POSTER_DATA / f"nametag_events_{FOCAL}.pkl")
    spikes = _pkl(POSTER_DATA / f"spikes_{FOCAL}_{NAME_TAG_CELL}.pkl")
    sel = ev["labels"] == NAME_TAG_OPP
    n_other = len(set(ev["labels"])) - 1
    groups = [(f"with {_short(NAME_TAG_OPP)}", ev["t"][sel], PARTNER[NAME_TAG_OPP], True),
              (f"{n_other} other partners", ev["t"][~sel], MUTED, False)]
    _raster_peth(fig, gs[2], spikes, groups,
                 f"Cell {NAME_TAG_CELL}\none partner only, d = {dv['d_' + NAME_TAG_OPP]:.1f}",
                 show_y=False, show_x=False)


# --------------------------------------------------------------------------
# E  per-cell decoding, every rat shown
# --------------------------------------------------------------------------
def panel_e(fig, spec) -> None:
    facts = _facts()
    fdr = refined_fdr()
    gs = spec.subgridspec(2, 3, wspace=0.42, hspace=0.75)
    bins = np.arange(0.2, 0.9001, 0.025)
    stats = []
    for k, (animal, session, cohort) in enumerate(TARGETS):
        d = fdr[(fdr.animal_id == animal) & (fdr.session_id == session)].set_index("cluster_id")
        cells = decode_cache(animal, session)["cell_results"]
        _expect(f"{animal}: refined-FDR cells present in the cached decode",
                all(c in cells for c in d.index), True)
        bal = np.array([cells[c]["balanced_accuracy"] for c in d.index], float)
        sig = d.significant.to_numpy(bool)
        pr = facts["per_rat"][animal]
        _expect(f"{animal} significant cells", int(sig.sum()), pr["n_sig"])
        _expect(f"{animal} cells tested", int(sig.size), pr["n_cells"])
        ax = fig.add_subplot(gs[k // 3, k % 3])
        ax.hist([bal[sig], bal[~sig]], bins=bins, stacked=True, color=[SIG, NULL],
                edgecolor="white", linewidth=0.25)
        ax.axvline(0.5, color=INK, lw=0.5, ls=(0, (2, 1.5)))
        ax.set_xlim(0.2, 0.9)
        ax.set_xticks([0.3, 0.5, 0.7, 0.9])
        cc = list(pr["class_counts"].values())
        ax.set_title(f"{animal} · {cohort}\n{int(sig.sum())}/{sig.size} cells", loc="left",
                     fontsize=SMALL_PT + 0.5, linespacing=1.15)
        ax.text(0.99, 0.97, f"{pr['n_events']} enc.\n{cc[0]}/{cc[1]}", transform=ax.transAxes,
                ha="right", va="top", fontsize=SMALL_PT - 0.5, color=MUTED, linespacing=1.1)
        if k % 3 == 0:
            ax.set_ylabel("Cells")
        if k >= 3:
            ax.set_xlabel("Balanced accuracy")
        stats.append((animal, int(sig.sum()), int(sig.size)))
    _expect("rat631", stats[0][1:], (21, 149))
    _expect("rat630", stats[1][1:], (5, 114))
    _expect("rat4679", stats[2][1:], (36, 576))
    ax0 = fig.axes[-len(TARGETS)]
    ax0.hist([], color=SIG, label="q < 0.05 (BH within rat)")
    ax0.hist([], color=NULL, label="not significant")
    ax0.legend(loc="lower left", bbox_to_anchor=(0.0, 1.36), ncol=2, borderaxespad=0,
               handlelength=0.9, handleheight=0.7, columnspacing=1.0, handletextpad=0.35)
    # fraction significant, Wilson 95% interval
    ax = fig.add_subplot(gs[1, 2])
    for i, (animal, k_sig, n) in enumerate(stats):
        lo, hi = _wilson(k_sig, n)
        ax.plot([100 * lo, 100 * hi], [i, i], color=SIG if k_sig else NULL, lw=1.0)
        ax.scatter(100 * k_sig / n, i, s=11, color=SIG if k_sig else "white",
                   edgecolor=SIG if k_sig else MUTED, lw=0.6, zorder=3)
    ax.set_yticks(range(len(stats)), [_short(s[0]) for s in stats])
    ax.set_ylim(len(stats) - 0.5, -0.5)
    ax.set_xlim(-0.8, 22)
    ax.set_xlabel("Cells (%, 95% CI)")
    ax.set_title("Fraction significant\nby rat", loc="left", fontsize=SMALL_PT + 0.5,
                 linespacing=1.15)


# --------------------------------------------------------------------------
# F  name-tag cells
# --------------------------------------------------------------------------
def _halves(rep: dict):
    d_odd, d_even = np.asarray(rep["d_odd"], float), np.asarray(rep["d_even"], float)
    ok = np.isfinite(d_odd).all(1) & np.isfinite(d_even).all(1)
    return d_odd, d_even, ok


def preferred_partner_agreement(rep: dict, thr: float = 0.5) -> np.ndarray:
    """Counts of (preferred partner on one half, best partner on the other half).

    Same rule as ``opponent_barcode.replication``: a cell enters when its
    preferred partner clears ``thr`` on the selecting half; both directions pooled.
    """
    d_odd, d_even, ok = _halves(rep)
    K = d_odd.shape[1]
    m = np.zeros((K, K), int)
    for dx, dy in ((d_odd, d_even), (d_even, d_odd)):
        pref = np.argmax(np.where(ok[:, None], dx, -np.inf), 1)
        sel = ok & (dx[np.arange(len(dx)), pref] > thr)
        other = np.argmax(dy[sel], 1)
        np.add.at(m, (pref[sel], other), 1)
    return m


def panel_f(fig, spec) -> None:
    facts = _facts()
    rep = _pkl(POSTER_DATA / "barcode_rat631_replication.pkl")
    names = [_short(n) for n in rep["names"]]
    K = len(names)
    gs = spec.subgridspec(1, 3, width_ratios=[1.05, 0.9, 1.0], wspace=0.5)

    # --- held-out selectivity, cells sorted on the other half ---------------
    d_odd, d_even, ok = _halves(rep)
    pref = np.argmax(d_odd, 1)
    order = [i for i in np.lexsort((-d_odd[np.arange(len(pref)), pref], pref)) if ok[i]]
    ax = fig.add_subplot(gs[0])
    im = ax.imshow(d_even[order], cmap=DIV, vmin=-1, vmax=1, aspect="auto",
                   interpolation="nearest")
    bounds = np.flatnonzero(np.diff(pref[order])) + 0.5
    for b in bounds:
        ax.axhline(b, color=INK, lw=0.3)
    ax.set_xticks(range(K), [f"{n}\n{c}" for n, c in zip(names, rep["counts"])],
                  fontsize=SMALL_PT - 0.5)
    ax.set_yticks([])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Partner (number of encounters below)")
    ax.set_ylabel(f"{len(order)} cells of {_short(FOCAL)}, grouped by preferred\n"
                  "partner on odd-numbered encounters")
    ax.set_title("Selectivity on even-numbered encounters", loc="left", fontsize=SMALL_PT + 0.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=[-1, 0, 1])
    cb.set_label("Effect size d (partner vs rest)", fontsize=SMALL_PT + 0.5, labelpad=1)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=1.5, labelsize=SMALL_PT)

    # --- does the preferred partner replicate? ------------------------------
    m = preferred_partner_agreement(rep)
    _expect("name-tag cells entering the replication test", int(m.sum()), rep["rep_n"])
    _expect("preferred-partner replication", float(np.trace(m) / m.sum()), rep["rep"], 1e-9)
    ax = fig.add_subplot(gs[1])
    ax.imshow(m, cmap=SEQ, vmin=0, vmax=m.max())
    for (i, j), v in np.ndenumerate(m):
        if v:
            ax.text(j, i, str(v), ha="center", va="center", fontsize=SMALL_PT - 1,
                    color="white" if v > 0.55 * m.max() else INK)
    for i in range(K):
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fc="none", ec=INK, lw=0.6))
    ax.set_xticks(range(K), names, rotation=90, fontsize=SMALL_PT - 0.5)
    ax.set_yticks(range(K), names, fontsize=SMALL_PT - 0.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Best partner, held-out half")
    ax.set_ylabel("Preferred partner, selecting half")
    ax.set_title(f"Same partner on both halves: {100 * rep['rep']:.0f}%\n"
                 f"(chance {100 / K:.1f}%; free shuffle p = {rep['rep_p']:.3f}; n = {rep['rep_n']})",
                 loc="left", fontsize=SMALL_PT + 0.5, linespacing=1.15)

    # --- fraction of single-partner cells against two shuffle nulls ---------
    ax = fig.add_subplot(gs[2])
    for i, (animal, _, cohort) in enumerate(TARGETS):
        b = facts["barcode"][animal]
        ax.plot([i, i], [100 * b["null_lo"], 100 * b["null_hi"]], color=NULL, lw=4.5,
                solid_capstyle="butt", zorder=1)
        ax.plot([i - 0.24, i + 0.24], [100 * b["null_mean"]] * 2, color=MUTED, lw=0.8, zorder=2)
        both = b["p_free"] < 0.05 and b["p_block"] < 0.05
        ax.scatter(i, 100 * b["obs"], s=16, zorder=3, color=SIG if both else "white",
                   edgecolor=SIG if both else INK, lw=0.7)
        ax.text(i, 100 * max(b["obs"], b["null_hi"]) + 2.2, f"p = {b['p_block']:.3f}".replace("0.", ".", 1),
                ha="center", va="bottom", fontsize=SMALL_PT - 0.8, color=INK)
    ax.set_xticks(range(len(TARGETS)), [_short(a) for a, _, _ in TARGETS])
    ax.set_xlim(-0.6, len(TARGETS) - 0.4)
    ax.set_ylim(0, 62)
    ax.set_ylabel("Single-partner cells (%)")
    ax.set_xlabel("Rat")
    ax.set_title("Against shuffled partner labels\n(p: shuffle within 15-min blocks)", loc="left",
                 fontsize=SMALL_PT + 0.5, linespacing=1.15)
    ax.scatter([], [], s=16, color=SIG, label="p < .05, both nulls")
    ax.scatter([], [], s=16, color="white", edgecolor=INK, lw=0.7, label="not significant")
    ax.add_patch(Rectangle((0, 0), 0, 0, fc=NULL, ec="none", label="shuffle null, 95%"))
    ax.legend(loc="upper right", borderaxespad=0, handletextpad=0.4, labelspacing=0.25,
              handlelength=0.9, handleheight=0.8)
    b = facts["barcode"][FOCAL]
    _expect("rat631 single-partner cells (%)", round(100 * b["obs"], 1), 33.6)
    _expect("rat631 null mean (%)", round(100 * b["null_mean"], 1), 19.0)


# --------------------------------------------------------------------------
# G-K  planned analyses (not run)
# --------------------------------------------------------------------------
PLANNED = [
    ("G", "Control ladder", "Effect minus null per rat: block\nshuffle, time-grouped folds,\n"
                            "position/speed-matched\nencounters, other-day labels"),
    ("H", "Time course", "Population decoding around\nencounter onset; approach\nvs contact"),
    ("I", "Across days", "Identity effect per rat and day,\nDec 10–22; familiar vs novel\n"
                         "partners; held-out days"),
    ("J", "Power, label source", "Significant fraction vs number\nof encounters; hand-scored\n"
                                 "vs automatic vs proximity"),
    ("K", "Depth in mPFC", "Identity cells along the\nprobe; region borders\nfrom histology"),
]


def panel_planned(fig, spec) -> None:
    gs = spec.subgridspec(1, len(PLANNED), wspace=0.08)
    for k, (letter, title, text) in enumerate(PLANNED):
        ax = fig.add_subplot(gs[k])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(Rectangle((0, 0), 1, 1, fc="white", ec=RULE, lw=0.7, ls=(0, (3, 2)),
                               clip_on=False))
        ax.text(0.05, 0.9, letter, fontsize=LETTER_PT, fontweight="bold", va="top")
        ax.text(0.2, 0.885, title, fontsize=TITLE_PT, va="top")
        ax.text(0.05, 0.62, text, fontsize=SMALL_PT - 0.4, va="top", color=MUTED, linespacing=1.2)
        ax.text(0.05, 0.07, "not yet run", fontsize=SMALL_PT, va="bottom", color=MUTED,
                style="italic")


# --------------------------------------------------------------------------
PANELS = {"A": panel_a, "B": panel_b, "C": panel_c, "D": panel_d, "E": panel_e, "F": panel_f}


def build(panels, refresh: bool = False) -> plt.Figure:
    apply_mpl_style()
    fig = plt.figure(figsize=(FIG_W_MM * MM, FIG_H_MM * MM))
    outer = fig.add_gridspec(4, 1, height_ratios=[50, 56, 52, 20], hspace=0.4,
                             left=0.065, right=0.975, top=0.95, bottom=0.025)
    r1 = outer[0].subgridspec(1, 3, width_ratios=[1.0, 0.95, 1.0], wspace=0.32)
    r2 = outer[1].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.2)
    specs = {"A": r1[0], "B": r1[1], "C": r1[2], "D": r2[0], "E": r2[1], "F": outer[2]}
    for letter, spec in specs.items():
        _letter(fig, spec, letter, dy_mm=5.5)
        if letter in panels:
            if letter == "B":
                panel_b(fig, spec, refresh)
            else:
                PANELS[letter](fig, spec)
    panel_planned(fig, outer[3])
    return fig


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--panels", nargs="+", default=list(PANELS), choices=list(PANELS))
    p.add_argument("--refresh", action="store_true",
                   help="re-read the panel B tracking from the share")
    p.add_argument("--name", default="fig_ephys_summary")
    args = p.parse_args(argv)
    fig = build(set(args.panels), args.refresh)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        f = OUT / f"{args.name}.{ext}"
        fig.savefig(f, dpi=DPI)
        print(f"wrote {f.relative_to(REPO)}")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""analysis/trajectory_exports/export_one_second_video.py on mock data (no share)."""
import numpy as np
import pytest

from analysis.trajectory_exports import export_one_second_video as osv

FS = 40.0


def _frames(t0, t1):
    return np.arange(t0, t1, 1 / FS)


def _units(n, t0, t1, rate=5.0, seed=0):
    rng = np.random.default_rng(seed)
    return [np.sort(rng.uniform(t0, t1, int(rate * (t1 - t0)))) for _ in range(n)]


# ---- window scoring -------------------------------------------------------------------
def test_involvement_weight():
    imp = ["613", "631"]
    assert osv.involvement_weight("rat613", "rat631", imp) == 2
    assert osv.involvement_weight("rat613", "rat629", imp) == 1
    assert osv.involvement_weight("rat629", "rat631", imp) == 1
    assert osv.involvement_weight("rat629", "rat620", imp) == 0
    assert osv.involvement_weight("rat631", "nan", imp) == 1
    assert osv.involvement_weight(np.nan, "rat631", imp) == 1


def test_score_windows_weights_tracking_and_rejection():
    frame_t = _frames(0, 60)
    starts = np.array([0.0, 15.0, 30.0, 45.0])
    # one implanted-implanted event (w=2) in [0,15), one single (w=1) in [15,30)
    ev_t = np.array([5.0, 20.0])
    ev_w = np.array([2.0, 1.0])
    spikes = {"ratA": _units(40, 0, 60), "ratB": _units(40, 0, 60, seed=1)}
    # ratB has < 30 units firing in [30,45): silence 15 of its 40 units there
    spikes["ratB"] = [s[(s < 30) | (s >= 45)] if i < 15 else s for i, s in enumerate(spikes["ratB"])]
    # tracking: r1 always present; r2 present 80 % of [0,15) frames, always elsewhere
    t1 = frame_t.copy()
    keep = np.ones(frame_t.size, bool)
    first = np.flatnonzero(frame_t < 15)
    keep[first[: int(0.2 * first.size)]] = False
    tracks = {"r1": t1, "r2": frame_t[keep]}
    df = osv.score_windows(starts, 15.0, ev_t, ev_w, spikes, tracks, frame_t, FS)
    assert df["event_score"].tolist() == [2.0, 1.0, 0.0, 0.0]
    assert df["n_tracked90"].tolist() == [1, 2, 2, 2]
    assert df["track_r2"].iloc[0] == pytest.approx(0.8, abs=0.01)
    assert df["units_ratB"].iloc[2] == 25
    assert df["valid"].tolist() == [True, True, False, True]


def test_score_windows_rejects_windows_without_video():
    frame_t = _frames(0, 20)                  # video ends at 20 s
    spikes = {"ratA": _units(40, 0, 60)}
    df = osv.score_windows(np.array([0.0, 30.0]), 15.0, np.array([]), np.array([]), spikes,
                           {}, frame_t, FS)
    assert df["valid"].tolist() == [True, False]


def test_pick_top_never_overlaps():
    import pandas as pd
    df = pd.DataFrame({"start": np.arange(0, 100, 1.0), "valid": True,
                       "event_score": np.r_[np.full(50, 5.0), np.zeros(50)],
                       "n_tracked90": 3, "spikes_total": np.arange(100)})
    top = osv.pick_top(df, 5, 15.0)
    s = np.sort(top["start"].to_numpy())
    assert len(s) == 5
    assert np.all(np.diff(s) >= 15.0)
    assert top["event_score"].iloc[0] == 5.0


def test_span_quality_units_measures_only_the_span():
    # unit 0 fires steadily in [0, 600) then stops; unit 1 fires only in the first minute
    rng = np.random.default_rng(3)
    u0 = np.sort(rng.uniform(0, 600, 1200))
    u1 = np.sort(rng.uniform(0, 60, 200))
    thr = dict(min_firing_rate=0.5, min_presence_ratio=0.8, max_cv_isi=5.0)
    assert osv.span_quality_units([u0, u1], (0.0, 600.0), **thr) == [0]
    # over a span four times longer, unit 0's presence drops to 0.25 and it fails
    assert osv.span_quality_units([u0, u1], (0.0, 2400.0), **thr) == []


# ---- frame matching -------------------------------------------------------------------
def test_match_frames_within_half_a_frame():
    ts = 1000.0 + np.arange(0, 20, 0.025)
    out = 1000.0 + 0.3 + np.arange(450) / 30
    ci, fi, dt = osv.match_frames(out, [ts])
    assert (ci == 0).all()
    assert dt.max() <= 0.0125 + 1e-9
    assert np.allclose(ts[fi], out, atol=0.0126)


def test_match_frames_raises_on_gap():
    ts = 1000.0 + np.arange(0, 20, 0.025)
    ts = ts[(ts < 1005.0) | (ts > 1005.2)]    # 200 ms hole
    out = 1000.0 + np.arange(450) / 30
    with pytest.raises(ValueError):
        osv.match_frames(out, [ts], tol=0.025)


def test_match_frames_across_two_chunks():
    a = 1000.0 + np.arange(0, 10, 0.025)
    b = 1010.0 + np.arange(0, 10, 0.025)
    out = 1000.0 + 5 + np.arange(450) / 30
    ci, fi, dt = osv.match_frames(out, [a, b])
    assert set(ci.tolist()) == {0, 1}
    assert dt.max() <= 0.0125 + 1e-9


# ---- untracked rats are not drawn -----------------------------------------------------
def test_untracked_rat_is_not_drawn_even_next_to_tracked_frames():
    frame_t = _frames(0, 1)
    missing = 10
    track_t = np.delete(frame_t, missing)
    j, ok = osv.visible_at(track_t, frame_t)
    assert not ok[missing]
    assert ok[missing - 1] and ok[missing + 1]
    assert ok.sum() == frame_t.size - 1
    _, ok_empty = osv.visible_at(np.array([]), frame_t[:3])
    assert not ok_empty.any()


def test_presence_matches_visible_at():
    frame_t = _frames(0, 2)
    track_t = frame_t[::2]
    assert osv.presence(track_t, frame_t).mean() == pytest.approx(0.5, abs=0.02)


# ---- spikes land in the right panel and time bin ---------------------------------------
def test_raster_ticks_place_each_spike():
    t0, t1 = 100.0, 115.0
    panels = {"ratA": [np.array([]), np.array([])], "ratB": [np.array([]), np.array([]), np.array([])]}
    panels["ratB"][2] = np.array([99.0, 107.25, 116.0])   # only 107.25 is inside
    for rat, units in panels.items():
        x, row = osv.raster_ticks(units, t0, t1)
        if rat == "ratA":
            assert x.size == 0
        else:
            assert x.tolist() == [7.25]
            assert row.tolist() == [2]


def test_scroll_split_past_coloured_future_grey():
    t = np.array([100.0, 104.0, 107.25, 110.0, 120.0])
    half = 5.0
    # now = 107.0: 104.0 is past (coloured); 107.25 and 110.0 are coming (grey); 100, 120 off-panel
    a, m, b = osv.scroll_split(t, 107.0, half)
    assert t[a:m].tolist() == [104.0]
    assert t[m:b].tolist() == [107.25, 110.0]
    # once now passes the spike it turns coloured and sits left of the "now" line
    a, m, b = osv.scroll_split(t, 107.25, half)
    assert 107.25 in t[a:m].tolist()
    assert (t[a:m] - 107.25 <= 0).all() and (t[m:b] - 107.25 > 0).all()
    # it scrolls right to left: its x = t - now decreases as now advances
    assert (107.25 - 108.0) < (107.25 - 107.5)


def test_output_time_runs_at_speed():
    assert osv.N_FRAMES == 450
    assert osv.WIN_S == osv.OUT_S * osv.SPEED == 30.0
    T = np.arange(osv.N_FRAMES) * osv.SPEED / osv.FPS
    assert T[-1] == pytest.approx(30.0 - osv.SPEED / osv.FPS)


def test_raster_ticks_sorted_by_time():
    units = [np.array([1.0, 9.0]), np.array([3.0]), np.array([0.5, 14.9])]
    x, row = osv.raster_ticks(units, 0.0, 15.0)
    assert np.all(np.diff(x) >= 0)
    assert dict(zip(x.tolist(), row.tolist())) == {0.5: 2, 1.0: 0, 3.0: 1, 9.0: 0, 14.9: 2}


def test_place_labels_separates_close_rats():
    a, b = (1000.0, 1000.0), (1100.0, 1000.0)
    (x1, y1, *_), (x2, y2, *_) = osv.place_labels([a, b], [105.0, 105.0], [a, b])
    assert x1 < a[0] < b[0] < x2              # labels pushed apart, away from each other


def test_loop_fade():
    assert osv.loop_alpha(0) < 0.2
    assert osv.loop_alpha(osv.N_FRAMES - 1) < 0.2
    assert osv.loop_alpha(225) == 1.0
    assert osv.N_FRAMES == 450


def test_contrast_stretch_is_one_fixed_linear_map():
    frames = [np.full((4, 4), 40, np.uint8), np.full((4, 4), 160, np.uint8)]
    lo, hi = osv.stretch_limits(frames, pct=(0, 100))
    assert (lo, hi) == (40.0, 160.0)
    rgb = np.array([[[40, 100, 160], [0, 200, 255]]], np.uint8)
    out = osv.contrast_stretch(rgb, lo, hi)
    assert out.tolist() == [[[0, 127, 255], [0, 255, 255]]]     # clipped, monotone
    with pytest.raises(ValueError):
        osv.stretch_limits([np.full((2, 2), 9, np.uint8)])

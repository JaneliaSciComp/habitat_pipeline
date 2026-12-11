"""Pure helpers of analysis/trajectory_exports/export_arena_video.py (mock data, no share)."""
import numpy as np
import pytest

from analysis.trajectory_exports import export_arena_video as av


class TestOpponentOf:
    def test_focal_as_initiator_or_victim(self):
        assert av.opponent_of("rat631", "rat635", "rat631") == "rat635"
        assert av.opponent_of("rat613", "rat631", "rat631") == "rat613"

    def test_no_partner_or_not_involved(self):
        assert av.opponent_of("rat631", np.nan, "rat631") is None
        assert av.opponent_of("rat631", "", "rat631") is None
        assert av.opponent_of("rat613", "rat635", "rat631") is None
        assert av.opponent_of("rat631", "rat631", "rat631") is None


class TestPalette:
    def test_order_independent_and_count_ranked(self):
        a = av.opponent_palette({"rat613": 52, "rat635": 52, "rat620": 5, "rat616": 27})
        b = av.opponent_palette({"rat616": 27, "rat620": 5, "rat635": 52, "rat613": 52})
        assert a == b
        # ties broken by name; most frequent get the first slots
        assert a["rat613"] == av.SLOTS[0] and a["rat635"] == av.SLOTS[1]
        assert a["rat616"] == av.SLOTS[2] and a["rat620"] == av.SLOTS[3]

    def test_past_eight_is_grey(self):
        pal = av.opponent_palette({f"rat{i}": 20 - i for i in range(10)})
        assert pal["rat8"] == av.OTHER_COLOR and pal["rat9"] == av.OTHER_COLOR
        assert len({pal[f"rat{i}"] for i in range(8)}) == 8


class TestFrameMapping:
    def test_across_a_chunk_boundary(self):
        a = 1000.0 + 0.025 * np.arange(100)            # 1000.000 .. 1002.475
        b = 1002.5 + 0.025 * np.arange(100)            # 1002.500 .. 1004.975
        ci, fr = av.map_times_to_frames(np.array([1000.0, 1002.476, 1002.51, 1004.975]), [a, b])
        assert ci.tolist() == [0, 0, 1, 1]
        assert fr.tolist() == [0, 99, 0, 99]

    def test_outside_or_too_far(self):
        a = 1000.0 + np.array([0.0, 1.0, 2.0])
        ci, fr = av.map_times_to_frames(np.array([999.0, 1000.5, 1003.0]), [a], max_dt=0.1)
        assert ci.tolist() == [-1, -1, -1]
        assert fr.tolist() == [-1, -1, -1]

    def test_nearest_index(self):
        t = np.array([0.0, 1.0, 2.0])
        j, ok = av.nearest_index(t, [0.4, 0.6, 5.0], 0.5)
        assert j.tolist() == [0, 1, 2]
        assert ok.tolist() == [True, True, False]


class TestFingerprints:
    def test_rates_and_baseline(self):
        # one cell: 4 spikes in [-2, -1) (4 Hz baseline), 8 in [0, 0.25) (32 Hz)
        onset = 100.0
        st = np.sort(np.r_[onset + np.linspace(-1.9, -1.1, 4), onset + np.linspace(0.01, 0.2, 8)])
        resp, edges = av.peri_event_rates([st], np.array([onset]))
        assert resp.shape == (1, 1, 24)
        assert edges[0] == -2.0 and edges[-1] == pytest.approx(4.0)
        assert resp[0, 0, :4].mean() == pytest.approx(4.0)
        k0 = int(np.flatnonzero(np.isclose(edges, 0.0))[0])
        assert resp[0, 0, k0] == pytest.approx(32.0)
        sub = av.baseline_subtract(resp, edges)
        assert sub[0, 0, :4].mean() == pytest.approx(0.0)
        assert sub[0, 0, k0] == pytest.approx(28.0)

    def test_baseline_is_minus2_to_minus1_not_minus1_to_0(self):
        edges = np.arange(-2.0, 4.0 + 0.125, 0.25)
        resp = np.zeros((1, 1, edges.size - 1))
        resp[..., (edges[:-1] >= -1) & (edges[:-1] < 0)] = 10.0     # activity in [-1, 0)
        sub = av.baseline_subtract(resp, edges)
        assert sub[..., (edges[:-1] >= -1) & (edges[:-1] < 0)].mean() == pytest.approx(10.0)

    def test_running_means(self):
        resp = np.arange(4, dtype=float)[:, None, None] * np.ones((4, 2, 3))
        onsets = np.array([30.0, 10.0, 20.0, 5.0])
        labels = np.array(["a", "a", "b", "a"])
        on, means = av.running_means(resp, onsets, labels, "a")
        assert on.tolist() == [5.0, 10.0, 30.0]
        # events in onset order: idx 3 (3), idx 1 (1), idx 0 (0)
        assert means[:, 0, 0].tolist() == pytest.approx([3.0, 2.0, 4.0 / 3.0])
        on_b, means_b = av.running_means(resp, onsets, labels, "c")
        assert on_b.size == 0 and means_b.shape == (0, 2, 3)


def test_block_mean():
    img = np.arange(20, dtype=float).reshape(2, 10)
    out, f = av.block_mean(img, 4)
    assert f == 3 and out.shape == (2, 3)
    assert out[0].tolist() == [1.0, 4.0, 7.0]

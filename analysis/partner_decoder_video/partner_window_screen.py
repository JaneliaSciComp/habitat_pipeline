"""Exploratory screen of feature window and bin size for the rat631 partner decoder.

Same events, labels, model (StandardScaler -> shrinkage LDA) and outer folds as
``partner_decoder.py``; only the features change: per unit, rates in consecutive ``bin_s``
bins tiling ``[start, end)`` s from encounter onset.

Two numbers per configuration, and they answer different questions:

* ``acc`` - plain out-of-fold accuracy of that one configuration. Taking the max over the
  grid is **optimistic** (the window was chosen on the same encounters it is scored on).
* ``nested`` (one number for the whole procedure) - inside each outer training fold, every
  candidate is scored by an inner 5-fold CV on the training encounters only, the best is
  refitted on the outer training fold and scored on the outer test fold. That is the honest
  accuracy of "screen windows, then pick one".

Pre-onset windows ([-2, -1], [-1, 0]) are diagnostics, not candidates: if they decode the
partner, the accuracy reflects slow state (time of day, drift), not the encounter.

    python -m analysis.partner_decoder_video.partner_window_screen
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis._common._stats_utils import majority_class_baseline  # noqa: E402
from analysis.partner_decoder_video import partner_decoder as pdec  # noqa: E402

WINDOWS = [(0.0, 0.5), (0.0, 1.0), (0.0, 1.5), (0.0, 2.0), (0.0, 3.0),
           (0.5, 1.5), (0.5, 2.0), (-0.5, 1.5)]
DIAGNOSTIC_WINDOWS = [(-2.0, -1.0), (-1.0, 0.0)]
BINS = [0.25, 0.5, 1.0, None]           # None = one bin spanning the whole window
INNER_SPLITS = 5


def grid(windows=WINDOWS) -> List[Tuple[float, float, float]]:
    out = []
    for a, b in windows:
        for bs in BINS:
            bs_ = (b - a) if bs is None else bs
            n = (b - a) / bs_
            if bs_ <= (b - a) + 1e-9 and np.isclose(n, round(n)):
                if (a, b, bs_) not in out:
                    out.append((a, b, bs_))
    return out


def _cv_acc(X, y, splits) -> float:
    pred = np.empty_like(y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr, te in splits:
            pred[te] = pdec.make_model().fit(X[tr], y[tr]).predict(X[te])
    return float(np.mean(pred == y)), pred


def nested_accuracy(feats: Dict, y: np.ndarray, outer, n_jobs: int = -1) -> Dict:
    """Pick the configuration inside each outer training fold; score on the outer test fold."""
    from joblib import Parallel, delayed
    keys = list(feats)
    pred = np.empty_like(y)
    chosen = []
    for k_out, (tr, te) in enumerate(outer):
        inner = pdec.make_splits(y[tr], n_splits=INNER_SPLITS, seed=pdec.CV_SEED)
        scores = Parallel(n_jobs=n_jobs)(
            delayed(_cv_acc)(feats[c][tr], y[tr], inner) for c in keys)
        best = keys[int(np.argmax([s for s, _ in scores]))]
        chosen.append(best)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred[te] = pdec.make_model().fit(feats[best][tr], y[tr]).predict(feats[best][te])
    return {"accuracy": float(np.mean(pred == y)), "pred": pred,
            "chosen_per_fold": [list(c) for c in chosen]}


def main(argv=None) -> int:
    from joblib import Parallel, delayed
    from sklearn.metrics import balanced_accuracy_score
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-jobs", type=int, default=-1)
    a = p.parse_args(argv)

    L = pdec.load_session()
    sp, on, y = L["spikes"], L["on"], L["labels"]
    lo = min(w[0] for w in WINDOWS + DIAGNOSTIC_WINDOWS)
    hi = max(w[1] for w in WINDOWS + DIAGNOSTIC_WINDOWS)
    edge = int(np.sum((on + lo < L["qlo"]) | (on + hi > L["qhi"])))
    print(f"{edge} of {on.size} events have part of [{lo}, {hi}] s outside the quality window "
          "(kept, so every configuration scores the same events)", flush=True)

    outer = pdec.make_splits(y)
    cand = grid(WINDOWS)
    diag = grid(DIAGNOSTIC_WINDOWS)
    feats = {c: pdec.windowed_features(sp, on, *c) for c in cand + diag}
    res = Parallel(n_jobs=a.n_jobs)(delayed(_cv_acc)(feats[c], y, outer) for c in cand + diag)
    rows = []
    for c, (acc, pred) in zip(cand + diag, res):
        rows.append({"start": c[0], "end": c[1], "bin_s": c[2],
                     "n_bins": int(round((c[1] - c[0]) / c[2])),
                     "n_features": feats[c].shape[1], "acc": acc,
                     "balanced_acc": float(balanced_accuracy_score(y, pred)),
                     "role": "candidate" if c in cand else "diagnostic (pre-onset)"})
    df = pd.DataFrame(rows).sort_values(["role", "acc"], ascending=[True, False])
    base = majority_class_baseline(y)

    print("nested selection (windows chosen inside each outer training fold) ...", flush=True)
    nested = nested_accuracy({c: feats[c] for c in cand}, y, outer, a.n_jobs)

    out = pdec.OUT
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "window_screen.csv", index=False)
    fixed = df[(df.start == 0) & (df.end == 1.5) & (df.bin_s == 0.5)].iloc[0]
    best = df[df.role == "candidate"].iloc[0]
    summary = {"n_events": int(y.size), "majority_class_baseline": base,
               "chance_1_over_n": 1 / np.unique(y).size,
               "fixed_config": {"window": [0, 1.5], "bin_s": 0.5, "acc": float(fixed.acc)},
               "best_in_grid": {"window": [best.start, best.end], "bin_s": best.bin_s,
                                "acc": float(best.acc),
                                "note": "optimistic: chosen on the same encounters"},
               "nested_accuracy": nested["accuracy"],
               "nested_chosen_per_fold": nested["chosen_per_fold"],
               "n_candidates": len(cand)}
    with open(out / "window_screen.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=float)

    pd.set_option("display.width", 200)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nmajority-class baseline {base:.3f}; fixed config [0, 1.5] s x 0.5 s: {fixed.acc:.3f}")
    print(f"best in grid: [{best.start}, {best.end}] s x {best.bin_s} s: {best.acc:.3f} (optimistic)")
    print(f"nested (screen-then-pick, honest): {nested['accuracy']:.3f}; chosen per outer fold: "
          f"{nested['chosen_per_fold']}")
    print(f"wrote {out / 'window_screen.csv'} and window_screen.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Pairwise per-cell opponent decoding for the top-K opponents of the meet-and-greet session.

    python scripts/meet_and_greet/run_pairwise_topk.py                  # top 3: run + plot
    python scripts/meet_and_greet/run_pairwise_topk.py --top_k 5        # top 5, all 10 pairs
    python scripts/meet_and_greet/run_pairwise_topk.py --n_shuffles 50 --no_log   # smoke
    python scripts/meet_and_greet/run_pairwise_topk.py --top_k 5 --plot_only

Outputs are named by K (``pairwise_top{K}_*``, ``fig_pairwise_top{K}``), and each K has
its own lab-notebook family declared before its run (K=3: family 19, 2026-12-03).

Request (Misha, 2026-12-03): take the 3 opponents with the most SN+EC events over both
visits, run the event_decoding per-cell decode for each pair, and plot the distribution
of per-cell balanced accuracy, highlighting cells that are significant after FDR
correction. Quality cells only. Extended the same day to the top 5 (all 10 pairs).

Per pair this is the published per-cell scheme of
``analysis/event_decoding/decode_opponent_identity.py``:
- each quality cell gets an LDA on its binned rates (-1..2 s from onset, 0.5 s bins);
- folds are StratifiedKFold(5, shuffle=True, random_state=42);
- the null is a free label shuffle, with one permutation shared by every cell.

The observed per-cell dict comes from ``single_cell_lda_decode`` itself. One thing
differs from ``compute_population_significance``: the permutation statistic is
**balanced accuracy**, the quantity plotted, rather than plain accuracy. The fold loop
here reproduces ``_cv_lda_accuracy(scoring='balanced_accuracy')`` exactly, and the
script checks this for every cell. The null draws use ``fast_cv_bacc``, the closed form
of the same two-class LDA batched over permutations. It is about 70x faster than
sklearn, which makes a resolvable budget affordable. Each run checks it against sklearn
on every cell for the first 200 permutations and stops on any disagreement.

p-values use the add-one form; BH runs across cells within each pair.
``fdr_resolution`` sets the budget: 550 cells need >= 11000 shuffles before a single
cell can reach q < .05, so the default is 20000.

Caveat carried into the figure caption: within a pair each opponent occupies its own
two 15-min blocks, so the free shuffle does not control for slow drift; this is the
published scheme (rung A), not the cross-visit test. Each cell's cross-visit balanced
accuracy (train on one visit, test on the other) is also stored, as a descriptive check.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from analysis._paths import results_dir  # noqa: E402

OUT = results_dir("meet_and_greet")
MODULE = "ephys.decode_opponent_identity"
DECLARED_BY = "Misha Proskurin (request 2026-12-03; entered by Claude)"
TOP_K = 3


def family_name(k: int) -> str:
    return (f"meet-and-greet rat4679 20261022: top-{k} pairwise per-cell opponent decode "
            "(SN+EC, published scheme, exploratory)")


N_SHUFFLES = 20000
ALPHA = 0.05
SEED = 0
WINDOW = (-1.0, 2.0)
BIN = 0.5
CV_FOLDS = 5
MIN_EVENTS = 5
BEHAVIOR = ("SN", "EC")
N_JOBS = max(1, (os.cpu_count() or 2) - 2)


# --------------------------------------------------------------------------
# Per-cell scoring (identical to _cv_lda_accuracy(scoring='balanced_accuracy'))
# --------------------------------------------------------------------------
def fold_ids(y: np.ndarray) -> np.ndarray:
    """Fold index per event, from the published splitter applied to ``y``."""
    from sklearn.model_selection import StratifiedKFold
    n = min(CV_FOLDS, int(np.unique(y, return_counts=True)[1].min()))
    f = np.empty(len(y), np.int8)
    for k, (_, te) in enumerate(StratifiedKFold(n, shuffle=True, random_state=42)
                                .split(np.zeros(len(y)), y)):
        f[te] = k
    return f


def _bacc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    classes = np.unique(y_true)
    return float(np.mean([np.mean(y_pred[y_true == c] == c) for c in classes]))


def cv_bacc(X: np.ndarray, y: np.ndarray, folds: np.ndarray) -> float:
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    scores = []
    for k in np.unique(folds):
        te = folds == k
        try:
            m = LinearDiscriminantAnalysis().fit(X[~te], y[~te])
        except (IndexError, ValueError, np.linalg.LinAlgError):
            # Every feature constant within both training classes (very sparse cell, small
            # sample): sklearn cannot fit. The draw is NaN, and ``empirical_p_value`` drops
            # non-finite draws from both numerator and denominator (repo convention).
            return float("nan")
        scores.append(_bacc(y[te], m.predict(X[te])))
    return float(np.mean(scores))


def cross_visit_bacc(X: np.ndarray, y: np.ndarray, visit: np.ndarray) -> float:
    """Descriptive: train on one visit, test on the other, mean of both directions."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    out = []
    for v in (1, 2):
        tr, te = visit != v, visit == v
        # Small subsamples can leave a visit with < 2 events of a class: no estimate then.
        if (len(np.unique(y[te])) < 2
                or min(np.sum(y[tr] == c) for c in (0, 1)) < 2):
            return float("nan")
        try:
            pred = LinearDiscriminantAnalysis().fit(X[tr], y[tr]).predict(X[te])
        except (IndexError, ValueError, np.linalg.LinAlgError):
            return float("nan")
        out.append(_bacc(y[te], pred))
    return float(np.mean(out))


def fast_cv_bacc(X: np.ndarray, Y: np.ndarray, F: np.ndarray, tol: float = 1e-4):
    """``cv_bacc`` for many label vectors at once (rows of ``Y``, folds in ``F``).

    Closed form of sklearn's two-class ``LinearDiscriminantAnalysis()`` (svd solver):
    - priors are the training class proportions;
    - the pooled within-class covariance is inverted in the per-feature standardised
      space, keeping singular values > ``tol`` exactly as the svd solver does.
    With two classes the solver's between-class projection is rank 1 and leaves the
    decision unchanged.

    Returns ``(scores, degenerate)``.
    - A feature constant within both training classes gets no weight, as in the svd
      solver.
    - A fold with no direction left is NaN, as sklearn raises there.
    - ``degenerate`` marks draws whose outcome depends on floating-point order: a
      near-constant feature, a test event on the decision boundary, or an eigenvalue
      near the rank cut. Those draws are recomputed with ``cv_bacc`` (``_null_chunk``
      does). ``decode_pair`` then checks the result against
    ``cv_bacc`` on every cell for the first ``N_VERIFY`` permutations and raises on any
    difference.
    """
    P, n = Y.shape
    d = X.shape[1]
    XX = (X[:, :, None] * X[:, None, :]).reshape(n, d * d)
    scale = np.maximum(np.mean(X ** 2, axis=0), 1e-300)
    nf = F.max(axis=1).astype(np.int64) + 1
    out = np.zeros(P)
    degenerate = np.zeros(P, dtype=bool)
    unfit = np.zeros(P, dtype=bool)
    for k in range(int(nf.max())):
        te = F == k
        a1 = (~te & (Y == 1)).astype(np.float64)
        a0 = (~te & (Y == 0)).astype(np.float64)
        n1, n0 = a1.sum(1), a0.sum(1)
        ntr = n1 + n0
        m1, m0 = a1 @ X / n1[:, None], a0 @ X / n0[:, None]
        W = (((a1 + a0) @ XX).reshape(P, d, d)
             - n1[:, None, None] * m1[:, :, None] * m1[:, None, :]
             - n0[:, None, None] * m0[:, :, None] * m0[:, None, :])
        var = np.einsum("pii->pi", W) / ntr[:, None]
        # A feature constant within both training classes has an exact-zero within-class std
        # in the svd solver, which then gives it no weight. Here it is zeroed out explicitly,
        # because the sum-of-squares form leaves ~1e-16 residue. Near-constant values that are
        # not clearly either go to sklearn.
        const = var < 1e-12 * scale
        degenerate |= (k < nf) & np.any((var >= 1e-12 * scale) & (var < 1e-6 * scale), axis=1)
        std = np.where(const, 1.0, np.sqrt(np.clip(var, 0, None)))
        live = (~const).astype(np.float64)
        C = (W * live[:, :, None] * live[:, None, :]
             / (std[:, :, None] * std[:, None, :]) / (ntr - 2)[:, None, None])
        lam, V = np.linalg.eigh(C)
        keep = lam > tol ** 2
        # No direction left: sklearn's fit raises, so the draw is NaN (see ``cv_bacc``).
        unfit |= (k < nf) & ~keep.any(axis=1)
        inv = np.where(keep, 1.0 / np.where(keep, lam, 1.0), 0.0)
        M = np.einsum("pik,pk,pjk->pij", V, inv, V) / (std[:, :, None] * std[:, None, :])
        w = np.einsum("pij,pj->pi", M, m1 - m0)
        b = -0.5 * np.einsum("pi,pi->p", m1 + m0, w) + np.log(n1 / n0)
        proj = (X @ w.T).T
        dec = proj + b[:, None]
        pred = dec > 0
        # Exact ties on the boundary (seen with equal training class sizes and discrete
        # rates), and eigenvalues near the rank cut, are decided by rounding: hand to sklearn.
        tie_tol = 1e-8 * (1.0 + np.abs(proj).max(1) + np.abs(b))
        degenerate |= (k < nf) & np.any(te & (np.abs(dec) < tie_tol[:, None]), axis=1)
        degenerate |= (k < nf) & np.any((lam > tol ** 2 / 100) & (lam < tol ** 2 * 100), axis=1)
        r1 = (te & (Y == 1) & pred).sum(1) / np.maximum((te & (Y == 1)).sum(1), 1)
        r0 = (te & (Y == 0) & ~pred).sum(1) / np.maximum((te & (Y == 0)).sum(1), 1)
        out += np.where(k < nf, (r1 + r0) / 2, 0.0)
    out = out / nf
    out[unfit] = np.nan
    return out, degenerate & ~unfit


N_VERIFY = 200


def exact_cv_bacc(X, Y, F) -> tuple[np.ndarray, int]:
    """Closed form, with degenerate draws recomputed by sklearn: equal to ``cv_bacc``."""
    scores, deg = fast_cv_bacc(X, Y, F)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in np.flatnonzero(deg):
            scores[i] = cv_bacc(X, Y[i], F[i])
    return scores, int(deg.sum())


def _null_chunk(feats, y_perm, folds_perm):
    return [exact_cv_bacc(X, y_perm, folds_perm) for X in feats]


def _verify_chunk(feats, y_perm, folds_perm):
    warnings.simplefilter("ignore")
    return [np.array([cv_bacc(X, yp, fp) for yp, fp in zip(y_perm, folds_perm)])
            for X in feats]


# --------------------------------------------------------------------------
def decode_pair(spikes, cluster_ids, t, labels, visit, pair, n_shuffles, seed):
    from joblib import Parallel, delayed

    from analysis._common._stats_utils import (benjamini_hochberg, empirical_p_value,
                                               fdr_resolution)
    from analysis.event_decoding._lda_decoding import (_prepare_lda_features,
                                                       single_cell_lda_decode)

    m = np.isin(labels, pair)
    t, lab, vis = t[m], labels[m], visit[m]
    y = (lab == pair[1]).astype(np.int64)  # 0 = pair[0], 1 = pair[1]

    cell_results, feats, tested = {}, [], []
    for cid, st in zip(cluster_ids, spikes):
        r = single_cell_lda_decode(st, t, lab, WINDOW, BIN, CV_FOLDS, MIN_EVENTS)
        cell_results[cid] = r
        if r["status"] != "success" or not np.isfinite(r["balanced_accuracy"]):
            continue
        X = _prepare_lda_features(st, t, WINDOW, BIN)
        if X is None:
            continue
        feats.append(X)
        tested.append(cid)

    f0 = fold_ids(y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        observed = np.array([cv_bacc(X, y, f0) for X in feats])
        xvisit = np.array([cross_visit_bacc(X, y, vis) for X in feats])
    published = np.array([cell_results[c]["balanced_accuracy"] for c in tested])
    if not np.allclose(observed, published, atol=1e-12):
        raise RuntimeError("fold loop disagrees with single_cell_lda_decode's balanced accuracy")

    rng = np.random.default_rng(seed)
    y_perm = np.stack([y[rng.permutation(len(y))] for _ in range(n_shuffles)])
    folds_perm = np.stack([fold_ids(yp) for yp in y_perm])
    chunks = np.array_split(np.arange(len(feats)), min(len(feats), N_JOBS * 4))
    t0 = time.time()
    rows = Parallel(n_jobs=N_JOBS, verbose=0)(
        delayed(_null_chunk)([feats[i] for i in c], y_perm, folds_perm) for c in chunks)
    flat = [r for chunk in rows for r in chunk]
    null = np.vstack([sc for sc, _ in flat])  # (n_cells, n_shuffles)
    n_sklearn = int(sum(nd for _, nd in flat))
    print(f"  null: {null.shape[0]} cells x {n_shuffles} shuffles in {time.time() - t0:.0f} s "
          f"({n_sklearn} degenerate draws recomputed with sklearn)", flush=True)
    # Exactness check: the batched closed form v sklearn, every cell, first N_VERIFY perms.
    nv = min(N_VERIFY, n_shuffles)
    ref = np.vstack([r for chunk in Parallel(n_jobs=N_JOBS)(
        delayed(_verify_chunk)([feats[i] for i in c], y_perm[:nv], folds_perm[:nv])
        for c in chunks) for r in chunk])
    nb_ = null[:, :nv]
    n_bad = int(np.sum((np.abs(ref - nb_) > 1e-9) | (np.isnan(ref) != np.isnan(nb_))))
    obs_fast = np.array([exact_cv_bacc(X, y[None], f0[None])[0][0] for X in feats])
    n_bad += int(np.sum(np.abs(obs_fast - observed) > 1e-9))
    print(f"  closed-form LDA v sklearn: {n_bad} disagreements in "
          f"{ref.size + len(feats)} draws", flush=True)
    if n_bad:
        raise RuntimeError(f"closed-form LDA disagrees with sklearn in {n_bad} draws")

    p = np.array([empirical_p_value(o, null[i]) for i, o in enumerate(observed)])
    q = benjamini_hochberg(p)
    sig = q < ALPHA
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        null_means = np.nanmean(null, axis=0)
    null_means = null_means[np.isfinite(null_means)]
    pop_obs = float(observed.mean())
    classes, counts = np.unique(lab, return_counts=True)
    per_visit = {str(c): {v: int(np.sum((lab == c) & (vis == v))) for v in (1, 2)}
                 for c in classes}
    return {
        "pair": list(pair),
        "n_events": int(len(t)),
        "class_counts": {str(c): int(n) for c, n in zip(classes, counts)},
        "events_per_visit": per_visit,
        "cluster_ids": tested,
        "n_cells": len(tested),
        "n_quality_cells": len(cluster_ids),
        "balanced_accuracy": observed,
        "accuracy": np.array([cell_results[c]["accuracy"] for c in tested]),
        "baseline_accuracy": float(cell_results[tested[0]]["baseline_accuracy"]),
        "cross_visit_balanced_accuracy": xvisit,
        "p_value": p,
        "q_value": q,
        "significant": sig,
        "n_significant": int(sig.sum()),
        "null_mean_per_cell": np.nanmean(null, axis=1),
        "null_p95_per_cell": np.nanquantile(null, 0.95, axis=1),
        "null_hist": np.histogram(null[np.isfinite(null)], bins=HIST_BINS)[0],
        "n_nan_null_draws": int(np.sum(~np.isfinite(null))),
        "population": {"observed_mean_balanced_accuracy": pop_obs,
                       "null_mean": float(null_means.mean()),
                       "null_sd": float(null_means.std()),
                       "p_value": empirical_p_value(pop_obs, null_means)},
        "resolution": fdr_resolution(len(tested), n_shuffles, ALPHA),
        "n_verified_draws": int(ref.size + len(feats)),
        "n_degenerate_draws_sklearn": n_sklearn,
        "event_times": t, "labels": lab, "visit": vis,
    }


HIST_BINS = np.round(np.arange(0.20, 0.9001, 0.02), 4)


# --------------------------------------------------------------------------
def plot(res: dict) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Colours follow analysis/event_decoding/decoding_plots.py: skyblue/navy histogram,
    # red dashed chance line, orange mean line, lightcoral for the highlighted cells,
    # gray for the null, light grid.
    sig_c, ns_c, edge, INK, INK2 = "lightcoral", "skyblue", "navy", "black", "dimgray"
    plt.rcParams.update({"font.size": 8})
    pairs = res["pairs"]
    k = len(res["top"])
    ncol = min(len(pairs), 5)
    nrow = int(np.ceil(len(pairs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.8 * ncol, 2.5 * nrow + 0.2), sharex=True,
                             sharey=True, gridspec_kw={"wspace": 0.12, "hspace": 0.35},
                             squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(pairs):]:
        ax.set_visible(False)
    ytop = 1.45 * max(max((r["null_hist"] / r["null_hist"].sum() * r["n_cells"]).max(),
                          np.histogram(r["balanced_accuracy"], HIST_BINS)[0].max())
                      for r in pairs)
    for i, (ax, r) in enumerate(zip(axes, pairs)):
        b, sig = r["balanced_accuracy"], r["significant"]
        ax.hist([b[sig], b[~sig]], bins=HIST_BINS, stacked=True, color=[sig_c, ns_c],
                alpha=0.8, edgecolor=edge, lw=0.5,
                label=[f"FDR-significant (q < {ALPHA:g})", "not significant"])
        nh = r["null_hist"] / r["null_hist"].sum() * r["n_cells"]
        ax.stairs(nh, HIST_BINS, color="gray", lw=1.2, ls="--", label="label-shuffle null")
        ax.axvline(0.5, color="red", ls="--", alpha=0.7, label="chance (0.5)")
        ax.axvline(np.mean(b), color="orange", ls="-", lw=2, label="mean")
        ax.grid(True, alpha=0.3)
        a, c = (x.removeprefix("rat") for x in r["pair"])
        n = r["class_counts"]
        ax.set_title(f"rat{a} v rat{c}  ({n[r['pair'][0]]} v {n[r['pair'][1]]} events)",
                     fontsize=7.5, loc="left", color=INK)
        pop = r["population"]
        ax.text(0.98, 0.97,
                f"{r['n_significant']} / {r['n_cells']} cells q < {ALPHA:g}\n"
                f"mean {pop['observed_mean_balanced_accuracy']:.3f} "
                f"(null {pop['null_mean']:.3f})\npopulation p {pop['p_value']:.2g}",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=INK,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
        if i >= len(pairs) - ncol:
            ax.set_xlabel("per-cell balanced accuracy")
        if i % ncol == 0:
            ax.set_ylabel("cells")
        ax.set_ylim(0, ytop)
    h, lab = axes[0].get_legend_handles_labels()
    lo = -0.10 / nrow
    fig.legend(h, lab, fontsize=6.5, loc="lower center", ncol=5, bbox_to_anchor=(0.5, lo))
    fig.text(0.125, lo - 0.09 / nrow,
             f"rat4679 meet-and-greet 20261022, top {k} opponents by SN+EC events, "
             f"{res['n_quality_cells']} quality cells. "
             f"Per-cell LDA, -1..2 s, 0.5 s bins, stratified 5-fold (published scheme); "
             f"{res['n_shuffles']} label shuffles,\nBH across cells within each pair; "
             f"null scaled to the number of cells. Free shuffle does "
             f"not control for drift: each opponent fills its own two 15-min blocks.",
             fontsize=6, color=INK2)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_pairwise_top{k}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / f'fig_pairwise_top{k}.png'}")
    return OUT / f"fig_pairwise_top{k}.png"


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# --------------------------------------------------------------------------
def main(argv=None) -> int:
    from analysis.meet_and_greet.meet_and_greet import (DEFAULT_ANIMAL, DEFAULT_ROOT,
                                                        load_meet_and_greet_session)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--animal_id", default=DEFAULT_ANIMAL)
    ap.add_argument("--top_k", type=int, default=TOP_K, help="number of opponents (all pairs)")
    ap.add_argument("--n_shuffles", type=int, default=N_SHUFFLES)
    ap.add_argument("--no_log", action="store_true", help="do not write to the lab notebook")
    ap.add_argument("--plot_only", action="store_true")
    args = ap.parse_args(argv)
    K = args.top_k
    stem = f"pairwise_top{K}_rat4679_20261022_155923"
    pkl = OUT / f"{stem}.pkl"
    if args.plot_only:
        with open(pkl, "rb") as fh:
            plot(pickle.load(fh))
        return 0

    t_start = time.time()
    # baseline_window=None: the event_decoding scheme pads only the (-1, 2) s window.
    s = load_meet_and_greet_session(args.root, args.animal_id, behavior_type=BEHAVIOR,
                                    time_window=WINDOW, baseline_window=None,
                                    on_thin_visit="drop")
    labels, t = np.asarray(s["labels"]), np.asarray(s["event_times"])
    visit = np.asarray(s["visit"])
    classes, counts = np.unique(labels, return_counts=True)
    order = sorted(zip(classes, counts), key=lambda kv: (-kv[1], kv[0]))
    print("SN+EC events per opponent (both visits):",
          ", ".join(f"{c} {n}" for c, n in order), flush=True)
    top = [str(c) for c, _ in order[:K]]
    if K < len(order) and order[K - 1][1] == order[K][1]:
        raise RuntimeError(f"tie at rank {K}: {order[K - 1]} v {order[K]}")
    pairs = [tuple(sorted(p)) for p in itertools.combinations(sorted(top), 2)]
    print(f"top {K}: {top}; pairs: {pairs}; {s['n_quality_cells']} quality cells; "
          f"loaded in {time.time() - t_start:.0f} s", flush=True)

    session, rat = s["recording_id"], f"rat{s['animal_id']}"
    keys = [f"{rat}|{session}|{a}_v_{b}" for a, b in pairs]
    nb = fam = fp = None
    if not args.no_log:
        from database.dataset_fingerprint import fingerprint_session
        from database.lab_notebook import LabNotebook
        nb = LabNotebook()
        fp = fingerprint_session(kilosort_path=s["paths"]["kilosort"],
                                 event_paths=[s["paths"]["events"], s["paths"]["sync"],
                                              s["paths"]["schedule"]])
        fam = nb.get_or_create_test_family(
            family_name(K), notes="One test per pair: mean over quality cells of per-cell "
                               "balanced accuracy v its label-shuffle null. Per-cell BH "
                               "within a pair is descriptive. Events file outside a "
                               "date-named directory (HZ-DATA-007 exception, named by "
                               "Misha).").id
        if nb.family_denominator(fam)["n_declared"] == 0:
            nb.declare_family_tests(fam, keys, declared_by=DECLARED_BY)
            print(f"declared family {fam}: {len(keys)} tests", flush=True)

    res = {"top": top, "event_counts": {str(c): int(n) for c, n in order},
           "n_quality_cells": s["n_quality_cells"], "n_shuffles": args.n_shuffles,
           "n_event_rows": s["n_event_rows"], "dropped_thin_visit": s["dropped_thin_visit"],
           "family_id": fam, "pairs": []}
    for pair, key in zip(pairs, keys):
        print(f"pair {pair[0]} v {pair[1]}", flush=True)
        r = decode_pair(s["spike_times_list"], s["cluster_ids"], t, labels, visit, pair,
                        args.n_shuffles, SEED)
        sig = r["significant"]
        xv = r["cross_visit_balanced_accuracy"]
        r["cross_visit_summary"] = {
            "significant_mean": float(np.nanmean(xv[sig])) if sig.any() else None,
            "not_significant_mean": float(np.nanmean(xv[~sig])),
            "significant_n_above_0.5": int(np.sum(xv[sig] > 0.5)) if sig.any() else 0,
        }
        print(f"  {r['n_significant']}/{r['n_cells']} cells q < {ALPHA}; population mean "
              f"{r['population']['observed_mean_balanced_accuracy']:.3f} v null "
              f"{r['population']['null_mean']:.3f}, p {r['population']['p_value']:.4g}; "
              f"resolvable {r['resolution']['resolvable']}; cross-visit "
              f"{r['cross_visit_summary']}", flush=True)
        if nb is not None:
            summary = {"n_cells": r["n_cells"], "n_significant": r["n_significant"],
                       "class_counts": r["class_counts"], "population": r["population"],
                       "resolution": r["resolution"], "cross_visit": r["cross_visit_summary"],
                       "p_value": r["population"]["p_value"], "status": "success"}
            params = {"animal_id": s["animal_id"], "session_id": session,
                      "behavior_type": list(BEHAVIOR), "selected_opponents": list(pair),
                      "use_quality_cells": True, "time_window": list(WINDOW),
                      "time_bin_size": BIN, "cv_folds": CV_FOLDS, "n_shuffles": args.n_shuffles,
                      "statistic": "balanced_accuracy", "null": "free label shuffle",
                      "seed": SEED, "events_file": s["paths"]["events"],
                      "events_file_exception": "HZ-DATA-007: file named by Misha 2026-12-03",
                      "n_event_rows": s["n_event_rows"]}
            it = nb.log_iteration(MODULE, _jsonable(params), _jsonable(summary),
                                  animal_id=s["animal_id"], session_id=session,
                                  test_family_id=fam, seed=SEED,
                                  dataset_fingerprint=fp[0], fingerprint_method=fp[1])
            nb.record_family_test(fam, key, iteration_id=it.id,
                                  p_value=float(r["population"]["p_value"]))
        res["pairs"].append(r)

    if nb is not None:
        res["family_fdr"] = nb.family_fdr(fam)
    with open(pkl, "wb") as fh:
        pickle.dump(res, fh)
    slim = {k: v for k, v in res.items() if k != "pairs"}
    slim["pairs"] = [{k: v for k, v in r.items()
                      if k not in ("event_times", "labels", "visit", "null_hist")}
                     for r in res["pairs"]]
    (OUT / f"{stem}_summary.json").write_text(
        json.dumps(_jsonable(slim), indent=1))
    plot(res)
    print(f"done in {time.time() - t_start:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

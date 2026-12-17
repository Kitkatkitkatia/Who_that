import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score


def multi_hot(strings, names=None):
    """Multi 1-hot encoding"""
    lists = [[b for b in str(s).split(";") if b] for s in strings]
    if names is None:
        names = sorted({b for l in lists for b in l})
    index = {n: k for k, n in enumerate(names)}
    Y = np.zeros((len(lists), len(names)), np.float32)
    for i, l in enumerate(lists):
        for b in l:
            Y[i, index[b]] = 1
    return names, Y

def with_none(Y):
    return np.concatenate([Y, (Y.sum(1) == 0)[:, None].astype(Y.dtype)], axis=1)

def l2(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

def fit_pca(X, dim):
    mean = X.mean(axis=0)
    _, _, Vt = np.linalg.svd(X - mean, full_matrices=False)
    return mean, Vt[:dim]

def memberships(X, centers, m, allowed):
    d2 = (X ** 2).sum(1)[:, None] + (centers ** 2).sum(1)[None] - 2 * X @ centers.T

    logu = -np.log(np.maximum(d2, 1e-12)) / (m - 1)
    logu = np.where(allowed, logu, -np.inf)
    logu -= logu.max(axis=1, keepdims=True)

    u = np.exp(logu)
    return u / u.sum(axis=1, keepdims=True)

def run_fkm(X, centers, m, allowed, max_iter=200, tol=1e-6):

    for _ in range(max_iter):
        w = memberships(X, centers, m, allowed) ** m
        new = (w.T @ X) / np.maximum(w.sum(axis=0)[:, None], 1e-12)
        shift = np.abs(new - centers).max()
        centers = new
        if shift < tol:
            break

    return centers, memberships(X, centers, m, allowed)

def fit(cls_raw, Yfull, dim, m, mode):
    """Fit PCA + FKM. Yfull = labels."""
    X0 = l2(cls_raw)
    mean, comps = fit_pca(X0, dim)
    X = (X0 - mean) @ comps.T
    alive = Yfull.sum(0) > 0                     
    w = Yfull / np.maximum(Yfull.sum(1, keepdims=True), 1) 
    centers = (w.T @ X) / np.maximum(w.sum(0)[:, None], 1e-12)

    if mode == "constrained":
        allowed = Yfull > 0
    else:
        allowed = np.broadcast_to(alive[None, :], Yfull.shape)
    centers, U = run_fkm(X, centers, m, allowed)

    if mode == "free":                            
        idx = np.flatnonzero(alive)
        rows, cols = linear_sum_assignment(-(Yfull[:, idx].T @ U[:, idx]))
        matched = np.zeros_like(centers)
        matched[idx[rows]] = centers[idx[cols]]
        centers = matched

    return {"mean": mean, "components": comps, "centers": centers, "alive": alive, "m": float(m)}

def predict(model, cls_raw):
    X = (l2(cls_raw) - model["mean"]) @ model["components"].T
    alive = np.asarray(model["alive"], bool)
    U = memberships(X, model["centers"], float(model["m"]),
                    np.broadcast_to(alive[None, :], (len(X), len(alive))))
    return (U / U.max(axis=1, keepdims=True))[:, :-1]

def load_model(path):
    return dict(np.load(path, allow_pickle=False))

####################### validation ##############

def make_folds(Yfull, paths, sources, augmented, n_folds, seed):
    rng = np.random.default_rng(seed)
    originals = np.flatnonzero(augmented == 0)
    n_per = Yfull[originals].sum(0)

    rarity = lambda i: min(n_per[k] for k in np.flatnonzero(Yfull[i]))
    order = sorted(rng.permutation(originals), key=rarity)

    cnt, tot = np.zeros((n_folds, Yfull.shape[1])), np.zeros(n_folds)
    fold_of = {}

    for i in order:
        ks = np.flatnonzero(Yfull[i])
        if any(n_per[k] < 2 for k in ks):
            fold_of[paths[i]] = -1
            continue
        rare = min(ks, key=lambda k: n_per[k])
        f = min(range(n_folds), key=lambda f: (cnt[f, rare], tot[f], rng.random()))
        cnt[f, ks] += 1
        tot[f] += 1
        fold_of[paths[i]] = f

    return np.array([fold_of[s] for s in sources])

def mean_ap(S, Y):
    ks = [k for k in range(Y.shape[1]) if Y[:, k].sum() > 0]
    return float(np.mean([average_precision_score(Y[:, k], S[:, k]) for k in ks]))

def best_threshold(S, Y, grid):
    """return threshold with best F1 score"""
    true = Y == 1
    f1s = []
    for t in grid:
        pred = S >= t
        tp, fp, fn = (pred & true).sum(), (pred & ~true).sum(), (~pred & true).sum()
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    f1s = np.array(f1s)
    plateau = grid[f1s >= f1s.max() - 1e-9]  
    return float(np.median(plateau)), float(f1s.max())

############# main ##############

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", required=True)
    ap.add_argument("--out", default="fkm_model.npz")
    ap.add_argument("--m", type=float, nargs="+",
                    default=[1.1, 1.2, 1.3, 1.5, 1.7, 2.0, 3.0])
    ap.add_argument("--pca", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--mode", nargs="+", choices=["constrained", "free"], default=["constrained", "free"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--no-aug", action="store_true",
                    help="train on originals only, to measure the gain of augmentation")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if min(args.m) <= 1:
        raise SystemExit("m must be greater than 1")

    data = np.load(args.embeddings)
    cls = data["embeddings"].astype(np.float32)
    paths, sources, augmented = data["paths"], data["sources"], data["augmented"]
    names, Y = multi_hot(data["buildings"])
    K, N = len(names), len(Y)
    Yfull = with_none(Y)
    fold = make_folds(Yfull, paths, sources, augmented, args.folds, args.seed)
    usable = augmented == 0 if args.no_aug else np.ones(N, bool)

    splits = []
    for f in range(args.folds):
        val = (fold == f) & (augmented == 0)
        if val.any():
            splits.append((usable & (fold != f), val))

    y_val = np.concatenate([Y[v] for _, v in splits])
    max_dim = min(min(tr.sum() for tr, _ in splits), cls.shape[1])
    dims = sorted({min(d, max_dim) for d in args.pca})

    print(f"{N} images, {K} buildings, {int((Y.sum(1) > 1).sum())} with several buildings, "
          f"{int((Y.sum(1) == 0).sum())} without any building")
    print(f"{len(y_val)} validation originals in {len(splits)} folds, PCA dims {dims}\n")

    grid = np.linspace(0.05, 0.95, 91) #threshold grid
    results = []
    for mode, dim, m in itertools.product(args.mode, dims, args.m):
        S = np.concatenate([
            predict(fit(cls[tr], Yfull[tr], dim, m, mode), cls[v]) for tr, v in splits])
        t, f1 = best_threshold(S, y_val, grid)
        r = {"mode": mode, "pca": dim, "m": m, "mAP": mean_ap(S, y_val),
             "threshold": t, "F1": f1}
        results.append(r)

        print(f"{mode:11s} pca={dim:3d} m={m:<4} mAP={r['mAP']:.3f} "
              f"best F1={f1:.3f} at t={t:.2f}")

    best = min(results, key=lambda r: (-round(r["mAP"], 3), r["mode"] != "constrained",
                                       r["pca"], r["m"]))
    
    print(f"\nBest: mode={best['mode']} pca={best['pca']} m={best['m']} "
          f"(validation mAP {best['mAP']:.3f}, F1 {best['F1']:.3f} at t={best['threshold']:.2f})")
    

    out = Path(args.out)
    with open(out.with_name(out.stem + "_cv.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    final = fit(cls[usable], Yfull[usable], best["pca"], best["m"], best["mode"])
    np.savez(out, classes=np.array(names), thresholds=np.full(K, best["threshold"]),
             embedding_model=str(data["model"]), size=int(data["size"]),
             mode=best["mode"], **final)
    print(f"Final model saved to {out}")


if __name__ == "__main__":
    main()
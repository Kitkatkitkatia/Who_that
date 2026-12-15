
"""Fuzzy k-means on DINOv3 embeddings, with grouped cross-validation over m.

Usage:  python fuzzy_kmeans.py --embeddings emb_train.npz --out fkm_model.npz

One cluster per building. Folds are made of ORIGINAL images: an original and
its augmented copies always stay together, and only originals are scored.
"""
import argparse
import csv

import numpy as np
from scipy.optimize import linear_sum_assignment


def l2_normalize(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def fit_pca(X, dim):
    mean = X.mean(axis=0)
    _, _, Vt = np.linalg.svd(X - mean, full_matrices=False)
    return mean, Vt[:dim]


def memberships(X, centers, m):
    """u_ik proportional to d_ik^(-2/(m-1)), computed in log space for stability."""
    d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    logu = -np.log(np.maximum(d2, 1e-12)) / (m - 1)
    logu -= logu.max(axis=1, keepdims=True)
    u = np.exp(logu)
    return u / u.sum(axis=1, keepdims=True)


def fuzzy_kmeans(X, centers, m, max_iter=300, tol=1e-6):
    for _ in range(max_iter):
        w = memberships(X, centers, m) ** m
        new = (w.T @ X) / np.maximum(w.sum(axis=0)[:, None], 1e-300)
        shift = np.abs(new - centers).max()
        centers = new
        if shift < tol:
            break
    u = memberships(X, centers, m)
    objective = ((u ** m) * ((X[:, None, :] - centers[None]) ** 2).sum(axis=2)).sum()
    return centers, u, objective


def fit(X_raw, y, n_classes, m, dim, init, seed, restarts=10):
    """Return everything needed to predict building memberships."""
    mean, comps = fit_pca(l2_normalize(X_raw), dim)
    X = (l2_normalize(X_raw) - mean) @ comps.T
    if init == "labels":  # start each cluster at the mean of one building
        start = np.stack([X[y == k].mean(axis=0) for k in range(n_classes)])
        centers, u, _ = fuzzy_kmeans(X, start, m)
    else:  # unsupervised: keep the best of several random starts
        rng = np.random.default_rng(seed)
        runs = [fuzzy_kmeans(X, X[rng.choice(len(X), n_classes, replace=False)], m)
                for _ in range(restarts)]
        centers, u, _ = min(runs, key=lambda r: r[2])
    # Match clusters to buildings (one-to-one) using the training labels
    overlap = np.eye(n_classes)[y].T @ u            # building x cluster
    _, cluster_of_building = linear_sum_assignment(-overlap)
    return {"mean": mean, "components": comps,
            "centers": centers[cluster_of_building], "m": m}  # column k = building k


def predict(model, X_raw):
    X = (l2_normalize(X_raw) - model["mean"]) @ model["components"].T
    return memberships(X, model["centers"], model["m"])


def make_folds(y, sources, augmented, n_folds, seed):
    """Spread each building's originals over the folds. -1 = always in training."""
    rng = np.random.default_rng(seed)
    fold_of = {}
    offset = 0
    for k in np.unique(y):
        originals = sorted(sources[(y == k) & (augmented == 0)])
        if len(originals) < 2:  # cannot hold out the only photo of a building
            fold_of.update({s: -1 for s in originals})
            continue
        for i, s in enumerate(rng.permutation(originals)):
            fold_of[s] = (offset + i) % n_folds
        offset += len(originals)
    return np.array([fold_of[s] for s in sources])


def scores(U, y):
    """Metrics averaged per building, so that each building weighs the same."""
    p_true = U[np.arange(len(y)), y]
    loss = -np.log(np.clip(p_true, 1e-12, 1))
    correct = U.argmax(axis=1) == y
    per_class = lambda v: float(np.mean([v[y == k].mean() for k in np.unique(y)]))
    return {"log_loss": per_class(loss), "accuracy": per_class(correct),
            "max_membership": float(U.max(axis=1).mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--embeddings", required=True)
    ap.add_argument("--out", default="fkm_model.npz")
    ap.add_argument("--m", type=float, nargs="+",
                    default=[1.05, 1.1, 1.15, 1.2, 1.3, 1.5, 1.7, 2.0])
    ap.add_argument("--pca", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--init", choices=["labels", "random"], default="labels")
    ap.add_argument("--no-aug", action="store_true",
                    help="train on originals only, to measure the gain of augmentation")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if min(args.m) <= 1:
        raise SystemExit("m must be greater than 1")

    data = np.load(args.embeddings)
    X, augmented, sources = data["embeddings"], data["augmented"], data["sources"]
    names, y = np.unique(data["buildings"], return_inverse=True)
    K = len(names)
    fold = make_folds(y, sources, augmented, args.folds, args.seed)
    usable = augmented == 0 if args.no_aug else np.ones(len(y), bool)

    splits = []
    for f in range(args.folds):
        val = (fold == f) & (augmented == 0)
        if val.any():
            splits.append((usable & (fold != f), val))
    if not splits:
        raise SystemExit("No building has 2 or more originals: cannot cross-validate.")
    max_dim = min(min(tr.sum() for tr, _ in splits), X.shape[1])
    dims = sorted({min(d, max_dim) for d in args.pca})
    n_val = sum(v.sum() for _, v in splits)
    print(f"{K} buildings, {int((augmented == 0).sum())} originals "
          f"({n_val} used for validation), {len(splits)} folds, PCA dims {dims}")

    results = []
    for dim in dims:
        for m in args.m:
            U = np.concatenate([
                predict(fit(X[tr], y[tr], K, m, dim, args.init, args.seed), X[val])
                for tr, val in splits])
            y_val = np.concatenate([y[val] for _, val in splits])
            r = {"pca": dim, "m": m, **scores(U, y_val)}
            results.append(r)
            print(f"pca={dim:3d} m={m:<4} log_loss={r['log_loss']:.3f} "
                  f"accuracy={r['accuracy']:.3f} max_u={r['max_membership']:.3f}")

    # Lowest log loss; ties go to the smaller PCA dimension, then the smaller m
    best = min(results, key=lambda r: (round(r["log_loss"], 4), r["pca"], r["m"]))
    print(f"\nBest: m={best['m']} pca={best['pca']} "
          f"(log_loss={best['log_loss']:.3f}, accuracy={best['accuracy']:.3f}, "
          f"chance={1 / K:.3f})")

    with open(args.out.removesuffix(".npz") + "_cv.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    final = fit(X[usable], y[usable], K, best["m"], best["pca"], args.init, args.seed)
    np.savez(args.out, buildings=names, embedding_model=data["model"],
             size=data["size"], **final)
    print(f"Final model (all training data) saved to {args.out}")


if __name__ == "__main__":
    main()

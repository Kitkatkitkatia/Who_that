"""Train a multi-label building classifier on cached DINOv3 features.

Usage:  python train_multilabel_head_c.py --embeddings emb_train.npz --out building_head.pt

Replaces fuzzy_kmeans.py. One sigmoid per building (an image may contain several),
a CLS branch plus a per-patch branch pooled with top-k (multiple-instance learning).
Validation = a held-out part of the ORIGINAL images: an original and its augmented
copies always stay on the same side. Per-building thresholds are tuned on it.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score


class Head(nn.Module):
    def __init__(self, dim, n_classes, topk_frac=0.05, dropout=0.2):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.cls = nn.Linear(dim, n_classes)
        self.patch = nn.Linear(dim, n_classes)
        self.topk_frac = topk_frac

    def patch_logits(self, patches):                       # (B, N, C): use for heatmaps
        return self.patch(self.drop(patches))

    def forward(self, cls, patches, mask=None):
        p = self.patch_logits(patches)
        if mask is not None:                               # patch dropout (training only)
            p = p.masked_fill(~mask.unsqueeze(-1), -1e4)
        k = max(1, int(p.shape[1] * self.topk_frac))
        return self.cls(self.drop(cls)) + p.topk(k, dim=1).values.mean(1)


def pick_device():
    return ("cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu")


def multi_hot(strings, names=None):
    """'A;B' strings -> (building names, (N, K) 0/1 matrix). '' = no known building."""
    lists = [[b for b in str(s).split(";") if b] for s in strings]
    if names is None:
        names = sorted({b for l in lists for b in l})
    index = {n: k for k, n in enumerate(names)}
    Y = np.zeros((len(lists), len(names)), np.float32)
    for i, l in enumerate(lists):
        for b in l:
            Y[i, index[b]] = 1
    return names, Y


def load_features(npz_path):
    npz_path = Path(npz_path)
    data = np.load(npz_path)
    patches = np.load(npz_path.parent / str(data["patch_file"]), mmap_mode="r")
    return data, data["embeddings"].astype(np.float32), patches


def fetch(cls, patches, idx, dev):
    return (torch.from_numpy(cls[idx]).to(dev),
            torch.from_numpy(np.asarray(patches[idx])).to(dev).float())


@torch.inference_mode()
def predict_probs(head, cls, patches, rows, dev, bs=64):
    head.eval()
    rows = np.asarray(rows)
    out = []
    for i in range(0, len(rows), bs):
        c, p = fetch(cls, patches, rows[i:i + bs], dev)
        out.append(torch.sigmoid(head(c, p)).cpu())
    return torch.cat(out).numpy()


def mean_ap(probs, Y):
    ks = [k for k in range(Y.shape[1]) if Y[:, k].sum() > 0]
    return float(np.mean([average_precision_score(Y[:, k], probs[:, k]) for k in ks])) if ks else float("nan")


def train(cls, patches, Y, rows, args, dev, val=None):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    head = Head(cls.shape[1], Y.shape[1], args.topk, args.dropout).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    pos = Y[rows].sum(0).clip(min=1)                       # rare buildings weigh more
    pos_weight = torch.tensor(np.clip((len(rows) - pos) / pos, 1, 20)).float().to(dev)
    for ep in range(args.epochs):
        head.train()
        order, total = rng.permutation(rows), 0.0
        for i in range(0, len(order), args.batch_size):
            idx = order[i:i + args.batch_size]
            c, p = fetch(cls, patches, idx, dev)
            y = torch.from_numpy(Y[idx]).to(dev)
            mask = torch.rand(p.shape[:2], device=dev) > args.patch_drop
            loss = F.binary_cross_entropy_with_logits(head(c, p, mask), y, pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        if ep % 5 == 4 or ep == args.epochs - 1:
            msg = f"epoch {ep + 1:3d}  train loss {total / len(order):.4f}"
            if val is not None:
                msg += f"  val mAP {mean_ap(predict_probs(head, cls, patches, val, dev), Y[val]):.3f}"
            print(msg)
    return head


def pick_validation(sources, augmented, Y, ratio, seed):
    """Hold out ~ratio of the originals, keeping >= 1 original per building in training."""
    rng = np.random.default_rng(seed)
    originals = rng.permutation(np.flatnonzero(augmented == 0))
    left = Counter(int(k) for i in originals for k in np.flatnonzero(Y[i]))
    want = max(1, round(len(originals) * ratio))
    val = []
    for i in originals:
        if len(val) >= want:
            break
        ks = [int(k) for k in np.flatnonzero(Y[i])]
        if all(left[k] > 1 for k in ks):
            val.append(i)
            for k in ks:
                left[k] -= 1
    val = np.array(val, dtype=int)
    train_rows = np.flatnonzero(~np.isin(sources, sources[val]))
    return train_rows, val


def best_threshold(p, y, grid):
    f1s = []
    for t in grid:
        pred = p >= t
        tp = (pred & (y == 1)).sum()
        fp = (pred & (y == 0)).sum()
        fn = (~pred & (y == 1)).sum()
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(grid[int(np.argmax(f1s))]), float(max(f1s))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--embeddings", required=True)
    ap.add_argument("--out", default="building_head.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--topk", type=float, default=0.05, help="fraction of patches pooled")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--patch-drop", type=float, default=0.25)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--refit", action="store_true",
                    help="after tuning thresholds, retrain on ALL data and save that model")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dev = pick_device()
    data, cls, patches = load_features(args.embeddings)
    names, Y = multi_hot(data["buildings"])
    K, N = len(names), len(Y)
    print(f"{N} images, {K} buildings, {int((Y.sum(1) > 1).sum())} images with several buildings, "
          f"{int((Y.sum(1) == 0).sum())} without any building, device {dev}")

    train_rows, val = pick_validation(data["sources"], data["augmented"], Y, args.val_ratio, args.seed)
    print(f"training rows: {len(train_rows)}   validation originals: {len(val)}")
    head = train(cls, patches, Y, train_rows, args, dev, val)

    pv, yv = predict_probs(head, cls, patches, val, dev), Y[val]
    grid = np.linspace(0.05, 0.95, 91)
    thresholds = np.full(K, 0.5)
    print(f"\n{'building':30s} {'val+':>4s} {'AP':>6s} {'thr':>5s} {'F1':>6s}")
    for k, name in enumerate(names):
        if yv[:, k].sum() == 0:
            print(f"{name:30s} {0:4d}   no validation example: default threshold 0.5")
            continue
        thresholds[k], f1 = best_threshold(pv[:, k], yv[:, k], grid)
        print(f"{name:30s} {int(yv[:, k].sum()):4d} {average_precision_score(yv[:, k], pv[:, k]):6.3f} "
              f"{thresholds[k]:5.2f} {f1:6.3f}")
    print(f"\nvalidation mAP: {mean_ap(pv, yv):.3f}")

    if args.refit:
        print("\nRefitting on all data...")
        head = train(cls, patches, Y, np.arange(N), args, dev)

    torch.save({"head": head.state_dict(), "classes": names,
                "thresholds": [float(t) for t in thresholds],
                "topk_frac": args.topk, "dim": int(cls.shape[1]),
                "embedding_model": str(data["model"]), "size": int(data["size"])}, args.out)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()


"""Evaluate a multi-label building model on test embeddings (either model type).

Usage:
  python evaluate_building_c.py --model building_head.pt --embeddings emb_test.npz
  python evaluate_building_c.py --model fkm_model.npz    --embeddings emb_test.npz
  python evaluate_building_c.py --model fkm_model.npz    --embeddings emb_test.npz --threshold 0.5

--type head|fkm|auto chooses the model: "head" = train_multilabel_head_c.py (.pt),
"fkm" = train_fuzzy_kmeans_c.py (.npz). With auto (default) it follows the extension.
Both go through exactly the same metrics, so the numbers can be compared directly.

The labels come from the manifest of the test folder (several buildings per image
are supported). By default the thresholds tuned on validation data are used;
--threshold overrides all of them. Scores: head = sigmoid probability, fkm = relative
membership u_k / max u (1 = best cluster); thresholds are not comparable across types.
Keep train_multilabel_head_c.py and train_fuzzy_kmeans_c.py in the same folder
(torch is only needed for the head).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from train_fuzzy_k_means_c import load_model, multi_hot, predict as fkm_predict


def load_head_scores(path, embeddings):
    import torch
    from train_multilabel_head_c import Head, load_features, pick_device, predict_probs
    ckpt = torch.load(path, map_location="cpu")
    data, cls, patches = load_features(embeddings)
    names = list(ckpt["classes"])
    dev = pick_device()
    head = Head(ckpt["dim"], len(names), ckpt["topk_frac"]).to(dev)
    head.load_state_dict(ckpt["head"])
    scores = predict_probs(head, cls, patches, np.arange(len(cls)), dev)
    return ckpt, data, names, scores


def load_fkm_scores(path, embeddings):
    model = load_model(path)
    data = np.load(embeddings)
    names = [str(n) for n in model["classes"]]
    return model, data, names, fkm_predict(model, data["embeddings"].astype(np.float32))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--embeddings", required=True)
    ap.add_argument("--type", choices=["auto", "head", "fkm"], default="auto")
    ap.add_argument("--threshold", type=float, help="one threshold for every building (0 to 1)")
    args = ap.parse_args()
    if args.threshold is not None and not 0 < args.threshold < 1:
        raise SystemExit("--threshold must be in (0, 1)")
    kind = args.type
    if kind == "auto":
        kind = "fkm" if Path(args.model).suffix == ".npz" else "head"

    # Cheap checks first (no model loading needed)
    data = np.load(args.embeddings)
    if data["augmented"].any():
        raise SystemExit("These embeddings contain augmented images: not a test set.")

    loader = load_fkm_scores if kind == "fkm" else load_head_scores
    ckpt, data, names, scores = loader(args.model, args.embeddings)
    if str(ckpt["embedding_model"]) != str(data["model"]) or int(ckpt["size"]) != int(data["size"]):
        raise SystemExit("Test and training embeddings use a different DINOv3 model or image size.")
    unknown = {b for s in data["buildings"] for b in str(s).split(";") if b} - set(names)
    if unknown:
        raise SystemExit(f"Buildings in the test set that the model does not know: {sorted(unknown)}")
    _, Y = multi_hot(data["buildings"], names)
    paths = [str(p) for p in data["paths"]]
    N, K = Y.shape

    thr = np.full(K, args.threshold) if args.threshold is not None else np.array(ckpt["thresholds"])
    pred = scores >= thr
    true = Y == 1

    detail = (f"mode={ckpt['mode']}, m={float(ckpt['m']):g}, PCA {ckpt['components'].shape[0]}"
              if kind == "fkm" else "multi-label head")
    print(f"Model: {kind} ({detail}), thresholds "
          f"{'forced to ' + str(args.threshold) if args.threshold else 'from validation'}")
    tp, fp, fn = int((pred & true).sum()), int((pred & ~true).sum()), int((~pred & true).sum())
    labelled = true.any(axis=1)
    top1 = true[np.arange(N), scores.argmax(1)][labelled].mean() if labelled.any() else float("nan")
    print(f"Images: {N}   ({int(labelled.sum())} with buildings, {int((~labelled).sum())} without)")
    print(f"Precision: {tp / max(tp + fp, 1):.3f}  Recall: {tp / max(tp + fn, 1):.3f}  "
          f"F1: {2 * tp / max(2 * tp + fp + fn, 1):.3f}")
    print(f"Exactly right (all buildings, nothing extra): {(pred == true).all(axis=1).sum()}/{N}")
    print(f"Top-1 hit (best-scoring building is a true one): {top1:.3f}")
    if (~labelled).any():
        print(f"False alarms on images without any known building: "
              f"{pred[~labelled].any(axis=1).sum()}/{int((~labelled).sum())}")

    aps = []
    print(f"\n{'building':30s} {'true':>4s} {'found':>5s} {'extra':>5s} {'AP':>6s}")
    for k, name in enumerate(names):
        n_true = int(true[:, k].sum())
        found = int((pred[:, k] & true[:, k]).sum())
        extra = int((pred[:, k] & ~true[:, k]).sum())
        if n_true:
            ap_k = average_precision_score(Y[:, k], scores[:, k])
            aps.append(ap_k)
            print(f"{name:30s} {n_true:4d} {found:5d} {extra:5d} {ap_k:6.3f}")
        elif extra:
            print(f"{name:30s} {0:4d} {found:5d} {extra:5d}      -")
    print(f"\nmAP over buildings present in the test set: {np.mean(aps):.3f}")

    print("\nMistakes:")
    wrong = np.flatnonzero((pred != true).any(axis=1))
    for i in wrong:
        missed = [f"{names[k]} ({scores[i, k]:.2f})" for k in np.flatnonzero(true[i] & ~pred[i])]
        extra = [f"{names[k]} ({scores[i, k]:.2f})" for k in np.flatnonzero(pred[i] & ~true[i])]
        print(f"  {paths[i]}: missed={missed or '-'} extra={extra or '-'}")
    if not len(wrong):
        print("  none")

    stem = f"{Path(args.model).stem}_{Path(args.embeddings).stem}"
    out = f"results_{stem}.csv"
    prefix = "s_" if kind == "fkm" else "p_"
    with open(out, "w", newline="", encoding="utf-8") as f:
        fields = ["file", "true", "predicted", "correct"] + [f"{prefix}{n}" for n in names]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i in range(N):
            row = {"file": paths[i],
                   "true": ";".join(names[k] for k in np.flatnonzero(true[i])),
                   "predicted": ";".join(names[k] for k in np.flatnonzero(pred[i])),
                   "correct": int((pred[i] == true[i]).all())}
            row.update({f"{prefix}{n}": round(float(scores[i, k]), 4) for k, n in enumerate(names)})
            writer.writerow(row)
    print(f"\nDetails saved to {out}")


if __name__ == "__main__":
    main()
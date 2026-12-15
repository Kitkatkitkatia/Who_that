
"""Evaluate a trained fuzzy k-means model on test embeddings.

Single building per image (label = subfolder name):
  python evaluate.py --model fkm_model.npz --embeddings emb_test.npz
  python evaluate.py --model fkm_model.npz --embeddings emb_snow.npz
  python evaluate.py --model fkm_model.npz --embeddings emb_test.npz --match emb_snow.npz

Several buildings per image (labels file with the columns file,buildings;
for example:  photo1.jpg,Library;Town Hall):
  python evaluate.py --model fkm_model.npz --embeddings emb_multi.npz \\
                     --labels multi_labels.csv --threshold 0.5

Keep fuzzy_kmeans.py in the same folder.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from fuzzy_kmeans import predict, scores
from huggingface_hub import login


def wilson(correct, n, z=1.96):
    """95% confidence interval of a proportion, usable with small samples."""
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def single_label(U, truth, names, paths):
    index = {n: k for k, n in enumerate(names)}
    unknown = sorted(set(truth) - set(index))
    if unknown:
        raise SystemExit(f"Labels not known by the model: {unknown}. "
                         "Use --labels for multi-building images.")
    y = np.array([index[t] for t in truth])
    order = np.argsort(-U, axis=1)
    correct = order[:, 0] == y
    top = min(3, len(names))
    s = scores(U, y)
    low, high = wilson(correct.sum(), len(y))
    print(f"Images: {len(y)}   buildings tested: {len(set(truth))}/{len(names)}")
    print(f"Accuracy:            {correct.mean():.3f}  ({correct.sum()}/{len(y)}, "
          f"95% CI about {low:.2f}-{high:.2f})")
    print(f"Accuracy per building (average): {s['accuracy']:.3f}")
    print(f"Top-{top} accuracy:      {(order[:, :top] == y[:, None]).any(axis=1).mean():.3f}")
    print(f"Log loss (per building average): {s['log_loss']:.3f}")
    print(f"Chance level:        {1 / len(names):.3f}\n\nPer building:")
    for k in np.unique(y):
        print(f"  {names[k]:30s} {correct[y == k].sum()}/{(y == k).sum()}")
    print("\nMistakes:")
    for i in np.flatnonzero(~correct):
        print(f"  {paths[i]} -> {names[order[i, 0]]} (u={U[i, order[i, 0]]:.2f}, "
              f"true u={U[i, y[i]]:.2f})")
    if correct.all():
        print("  none")
    return [{"file": paths[i], "true": truth[i], "predicted": names[order[i, 0]],
             "correct": int(correct[i])} for i in range(len(y))]


def multi_label(U, paths, names, labels_file, threshold):
    with open(labels_file, encoding="utf-8-sig") as f:
        labels = {r["file"].strip(): {b.strip() for b in r["buildings"].split(";")
                                      if b.strip()}
                  for r in csv.DictReader(f)}
    missing = [p for p in paths if p not in labels]
    if missing:
        raise SystemExit(f"No label for: {missing}")
    unknown = set().union(*(labels[p] for p in paths)) - set(names) - {"unknown"}
    if unknown:
        raise SystemExit(f"Unrecognised names (typo?): {sorted(unknown)}")

    tp = fp = fn = exact = 0
    rows = []
    for i, path in enumerate(paths):
        true = labels[path] - {"unknown"}
        pred = {str(names[k]) for k in np.flatnonzero(U[i] >= threshold * U[i].max())}
        tp += len(true & pred)
        fp += len(pred - true)
        fn += len(true - pred)
        exact += true == pred
        rows.append({"file": path, "true": ";".join(sorted(true)),
                     "predicted": ";".join(sorted(pred)), "correct": int(true == pred)})
        print(f"{path}: true={sorted(true)} predicted={sorted(pred)}")
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    print(f"\nImages: {len(paths)}   threshold t={threshold}")
    print(f"Precision: {precision:.3f}  Recall: {recall:.3f}  "
          f"F1: {2 * tp / max(2 * tp + fp + fn, 1):.3f}")
    print(f"Exactly right: {exact}/{len(paths)}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--embeddings", required=True)
    ap.add_argument("--labels", help="CSV for multi-building images")
    ap.add_argument("--threshold", type=float,
                    help="keep buildings with u >= threshold * highest u (0 to 1)")
    ap.add_argument("--match", help="other embeddings file: only evaluate the "
                                    "buildings that also appear in it")
    args = ap.parse_args()
    if args.labels and (args.threshold is None or not 0 < args.threshold <= 1):
        raise SystemExit("--labels needs --threshold in (0, 1], chosen on validation data")

    login()

    model = np.load(args.model)
    data = np.load(args.embeddings)
    if (str(model["embedding_model"]) != str(data["model"])
            or int(model["size"]) != int(data["size"])):
        raise SystemExit("Test and training embeddings use a different DINOv3 "
                         "model or image size.")
    if data["augmented"].any():
        raise SystemExit("These embeddings contain augmented images: not a test set.")

    X, paths, truth = data["embeddings"], data["paths"], data["buildings"]
    if args.match:
        keep = np.isin(truth, np.load(args.match)["buildings"])
        if not keep.any():
            raise SystemExit("No building in common.")
        X, paths, truth = X[keep], paths[keep], truth[keep]

    names = [str(n) for n in model["buildings"]]
    U = predict(model, X)
    paths = [str(p) for p in paths]
    if args.labels:
        rows = multi_label(U, paths, names, args.labels, args.threshold)
    else:
        rows = single_label(U, [str(t) for t in truth], names, paths)

    for i, row in enumerate(rows):  # add all memberships for error analysis
        row.update({f"u_{n}": round(float(U[i, k]), 4) for k, n in enumerate(names)})
    stem = f"{Path(args.model).stem}_{Path(args.embeddings).stem}"
    out = f"results_{stem}{'_matched' if args.match else ''}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nDetails saved to {out}")


if __name__ == "__main__":
    main()
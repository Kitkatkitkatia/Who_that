
"""Split <data>/<building>/<images> into train/ and test/, stratified by building.

Usage:  python split_dataset.py --data dataset --out data_split
Originals are copied, never moved. Run it ONCE and keep the result.
"""
import argparse
import csv
import random
import shutil
from pathlib import Path

from PIL import Image, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def dhash(path, size=8):
    """Small perceptual hash, used to detect near-identical photos."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("L").resize((size + 1, size))
        px = im.tobytes()
    bits = 0
    for row in range(size):
        for col in range(size):
            i = row * (size + 1) + col
            bits = (bits << 1) | (px[i] > px[i + 1])
    return bits


def group_near_duplicates(paths, max_distance):
    """Group similar images so that a group is never split across train/test."""
    groups = []  # list of lists of (path, hash)
    for path in paths:
        h = dhash(path)
        matches = [g for g in groups
                   if any(bin(h ^ other).count("1") <= max_distance for _, other in g)]
        merged = [(path, h)]
        for g in matches:
            merged += g
            groups.remove(g)
        groups.append(merged)
    return [sorted(p for p, _ in g) for g in groups]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data_split"))
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dup-distance", type=int, default=5,
                    help="max hash distance to treat two photos as duplicates")
    args = ap.parse_args()

    if args.out.exists():
        raise SystemExit(f"{args.out} already exists. Delete it only if you really "
                         "want a new test set.")
    buildings = sorted(d for d in args.data.iterdir() if d.is_dir())
    if not buildings:
        raise SystemExit(f"No building folders found in {args.data}")

    rng = random.Random(args.seed)
    rows = []
    for folder in buildings:
        files = sorted(f for f in folder.iterdir() if f.is_file())
        images = [f for f in files if f.suffix.lower() in EXTENSIONS]
        for f in files:
            if f not in images and not f.name.startswith("."):
                print(f"WARNING: skipped unsupported file {f}")

        groups = group_near_duplicates(images, args.dup_distance)
        rng.shuffle(groups)
        # At least 1 test image per building, about test_ratio of the images overall
        wanted = max(1, int(len(images) * args.test_ratio + 0.5))
        test, n_train_groups = [], len(groups)
        for g in groups:
            # Always leave at least one group for training
            if n_train_groups > 1 and len(test) + len(g) <= wanted:
                test += g
                n_train_groups -= 1

        for img in images:
            split = "test" if img in test else "train"
            dest = args.out / split / folder.name / img.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, dest)
            rows.append({"split": split, "building": folder.name, "file": img.name})

        print(f"{folder.name:30s} train={len(images) - len(test):2d} test={len(test):2d}")
        if not test:
            print(f"WARNING: {folder.name} has no test image (too few distinct photos)")
        if len(images) - len(test) < 2:
            print(f"NOTE: {folder.name} has fewer than 2 training images")

    if not rows:
        raise SystemExit("No images found.")
    with open(args.out / "split.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "building", "file"])
        writer.writeheader()
        writer.writerows(rows)
    n_test = sum(r["split"] == "test" for r in rows)
    print(f"\nTotal: {len(rows) - n_test} train, {n_test} test -> {args.out}")


if __name__ == "__main__":
    main()

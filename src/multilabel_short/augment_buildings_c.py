"""Augment the TRAINING images only (rotation, zoom, perspective, colors).

Usage:  python augment_buildings_c.py --train data_split/train --out data_split/train_aug
Reads <train>/manifest.csv (made by split_buildings.py). Every building is filled
up to --target images (originals included). An augmented copy inherits ALL the
labels of its original, so a photo with two buildings stays a two-building photo.
manifest.csv of the output records which original every image comes from.
"""
import argparse
import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


def rotate(im, rng, max_deg=10):
    """Small rotation, then crop so that no black corners remain."""
    angle = rng.uniform(-max_deg, max_deg)
    w, h = im.size
    a = math.radians(abs(angle))
    scale = min(w / (w * math.cos(a) + h * math.sin(a)),
                h / (w * math.sin(a) + h * math.cos(a)))
    im = im.rotate(angle, resample=Image.BICUBIC)
    cw, ch = int(w * scale), int(h * scale)
    left, top = (w - cw) // 2, (h - ch) // 2
    return im.crop((left, top, left + cw, top + ch))


def zoom(im, rng, min_scale):
    """Random crop (zoom in). Keep min_scale high so that no labelled building is cut out."""
    w, h = im.size
    s = rng.uniform(min_scale, 1.0)
    cw, ch = int(w * s), int(h * s)
    left, top = rng.randint(0, w - cw), rng.randint(0, h - ch)
    return im.crop((left, top, left + cw, top + ch)).resize((w, h), Image.LANCZOS)


def perspective(im, rng, strength=0.06):
    """Simulate another viewpoint by pulling the corners slightly inwards."""
    w, h = im.size
    j = lambda size: rng.uniform(0, strength) * size
    quad = (j(w), j(h), j(w), h - j(h), w - j(w), h - j(h), w - j(w), j(h))
    return im.transform((w, h), Image.QUAD, quad, resample=Image.BICUBIC)


def colors(im, rng):
    """Mimic changes in lighting, weather and camera."""
    for enhancer, amount in ((ImageEnhance.Brightness, 0.3),
                             (ImageEnhance.Contrast, 0.25),
                             (ImageEnhance.Color, 0.25)):
        im = enhancer(im).enhance(rng.uniform(1 - amount, 1 + amount))
    shift = rng.uniform(-0.08, 0.08)
    arr = np.asarray(im, dtype=np.float32) * np.array([1 + shift, 1, 1 - shift])
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def augment(im, rng, hflip=False, min_zoom=0.7):
    if hflip and rng.random() < 0.5:
        im = ImageOps.mirror(im)
    if rng.random() < 0.7:
        im = rotate(im, rng)
    if rng.random() < 0.5:
        im = perspective(im, rng)
    im = zoom(im, rng, min_zoom)
    im = colors(im, rng)
    if rng.random() < 0.2:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    return im


def load(path, max_side):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    return im


def plan_copies(rows, target, rng):
    """How many augmented copies each original gets.

    A copy counts for EVERY building it contains. Greedy: always help the building
    that currently has the fewest images, using its least-copied original.
    """
    count = Counter(b for r in rows for b in r["labels"])
    holders = defaultdict(list)
    for i, r in enumerate(rows):
        for b in r["labels"]:
            holders[b].append(i)
    copies = [0] * len(rows)
    while True:
        lacking = [b for b in count if count[b] < target]
        if not lacking:
            return copies
        b = min(lacking, key=lambda b: (count[b], b))
        i = min(holders[b], key=lambda i: (copies[i], rng.random()))
        copies[i] += 1
        for x in rows[i]["labels"]:
            count[x] += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target", type=int, default=40, help="images per building")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--hflip", action="store_true",
                    help="mirroring: only for symmetric buildings without signs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if "test" in args.train.resolve().parts[-2:]:
        raise SystemExit("Refusing to augment the test set.")
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists. Delete it first.")
    manifest = args.train / "manifest.csv"
    if not manifest.exists():
        raise SystemExit(f"{manifest} not found: run split_buildings.py first.")

    with open(manifest, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("Empty manifest.")
    for r in rows:
        r["labels"] = [b for b in r["buildings"].split(";") if b]

    rng = random.Random(args.seed)
    copies = plan_copies(rows, args.target, rng)

    args.out.mkdir(parents=True)
    out_rows = []
    for i, r in enumerate(rows):
        src = args.train / r["path"]
        im = load(src, args.max_side)
        stem = f"{src.stem}_{src.suffix[1:].lower()}"
        name = f"{stem}.jpg"
        im.save(args.out / name, quality=95)
        out_rows.append({"path": name, "buildings": r["buildings"], "source": name,
                         "augmented": 0})
        # Photos with several buildings: crop gently, or a building may be cut out
        min_zoom = 0.7 if len(r["labels"]) <= 1 else 0.85
        for k in range(copies[i]):
            aug_name = f"{stem}__aug{k:02d}.jpg"
            augment(im, rng, args.hflip, min_zoom).save(args.out / aug_name, quality=95)
            out_rows.append({"path": aug_name, "buildings": r["buildings"],
                             "source": name, "augmented": 1})

    with open(args.out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "buildings", "source", "augmented"])
        writer.writeheader()
        writer.writerows(out_rows)

    total = Counter(b for r in out_rows for b in r["buildings"].split(";") if b)
    orig = Counter(b for r in rows for b in r["labels"])
    for b in sorted(total):
        print(f"{b:30s} {orig[b]:3d} originals -> {total[b]:3d} images")
    print(f"\n{len(rows)} originals + {len(out_rows) - len(rows)} augmented -> {args.out}")


if __name__ == "__main__":
    main()

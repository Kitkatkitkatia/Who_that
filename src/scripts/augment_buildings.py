
"""Augment the TRAINING images only (rotation, zoom, perspective, colors).

Usage:  python augment.py --train data_split/train --out data_split/train_aug
Each building is filled up to --target images (originals included).
manifest.csv records which original every image comes from: use that column
to keep an original and its copies in the same cross-validation fold.
"""
import argparse
import csv
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def rotate(im, rng, max_deg=10):
    """Small rotation, then crop so that no black corners remain."""
    angle = rng.uniform(-max_deg, max_deg)
    w, h = im.size
    a = math.radians(abs(angle))
    # Largest scale of a same-aspect-ratio rectangle that fits in the rotated image
    scale = min(w / (w * math.cos(a) + h * math.sin(a)),
                h / (w * math.sin(a) + h * math.cos(a)))
    im = im.rotate(angle, resample=Image.BICUBIC)
    cw, ch = int(w * scale), int(h * scale)
    left, top = (w - cw) // 2, (h - ch) // 2
    return im.crop((left, top, left + cw, top + ch))


def zoom(im, rng, min_scale=0.7):
    """Random crop (zoom in). Keep min_scale high so the building stays visible."""
    w, h = im.size
    s = rng.uniform(min_scale, 1.0)
    cw, ch = int(w * s), int(h * s)
    left, top = rng.randint(0, w - cw), rng.randint(0, h - ch)
    return im.crop((left, top, left + cw, top + ch)).resize((w, h), Image.LANCZOS)


def perspective(im, rng, strength=0.06):
    """Simulate another viewpoint by pulling the corners slightly inwards."""
    w, h = im.size
    j = lambda size: rng.uniform(0, strength) * size
    # Source quadrilateral lies inside the image: no empty areas
    quad = (j(w), j(h),              # upper left
            j(w), h - j(h),          # lower left
            w - j(w), h - j(h),      # lower right
            w - j(w), j(h))          # upper right
    return im.transform((w, h), Image.QUAD, quad, resample=Image.BICUBIC)


def colors(im, rng):
    """Mimic changes in lighting, weather and camera."""
    for enhancer, amount in ((ImageEnhance.Brightness, 0.3),
                             (ImageEnhance.Contrast, 0.25),
                             (ImageEnhance.Color, 0.25)):
        im = enhancer(im).enhance(rng.uniform(1 - amount, 1 + amount))
    # Slight warm/cool shift (white balance)
    shift = rng.uniform(-0.08, 0.08)
    arr = np.asarray(im, dtype=np.float32) * np.array([1 + shift, 1, 1 - shift])
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def augment(im, rng, hflip=False):
    if hflip and rng.random() < 0.5:
        im = ImageOps.mirror(im)
    if rng.random() < 0.7:
        im = rotate(im, rng)
    if rng.random() < 0.5:
        im = perspective(im, rng)
    im = zoom(im, rng)
    im = colors(im, rng)
    if rng.random() < 0.2:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    return im


def load(path, max_side):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")  # fix phone orientation
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    return im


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

    rng = random.Random(args.seed)
    rows = []
    for folder in sorted(d for d in args.train.iterdir() if d.is_dir()):
        images = sorted(f for f in folder.iterdir() if f.suffix.lower() in EXTENSIONS)
        if not images:
            continue
        dest = args.out / folder.name
        dest.mkdir(parents=True)

        def save(im, name, source, augmented):
            im.save(dest / name, quality=95)
            rows.append({"path": f"{folder.name}/{name}", "building": folder.name,
                         "source": f"{folder.name}/{source}",
                         "augmented": int(augmented)})

        n_aug = max(0, args.target - len(images))
        for i, path in enumerate(images):
            im = load(path, args.max_side)
            stem = f"{path.stem}_{path.suffix[1:].lower()}"
            save(im, f"{stem}.jpg", path.name, False)
            # Share the augmented copies evenly between the originals
            for k in range(n_aug // len(images) + (i < n_aug % len(images))):
                save(augment(im, rng, args.hflip), f"{stem}__aug{k:02d}.jpg",
                     path.name, True)
        print(f"{folder.name:30s} {len(images):2d} originals + {n_aug} augmented")

    if not rows:
        raise SystemExit(f"No images found in {args.train}")
    with open(args.out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

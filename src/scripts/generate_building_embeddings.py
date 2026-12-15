
"""Compute one DINOv3 embedding per image and store them in a .npz file.

Usage:
  python embed.py --images data_split/train_aug --out emb_train.npz
  python embed.py --images data_split/test      --out emb_test.npz

The weights are gated: accept the licence on the model page on Hugging Face,
then run `hf auth login` once.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModel
from huggingface_hub import login

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(root):
    """Return (relative path, building, source original, is augmented) rows."""
    manifest = root / "manifest.csv"
    if manifest.exists():  # augmented training set
        with open(manifest, encoding="utf-8") as f:
            return [(r["path"], r["building"], r["source"], int(r["augmented"]))
                    for r in csv.DictReader(f)]
    rows = []
    for folder in sorted(d for d in root.iterdir() if d.is_dir()):
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in EXTENSIONS:
                rel = f"{folder.name}/{p.name}"
                rows.append((rel, folder.name, rel, 0))
    return rows


def load(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="facebook/dinov3-vith16plus-pretrain-lvd1689m")
    ap.add_argument("--size", type=int, default=448,
                    help="input side in pixels, a multiple of 16")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    login()

    rows = list_images(args.images)
    if not rows:
        raise SystemExit(f"No images found in {args.images}")

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()

    chunks = []
    for i in range(0, len(rows), args.batch_size):
        images = [load(args.images / r[0]) for r in rows[i:i + args.batch_size]]
        inputs = processor(images=images, return_tensors="pt",
                           size={"height": args.size, "width": args.size})
        out = model(**inputs.to(device))
        chunks.append(out.pooler_output.float().cpu().numpy())  # CLS token
        print(f"{min(i + args.batch_size, len(rows))}/{len(rows)}", end="\r")

    paths, buildings, sources, augmented = zip(*rows)
    np.savez_compressed(args.out,
                        embeddings=np.concatenate(chunks),
                        paths=np.array(paths), buildings=np.array(buildings),
                        sources=np.array(sources), augmented=np.array(augmented),
                        model=args.model, size=args.size)
    print(f"\nSaved {len(rows)} embeddings to {args.out}")


if __name__ == "__main__":
    main()
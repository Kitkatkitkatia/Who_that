"""Compute DINOv3 features for every image: one CLS vector AND all patch tokens.

Usage:
  python generate_building_embeddings.py --images data_split/train_aug --out emb_train.npz
  python generate_building_embeddings.py --images data_split/test      --out emb_test.npz

Reads <images>/manifest.csv (made by split_buildings.py / augment_buildings.py).
Writes   emb_train.npz           CLS vectors + metadata (buildings joined by ';')
         emb_train_patches.npy   patch tokens, float16, shape (N, patches, dim)
The patch file is big: N x (size/16)^2 x 1280 x 2 bytes (about 2 MB per image at 448 px).

The weights are gated: accept the licence on the model page on Hugging Face,
then run `hf auth login` once.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import login
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModel


def list_images(root):
    """Return (relative path, buildings string, source original, is augmented) rows."""
    manifest = root / "manifest.csv"
    if not manifest.exists():
        raise SystemExit(f"{manifest} not found: run split_buildings.py "
                         "(and augment_buildings.py for the training set) first.")
    with open(manifest, encoding="utf-8") as f:
        return [(r["path"], r["buildings"], r["source"], int(r["augmented"]))
                for r in csv.DictReader(f)]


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
                    help="input side in pixels, a multiple of 16 (bigger helps small buildings)")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    if args.size % 16:
        raise SystemExit("--size must be a multiple of 16")
    args.out = args.out.with_suffix(".npz")

    login()

    rows = list_images(args.images)
    if not rows:
        raise SystemExit(f"No images found in {args.images}")

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()
    n_reg = getattr(model.config, "num_register_tokens", 4)

    patch_path = args.out.with_name(args.out.stem + "_patches.npy")
    patches, cls_chunks = None, []
    for i in range(0, len(rows), args.batch_size):
        batch = rows[i:i + args.batch_size]
        images = [load(args.images / r[0]) for r in batch]
        inputs = processor(images=images, return_tensors="pt",
                           size={"height": args.size, "width": args.size})
        h = model(**inputs.to(device)).last_hidden_state.float()
        cls, p = h[:, 0], h[:, 1 + n_reg:]            # CLS token, patch tokens
        if patches is None:
            if p.shape[1] != (args.size // 16) ** 2:
                raise SystemExit(f"Unexpected number of patches: {p.shape[1]}")
            patches = np.lib.format.open_memmap(
                patch_path, mode="w+", dtype=np.float16,
                shape=(len(rows), p.shape[1], p.shape[2]))
        patches[i:i + len(batch)] = p.half().cpu().numpy()
        cls_chunks.append(cls.cpu().numpy())
        print(f"{min(i + args.batch_size, len(rows))}/{len(rows)}", end="\r")
    patches.flush()

    paths, buildings, sources, augmented = zip(*rows)
    np.savez_compressed(args.out,
                        embeddings=np.concatenate(cls_chunks),
                        paths=np.array(paths), buildings=np.array(buildings),
                        sources=np.array(sources), augmented=np.array(augmented),
                        model=args.model, size=args.size, grid=args.size // 16,
                        patch_file=patch_path.name)
    print(f"\nSaved {len(rows)} images to {args.out} and {patch_path}")


if __name__ == "__main__":
    main()

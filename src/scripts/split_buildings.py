import argparse
import csv
import hashlib
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
NONE = "(none)" 


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def dhash(path, size=8):
    """hash to detect close images"""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("L").resize((size + 1, size))
        px = im.tobytes()
    bits = 0
    for row in range(size):
        for col in range(size):
            i = row * (size + 1) + col
            bits = (bits << 1) | (px[i] > px[i + 1])
    return bits


def group_near_duplicates(hashes, max_distance):
    """group images with close hash."""
    parent = list(range(len(hashes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(hashes)):
        for j in range(i):
            if bin(hashes[i] ^ hashes[j]).count("1") <= max_distance:
                parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i in range(len(hashes)):
        groups[find(i)].append(i)
    return list(groups.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data_split"))
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dup-distance", type=int, default=5,
                    help="max hash distance to treat two photos as near-duplicates")
    args = ap.parse_args()

    if args.out.exists():
        raise SystemExit(f"{args.out} already exists.")
    folders = sorted(d for d in args.data.iterdir() if d.is_dir())
    if not folders:
        raise SystemExit(f"No building folders found in {args.data}")

    by_hash = {}
    for folder in folders:
        for f in sorted(folder.iterdir()):
            if not f.is_file():
                continue
            if f.suffix.lower() not in EXTENSIONS:
                if not f.name.startswith("."):
                    print(f"WARNING: skipped unsupported file {f}")
                continue
            h = md5(f)
            item = by_hash.setdefault(h, {"path": f, "md5": h, "labels": set()})
            if not folder.name.startswith("_"):
                item["labels"].add(folder.name)
    items = list(by_hash.values())
    if not items:
        raise SystemExit("No images found.")
    print(f"{len(items)} distinct images, "
          f"{sum(len(i['labels']) > 1 for i in items)} with several buildings")

    # find similar images
    groups = group_near_duplicates([dhash(i["path"]) for i in items], args.dup_distance)
    rng = random.Random(args.seed)
    rng.shuffle(groups)

    labels_of = lambda it: it["labels"] or {NONE}
    group_keys = [set().union(*(labels_of(items[i]) for i in g)) for g in groups]
    count = Counter(b for it in items for b in labels_of(it))
    wanted = {b: max(1, int(c * args.test_ratio + 0.5)) for b, c in count.items()}

   # split data
    train_left = Counter(b for keys in group_keys for b in keys)
    test_count, test_groups = Counter(), set()
    for b in sorted(count, key=lambda b: (count[b], b)):
        for gi, g in enumerate(groups):
            if test_count[b] >= wanted[b]:
                break
            if gi in test_groups or b not in group_keys[gi]:
                continue
            if any(train_left[x] <= 1 for x in group_keys[gi]):
                continue
            test_groups.add(gi)
            for x in group_keys[gi]:
                train_left[x] -= 1
            for i in g:
                for x in labels_of(items[i]):
                    test_count[x] += 1

    # 4. copy files and write manifest
    rows = {"train": [], "test": []}
    for gi, g in enumerate(groups):
        split = "test" if gi in test_groups else "train"
        for i in g:
            it = items[i]
            name = f"{it['md5'][:8]}_{it['path'].name}"
            dest = args.out / split / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(it["path"], dest)
            rows[split].append({"path": name, "buildings": ";".join(sorted(it["labels"])),
                                "source": name, "augmented": 0})
    for split, r in rows.items():
        if not r:
            continue
        with open(args.out / split / "manifest.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["path", "buildings", "source", "augmented"])
            writer.writeheader()
            writer.writerows(r)

    per = {s: Counter(b for r in rows[s] for b in (r["buildings"].split(";") if r["buildings"] else [NONE]))
           for s in rows}
    for b in sorted(count):
        print(f"{b:30s} train={per['train'][b]:3d} test={per['test'][b]:3d}")
        if per["test"][b] == 0:
            print(f"  WARNING: no test image for {b} (too few distinct photos)")
        if per["train"][b] < 2:
            print(f"  NOTE: fewer than 2 training images for {b}")
    print(f"\nTotal: {len(rows['train'])} train, {len(rows['test'])} test -> {args.out}")

if __name__ == "__main__":
    main()

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import time
import urllib.request

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import numpy as np
import onnxruntime as ort
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT_DIR / "src"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

from face_labeler.extractors.factory import create_extractor
from face_labeler.recognition.matching import (
    cluster_embeddings,
    l2_normalize,
    merge_confident_clusters,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
LFW_URL = "https://ndownloader.figshare.com/files/5976018"
HF_DATASETS: dict[str, tuple[str, str]] = {
    "cplfw": ("marcelohaps/cplfw", "train/"),
    "calfw": ("marcelohaps/calfw", "raw/"),
}
DEGRADATION_PRESETS: dict[str, dict] = {
    "cplfw_48px": {"base": "cplfw", "scale": 0.60, "blur_sigma": 0.6, "jpeg_quality": 65, "label": "CPLFW (~48px)"},
    "cplfw_32px": {"base": "cplfw", "scale": 0.40, "blur_sigma": 0.8, "jpeg_quality": 55, "label": "CPLFW (~32px)"},
}
DISPLAY_LABELS: dict[str, str] = {
    "lfw": "LFW",
    "cplfw": "CPLFW (~80px)",
    "calfw": "CALFW (Cross-Age)",
    "cplfw_48px": "CPLFW (~48px)",
    "cplfw_32px": "CPLFW (~32px)",
}


def ensure_lfw(dataset_dir: Path) -> Path:
    if dataset_dir.is_dir() and any(dataset_dir.iterdir()):
        return dataset_dir
    dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    archive = dataset_dir.parent / "lfw.tgz"
    if not archive.is_file():
        print(f"Downloading LFW to {archive}...")
        urllib.request.urlretrieve(LFW_URL, archive)
    print(f"Extracting {archive} to {dataset_dir.parent}...")
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(dataset_dir.parent)
    return dataset_dir


def ensure_hf_dataset(
    dataset_name: str,
    dataset_dir: Path,
    max_images: int = 0,
    seed: int = 0,
) -> Path:
    """Download CPLFW or CALFW images from HuggingFace into person_name/*.jpg layout."""
    repo_id, prefix = HF_DATASETS[dataset_name]
    dataset_dir.mkdir(parents=True, exist_ok=True)
    index_cache = dataset_dir.parent / f"{dataset_name}_hf_index.json"
    if index_cache.is_file():
        rfilenames: list[str] = json.loads(index_cache.read_text(encoding="utf-8"))
    else:
        print(f"Fetching {repo_id} file index from HuggingFace...")
        api_url = f"https://huggingface.co/api/datasets/{repo_id}"
        meta = json.loads(urllib.request.urlopen(api_url, timeout=30).read())
        rfilenames = sorted(
            s["rfilename"]
            for s in meta.get("siblings", [])
            if s["rfilename"].startswith(prefix) and s["rfilename"].endswith(".jpg")
        )
        index_cache.write_text(json.dumps(rfilenames), encoding="utf-8")

    by_person: dict[str, list[str]] = defaultdict(list)
    for rf in rfilenames:
        stem = Path(rf).stem
        person = re.sub(r"_\d+$", "", stem)
        by_person[person].append(rf)

    selected_rfs: list[tuple[str, str]] = []
    if max_images > 0 and max_images < len(rfilenames):
        rng = np.random.default_rng(seed)
        people = sorted(by_person.keys())
        rng.shuffle(people)
        for person in people:
            if len(selected_rfs) >= max_images:
                break
            for rf in by_person[person]:
                selected_rfs.append((person, rf))
        selected_rfs = selected_rfs[:max_images]
    else:
        for person in sorted(by_person.keys()):
            for rf in by_person[person]:
                selected_rfs.append((person, rf))

    missing = [
        (person, rf, dataset_dir / person / Path(rf).name)
        for person, rf in selected_rfs
        if not (dataset_dir / person / Path(rf).name).is_file()
    ]
    if not missing:
        return dataset_dir

    def _download_one(task: tuple[str, str, Path]) -> None:
        _, rf, dst = task
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{rf}"
        for attempt in range(3):
            try:
                tmp = dst.with_suffix(".tmp")
                urllib.request.urlretrieve(url, tmp)
                tmp.replace(dst)
                return
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(0.5 * (attempt + 1))

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(
            tqdm(
                pool.map(_download_one, missing),
                total=len(missing),
                desc=f"Downloading {dataset_name.upper()}",
                unit="img",
            )
        )
    return dataset_dir


def collect_labeled_images(
    dataset_dir: Path,
    max_images: int = 0,
    seed: int = 0,
) -> list[tuple[str, Path]]:
    by_person: dict[str, list[Path]] = {}
    for folder in sorted(dataset_dir.iterdir()):
        if not folder.is_dir():
            continue
        imgs = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if imgs:
            by_person[folder.name] = imgs

    all_items = [(name, p) for name, paths in by_person.items() for p in paths]
    if max_images <= 0 or len(all_items) <= max_images:
        return all_items

    # Stratified sample by person: preserves multi-photo identities AND the singleton tail
    rng = np.random.default_rng(seed)
    multi = [name for name, paths in by_person.items() if len(paths) >= 2]
    singles = [name for name, paths in by_person.items() if len(paths) == 1]
    rng.shuffle(multi)
    rng.shuffle(singles)

    total_multi_faces = sum(len(by_person[n]) for n in multi)
    target_multi = int(round(max_images * (total_multi_faces / len(all_items))))

    selected: list[tuple[str, Path]] = []
    for name in multi:
        if len(selected) >= target_multi:
            break
        selected.extend((name, p) for p in by_person[name])
    remaining = max(0, max_images - len(selected))
    for name in singles[:remaining]:
        selected.append((name, by_person[name][0]))
    return selected


def pick_subject_face(faces: list[dict], width: int, height: int) -> dict | None:
    if not faces:
        return None
    if len(faces) == 1:
        return faces[0]
    cx_img, cy_img = width * 0.5, height * 0.5
    diag = float(np.hypot(width, height))

    def score(face: dict) -> float:
        x1, y1, x2, y2 = face["bbox"]
        fx, fy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        center_dist = float(np.hypot(fx - cx_img, fy - cy_img)) / max(diag, 1.0)
        area_frac = max(1.0, (x2 - x1) * (y2 - y1)) / max(width * height, 1.0)
        return center_dist - 0.5 * np.sqrt(area_frac)

    return min(faces, key=score)


_WORKER_EXTRACTOR = None
_WORKER_DEGRADATION: dict | None = None


def _apply_degradation(img: np.ndarray, cfg: dict | None) -> np.ndarray:
    if not cfg:
        return img
    if cfg.get("grayscale"):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    scale = float(cfg.get("scale", 1.0))
    if scale < 1.0:
        h, w = img.shape[:2]
        img = cv2.resize(
            img,
            (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    sigma = float(cfg.get("blur_sigma", 0.0))
    if sigma > 0.0:
        img = cv2.GaussianBlur(img, (3, 3), sigma)
    q = cfg.get("jpeg_quality")
    if q is not None:
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(q)])
        if ok:
            decoded = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if decoded is not None:
                img = decoded
    return img


def _init_worker(
    backend: str,
    model_name: str,
    det_thresh: float,
    det_size: tuple[int, int],
    ctx_id: int,
    cache_dir: str,
    ort_threads: int,
    degradation: dict | None = None,
) -> None:
    global _WORKER_EXTRACTOR, _WORKER_DEGRADATION
    _WORKER_DEGRADATION = degradation
    if ctx_id < 0 and ort_threads > 0:
        orig_init = ort.InferenceSession.__init__

        def patched_init(self, path_or_bytes, sess_options=None, providers=None, **kwargs):
            opts = sess_options or ort.SessionOptions()
            opts.intra_op_num_threads = ort_threads
            opts.inter_op_num_threads = 1
            return orig_init(self, path_or_bytes, sess_options=opts, providers=providers, **kwargs)

        ort.InferenceSession.__init__ = patched_init  # type: ignore[method-assign]

    if backend == "insightface":
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(name=model_name, allowed_modules=["detection", "recognition"])
        app.prepare(ctx_id=ctx_id, det_thresh=det_thresh, det_size=det_size)

        class _FastInsight:
            def get_all_embeddings(self, img_bgr: np.ndarray) -> list[dict]:
                return [
                    {
                        "bbox": [round(float(v), 1) for v in f.bbox],
                        "embedding": np.asarray(f.embedding, dtype=np.float32),
                    }
                    for f in app.get(img_bgr)
                ]

        _WORKER_EXTRACTOR = _FastInsight()
    else:
        _WORKER_EXTRACTOR = create_extractor(
            backend,
            model_name=model_name,
            cache_dir=Path(cache_dir),
            det_thresh=det_thresh,
            det_size=det_size,
            ctx_id=ctx_id,
        )


def _extract_one(item: tuple[int, str, str]) -> tuple[int, str, np.ndarray | None, float | None]:
    idx, person_name, img_path = item
    img = cv2.imread(img_path)
    if img is None:
        return idx, person_name, None, None
    img = _apply_degradation(img, _WORKER_DEGRADATION)
    h, w = img.shape[:2]
    face = pick_subject_face(_WORKER_EXTRACTOR.get_all_embeddings(img), w, h)  # type: ignore[union-attr]
    if face is None:
        return idx, person_name, None, None
    x1, y1, x2, y2 = face["bbox"]
    short_side = float(min(x2 - x1, y2 - y1))
    return idx, person_name, l2_normalize(face["embedding"]), short_side


def extract_or_load_embeddings(
    items: list[tuple[str, Path]],
    cache_path: Path,
    backend: str,
    model_name: str,
    det_thresh: float,
    det_size: tuple[int, int],
    ctx_id: int,
    cache_dir: Path,
    workers: int = 1,
    degradation: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    if cache_path.is_file():
        data = np.load(cache_path, allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        if meta.get("total_images") == len(items) and meta.get("backend") == backend:
            print(f"Loaded cached embeddings from {cache_path} ({len(data['embeddings'])} faces)")
            return (
                data["embeddings"].astype(np.float32),
                data["true_labels"].astype(np.int64),
                data["names"].tolist(),
                meta,
            )

    name_to_id: dict[str, int] = {}
    names: list[str] = []
    embeddings: list[np.ndarray] = []
    true_labels: list[int] = []
    item_indices: list[int] = []
    face_sizes: list[float] = []
    missed = 0

    str_items = [(i, name, str(p)) for i, (name, p) in enumerate(items)]
    ort_threads = max(1, (os.cpu_count() or 4) // max(workers, 1)) if ctx_id < 0 else 0
    ort_threads = min(ort_threads, 2) if workers > 1 else min(ort_threads, 4)

    t0 = time.perf_counter()
    if workers > 1 and ctx_id < 0:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(backend, model_name, det_thresh, det_size, ctx_id, str(cache_dir), ort_threads, degradation),
        ) as pool:
            results = pool.map(_extract_one, str_items, chunksize=8)
            for idx, person_name, emb, short_side in tqdm(
                results, total=len(str_items), desc=f"Extracting ({backend} x{workers})", unit="img"
            ):
                if emb is None:
                    missed += 1
                    continue
                if person_name not in name_to_id:
                    name_to_id[person_name] = len(names)
                    names.append(person_name)
                embeddings.append(emb)
                true_labels.append(name_to_id[person_name])
                item_indices.append(idx)
                if short_side is not None:
                    face_sizes.append(short_side)
    else:
        _init_worker(backend, model_name, det_thresh, det_size, ctx_id, str(cache_dir), ort_threads, degradation)
        for idx, person_name, emb, short_side in tqdm(
            map(_extract_one, str_items), total=len(str_items), desc=f"Extracting ({backend})", unit="img"
        ):
            if emb is None:
                missed += 1
                continue
            if person_name not in name_to_id:
                name_to_id[person_name] = len(names)
                names.append(person_name)
            embeddings.append(emb)
            true_labels.append(name_to_id[person_name])
            item_indices.append(idx)
            if short_side is not None:
                face_sizes.append(short_side)
    extract_seconds = time.perf_counter() - t0

    emb_mat = np.vstack(embeddings).astype(np.float32)
    lbl_arr = np.asarray(true_labels, dtype=np.int64)
    idx_arr = np.asarray(item_indices, dtype=np.int64)
    meta = {
        "backend": backend,
        "model_name": model_name if backend == "insightface" else "auraface",
        "det_size": list(det_size),
        "degradation": degradation,
        "median_face_px": round(float(np.median(face_sizes)), 1) if face_sizes else None,
        "total_images": len(items),
        "detected_faces": len(emb_mat),
        "detection_rate": round(len(emb_mat) / max(len(items), 1), 6),
        "missed_images": missed,
        "extract_seconds": round(extract_seconds, 2),
    }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        embeddings=emb_mat,
        true_labels=lbl_arr,
        item_indices=idx_arr,
        names=np.asarray(names),
        meta_json=np.asarray(json.dumps(meta)),
    )
    print(f"Cached {len(emb_mat)} embeddings to {cache_path} ({extract_seconds:.1f}s)")
    return emb_mat, lbl_arr, names, meta


def evaluate_clustering(
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    names: list[str],
) -> tuple[dict, list[dict]]:
    n = len(true_labels)
    by_cluster: dict[int, Counter[int]] = defaultdict(Counter)
    by_person: dict[int, Counter[int]] = defaultdict(Counter)
    for y, c in zip(true_labels.tolist(), pred_labels.tolist()):
        by_cluster[c][y] += 1
        by_person[y][c] += 1

    b3_prec_sum = 0.0
    b3_rec_sum = 0.0
    tp_pairs = 0
    pred_pairs = 0
    true_pairs = 0

    person_sizes = {y: sum(cnts.values()) for y, cnts in by_person.items()}
    for m_y in person_sizes.values():
        true_pairs += m_y * (m_y - 1) // 2

    multi_clusters = 0
    pure_multi_clusters = 0
    impure_clusters = 0
    faces_in_multi = 0
    false_assignments = 0
    singletons_absorbed = 0
    impure_details: list[dict] = []

    for cid, counts in by_cluster.items():
        n_c = sum(counts.values())
        pred_pairs += n_c * (n_c - 1) // 2
        for y, n_cy in counts.items():
            b3_prec_sum += (n_cy * n_cy) / n_c
            b3_rec_sum += (n_cy * n_cy) / person_sizes[y]
            tp_pairs += n_cy * (n_cy - 1) // 2
            if n_c >= 2 and person_sizes[y] == 1:
                singletons_absorbed += 1

        if n_c >= 2:
            multi_clusters += 1
            faces_in_multi += n_c
            if len(counts) == 1:
                pure_multi_clusters += 1
            else:
                impure_clusters += 1
                majority = max(counts.values())
                wrong = n_c - majority
                false_assignments += wrong
                top_mix = [{"name": names[y], "count": cnt} for y, cnt in counts.most_common(5)]
                impure_details.append(
                    {
                        "cluster_id": int(cid),
                        "size": int(n_c),
                        "false_assignments": int(wrong),
                        "num_people": int(len(counts)),
                        "mix": top_mix,
                    }
                )

    b3_prec = b3_prec_sum / n
    b3_rec = b3_rec_sum / n
    b3_f1 = 2 * b3_prec * b3_rec / (b3_prec + b3_rec) if (b3_prec + b3_rec) else 0.0
    b3_f05 = 1.25 * b3_prec * b3_rec / (0.25 * b3_prec + b3_rec) if (b3_prec + b3_rec) else 0.0

    pair_prec = tp_pairs / pred_pairs if pred_pairs else 1.0
    pair_rec = tp_pairs / true_pairs if true_pairs else 1.0
    pair_f1 = 2 * pair_prec * pair_rec / (pair_prec + pair_rec) if (pair_prec + pair_rec) else 0.0

    multi_people = [y for y, sz in person_sizes.items() if sz >= 2]
    frags = [len(by_person[y]) for y in multi_people]
    multi_faces_total = sum(person_sizes[y] for y in multi_people)
    multi_faces_in_multi_cls = sum(
        n_cy
        for cid, counts in by_cluster.items()
        if sum(counts.values()) >= 2
        for y, n_cy in counts.items()
        if person_sizes[y] >= 2
    )
    ge5_largest_recall = [
        max(by_person[y].values()) / person_sizes[y]
        for y, sz in person_sizes.items()
        if sz >= 5
    ]

    impure_details.sort(key=lambda d: (-d["false_assignments"], -d["size"]))
    metrics = {
        "n_faces": int(n),
        "n_people": int(len(by_person)),
        "n_singletons": int(sum(1 for sz in person_sizes.values() if sz == 1)),
        "n_clusters": int(len(by_cluster)),
        "multi_clusters": int(multi_clusters),
        "pure_multi_clusters": int(pure_multi_clusters),
        "pure_cluster_rate": round(pure_multi_clusters / multi_clusters if multi_clusters else 1.0, 6),
        "impure_clusters": int(impure_clusters),
        "faces_in_multi": int(faces_in_multi),
        "false_assignments": int(false_assignments),
        "false_assignment_rate": round(false_assignments / faces_in_multi if faces_in_multi else 0.0, 6),
        "singletons_absorbed": int(singletons_absorbed),
        "b3_prec": round(b3_prec, 6),
        "b3_rec": round(b3_rec, 6),
        "b3_f1": round(b3_f1, 6),
        "b3_f05": round(b3_f05, 6),
        "pair_prec": round(pair_prec, 6),
        "pair_rec": round(pair_rec, 6),
        "pair_f1": round(pair_f1, 6),
        "multi_coverage": round(multi_faces_in_multi_cls / multi_faces_total if multi_faces_total else 0.0, 6),
        "mean_clusters_per_multi_person": round(float(np.mean(frags)) if frags else 0.0, 4),
        "median_clusters_per_multi_person": round(float(np.median(frags)) if frags else 0.0, 4),
        "largest_cluster_recall_ge5": round(float(np.mean(ge5_largest_recall)), 6) if ge5_largest_recall else None,
        "faces_per_cluster_click": round(faces_in_multi / multi_clusters if multi_clusters else 0.0, 4),
    }
    return metrics, impure_details


def print_report(title: str, m: dict, impure: list[dict], runtime_s: float, top_impure: int = 5) -> None:
    print(f"\n=== {title} ({runtime_s:.2f}s) ===")
    print(
        f"  Purity (false assignments = bad):\n"
        f"    BCubed Precision     : {m['b3_prec']:.4f}\n"
        f"    Pairwise Precision   : {m['pair_prec']:.4f}\n"
        f"    Pure clusters (>=2)  : {m['pure_multi_clusters']}/{m['multi_clusters']} ({m['pure_cluster_rate']*100:.2f}%)\n"
        f"    Impure clusters (>=2): {m['impure_clusters']}\n"
        f"    False assignments    : {m['false_assignments']} / {m['faces_in_multi']} faces in >=2 clusters ({m['false_assignment_rate']*100:.3f}%)\n"
        f"    Singletons absorbed  : {m['singletons_absorbed']} / {m['n_singletons']} singletons"
    )
    ge5_str = (
        f"{m['largest_cluster_recall_ge5']*100:.1f}% (people with >=5 faces)"
        if m["largest_cluster_recall_ge5"] is not None
        else "n/a (no people with >=5 faces)"
    )
    print(
        f"  Grouping / Recall (some disjoint clusters OK):\n"
        f"    BCubed Recall / F1   : {m['b3_rec']:.4f} / {m['b3_f1']:.4f}  (F0.5: {m['b3_f05']:.4f})\n"
        f"    Pairwise Recall / F1 : {m['pair_rec']:.4f} / {m['pair_f1']:.4f}\n"
        f"    Multi-photo coverage : {m['multi_coverage']*100:.1f}% of multi-photo faces in >=2 clusters\n"
        f"    Clusters / person    : mean {m['mean_clusters_per_multi_person']:.2f}, median {m['median_clusters_per_multi_person']:.1f} (people with >=2 faces)\n"
        f"    Largest-cluster rec  : {ge5_str}\n"
        f"    Leverage             : {m['faces_per_cluster_click']:.2f} faces / cluster click"
    )
    if impure and top_impure > 0:
        print(f"  Worst impure clusters (top {min(top_impure, len(impure))}):")
        for item in impure[:top_impure]:
            mix_str = ", ".join(f"{e['name']}:{e['count']}" for e in item["mix"])
            extra = f" (+{item['num_people'] - len(item['mix'])} more)" if item["num_people"] > len(item["mix"]) else ""
            print(f"    size={item['size']:3d}, wrong={item['false_assignments']:2d} | {mix_str}{extra}")


STAGE1_SWEEP_DISTS = [0.30, 0.36, 0.42, 0.48, 0.54, 0.60, 0.66, 0.72, 0.78]
GRID_MIN_SIMS = [0.32, 0.36, 0.40, 0.44, 0.48, 0.52, 0.56]
GRID_RESOLUTIONS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]


def plot_gridsearch_heatmaps(
    report: dict,
    out_png: Path,
    default_min_sim: float = 0.44,
    default_res: float = 0.15,
    dataset_keys: list[str] | None = None,
    title_prefix: str = "Stage 2 Leiden CPM Grid Search",
) -> list[Path]:
    selected_keys = dataset_keys if dataset_keys is not None else list(report["datasets"].keys())
    datasets = [
        (name, report["datasets"][name])
        for name in selected_keys
        if name in report["datasets"]
        and any(row["min_sim"] is not None for row in report["datasets"][name].get("sweep", []))
    ]
    if not datasets:
        return []

    n_rows = len(datasets)
    fig, axes = plt.subplots(
        n_rows,
        3,
        figsize=(14.5, 4.3 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )

    panels = [
        ("b3_f05", r"BCubed $F_{0.5}$ (Precision-Weighted)", "viridis", "float3", False),
        ("b3_rec", "BCubed Recall", "YlGnBu", "float3", False),
        ("false_assignments", "False Assignments (Count)", "Reds", "int", True),
    ]

    for r_idx, (ds_name, ds_data) in enumerate(datasets):
        grid_rows = [row for row in ds_data["sweep"] if row["min_sim"] is not None]
        min_sims = sorted({float(row["min_sim"]) for row in grid_rows})
        resolutions = sorted({float(row["resolution"]) for row in grid_rows})
        lookup = {
            (float(row["min_sim"]), float(row["resolution"])): row["metrics"]
            for row in grid_rows
        }

        for c_idx, (metric_key, col_title, cmap_name, fmt, use_log) in enumerate(panels):
            ax = axes[r_idx, c_idx]
            mat = np.full((len(min_sims), len(resolutions)), np.nan, dtype=np.float64)
            for i, ms in enumerate(min_sims):
                for j, res in enumerate(resolutions):
                    if (ms, res) in lookup:
                        mat[i, j] = float(lookup[(ms, res)][metric_key])

            if use_log:
                plot_mat = np.maximum(mat, 0.5)
                vmax = max(float(np.nanmax(plot_mat)), 10.0)
                im = ax.imshow(plot_mat, cmap=cmap_name, aspect="auto", norm=LogNorm(vmin=1.0, vmax=vmax))
            else:
                vmin = float(np.nanmin(mat))
                vmax = float(np.nanmax(mat))
                if vmax - vmin < 1e-6:
                    vmin = max(0.0, vmax - 0.05)
                im = ax.imshow(mat, cmap=cmap_name, aspect="auto", vmin=vmin, vmax=vmax)

            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cbar.ax.tick_params(labelsize=8.5)

            for i in range(len(min_sims)):
                for j in range(len(resolutions)):
                    val = mat[i, j]
                    if np.isnan(val):
                        continue
                    rgba = im.to_rgba(max(val, 0.5) if use_log else val)
                    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                    txt_color = "white" if lum < 0.52 else "#111111"
                    label = f"{int(round(val))}" if fmt == "int" else f"{val:.3f}"
                    ax.text(
                        j,
                        i,
                        label,
                        ha="center",
                        va="center",
                        fontsize=7.8,
                        fontweight="bold" if (min_sims[i] == default_min_sim and resolutions[j] == default_res) else "normal",
                        color=txt_color,
                    )

            if default_min_sim in min_sims and default_res in resolutions:
                di = min_sims.index(default_min_sim)
                dj = resolutions.index(default_res)
                ax.add_patch(
                    Rectangle(
                        (dj - 0.48, di - 0.48),
                        0.96,
                        0.96,
                        fill=False,
                        edgecolor="#00e5ff" if not use_log else "#0055ff",
                        linewidth=2.3,
                        zorder=5,
                    )
                )

            ax.set_xticks(range(len(resolutions)))
            ax.set_xticklabels([f"{v:.2f}" for v in resolutions], fontsize=8.5)
            ax.set_yticks(range(len(min_sims)))
            ax.set_yticklabels([f"{v:.2f}" for v in min_sims], fontsize=8.5)
            if r_idx == 0:
                ax.set_title(col_title, fontsize=11, fontweight="bold", pad=8)
            if r_idx == n_rows - 1:
                ax.set_xlabel(r"CPM resolution $\gamma$", fontsize=9.5)
            if c_idx == 0:
                row_lbl = DISPLAY_LABELS.get(ds_name, ds_name.upper())
                ax.set_ylabel(f"{row_lbl}\n" + r"Edge floor $\tau_{\mathrm{sim}}$", fontsize=9.5, fontweight="bold")

    d_th = report["config"]["distance_threshold"]
    fig.suptitle(
        rf"{title_prefix} (Stage 1 UPGMA $\tau_{{\mathrm{{dist}}}} = {d_th:.2f}$; highlighted cell = default $\tau_{{\mathrm{{sim}}}}={default_min_sim:.2f},\ \gamma={default_res:.2f}$)",
        fontsize=11.5,
        fontweight="bold",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_pdf = out_png.with_suffix(".pdf")
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    return [out_png, out_pdf]


def plot_stage1_curves(
    report: dict,
    out_png: Path,
    default_dist: float = 0.42,
    dataset_keys: list[str] | None = None,
) -> list[Path]:
    selected_keys = dataset_keys if dataset_keys is not None else list(report["datasets"].keys())
    datasets = [
        (name, report["datasets"][name])
        for name in selected_keys
        if name in report["datasets"]
        and any(row["min_sim"] is None for row in report["datasets"][name].get("sweep", []))
    ]
    if not datasets:
        return []

    n_cols = len(datasets)
    fig, axes = plt.subplots(
        1,
        n_cols,
        figsize=(4.6 * n_cols, 3.8),
        squeeze=False,
        constrained_layout=True,
    )

    legend_handles = []
    legend_labels = []

    for idx, (ds_name, ds_data) in enumerate(datasets):
        ax = axes[0, idx]
        s1_rows = sorted(
            (r for r in ds_data["sweep"] if r["min_sim"] is None),
            key=lambda r: float(r["distance_threshold"]),
        )
        xs = [float(r["distance_threshold"]) for r in s1_rows]
        f05 = [float(r["metrics"]["b3_f05"]) for r in s1_rows]
        rec = [float(r["metrics"]["b3_rec"]) for r in s1_rows]
        false_cnt = [max(int(r["metrics"]["false_assignments"]), 1) for r in s1_rows]

        l1, = ax.plot(xs, f05, "-o", color="#1f77b4", linewidth=2.0, markersize=4.5, label=r"UPGMA BCubed $F_{0.5}$")
        l2, = ax.plot(xs, rec, "-s", color="#2a9d8f", linewidth=1.8, markersize=4.2, label="UPGMA BCubed Recall")

        full_m = ds_data.get("full_pipeline", {}).get("metrics")
        l_ref_f05 = None
        l_ref_rec = None
        if full_m:
            l_ref_f05 = ax.axhline(
                float(full_m["b3_f05"]),
                color="#1f77b4",
                linestyle="--",
                linewidth=1.3,
                alpha=0.75,
                label=r"Leiden default $F_{0.5}$",
            )
            l_ref_rec = ax.axhline(
                float(full_m["b3_rec"]),
                color="#2a9d8f",
                linestyle=":",
                linewidth=1.5,
                alpha=0.85,
                label="Leiden default Recall",
            )

        l_def = ax.axvline(
            default_dist,
            color="#555555",
            linestyle="-.",
            linewidth=1.2,
            alpha=0.85,
            label=rf"Default $\tau_{{\mathrm{{dist}}}}={default_dist:.2f}$",
        )

        ax2 = ax.twinx()
        l3, = ax2.plot(
            xs,
            false_cnt,
            "--^",
            color="#d62828",
            linewidth=1.8,
            markersize=4.5,
            label="False assignments (log)",
        )
        ax2.set_yscale("log")
        ax2.set_ylim(0.7, max(max(false_cnt) * 2.5, 40))
        ax2.tick_params(axis="y", colors="#b51717", labelsize=8)
        if idx == n_cols - 1:
            ax2.set_ylabel("False assignments (count, log)", color="#b51717", fontsize=9)

        ax2.annotate(
            f"{false_cnt[-1]}",
            xy=(xs[-1], false_cnt[-1]),
            xytext=(-7, -14),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
            color="#b51717",
            ha="right",
        )

        ax.set_title(DISPLAY_LABELS.get(ds_name, ds_name.upper()), fontsize=10.5, fontweight="bold")
        ax.set_xlabel(r"Stage 1 UPGMA threshold $\tau_{\mathrm{dist}}$", fontsize=9)
        if idx == 0:
            ax.set_ylabel("BCubed Score", fontsize=9)
        ax.set_ylim(0.25, 1.04)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{x:.2f}" for x in xs], fontsize=7.5, rotation=20)
        ax.tick_params(axis="y", labelsize=8.5)
        ax.grid(True, linestyle=":", alpha=0.45)

        if idx == 0:
            legend_handles = [l1, l2, l3, l_def]
            if l_ref_f05 is not None and l_ref_rec is not None:
                legend_handles.extend([l_ref_f05, l_ref_rec])
            legend_labels = [h.get_label() for h in legend_handles]

    fig.legend(
        legend_handles,
        legend_labels,
        loc="outside upper center",
        ncol=3,
        frameon=False,
        fontsize=8.3,
        columnspacing=1.4,
        handletextpad=0.5,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_pdf = out_png.with_suffix(".pdf")
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    return [out_png, out_pdf]


def plot_degradation_summary(
    report: dict,
    out_png: Path,
    default_min_sim: float = 0.44,
    default_res: float = 0.15,
) -> list[Path]:
    keys = [k for k in ["cplfw", "cplfw_48px", "cplfw_32px"] if k in report["datasets"]]
    if len(keys) < 2:
        return []

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), constrained_layout=True)
    styles = {
        "cplfw": ("#1f77b4", "-o"),
        "cplfw_48px": ("#e76f51", "-s"),
        "cplfw_32px": ("#9b2226", "--^"),
    }

    legend_handles = []
    legend_labels = []
    panels = [
        ("b3_f05", r"BCubed $F_{0.5}$ (Precision-Weighted)", False),
        ("b3_rec", "BCubed Recall", False),
        ("false_assignments", "False Assignments (Count, log)", True),
    ]

    for p_idx, (metric_key, title, use_log) in enumerate(panels):
        ax = axes[p_idx]
        for k in keys:
            ds_data = report["datasets"][k]
            rows = sorted(
                (
                    r for r in ds_data.get("sweep", [])
                    if r["min_sim"] is not None and abs(float(r["resolution"]) - default_res) < 1e-6
                ),
                key=lambda r: float(r["min_sim"]),
            )
            if not rows:
                continue
            xs = [float(r["min_sim"]) for r in rows]
            ys = [
                max(int(r["metrics"][metric_key]), 1) if use_log else float(r["metrics"][metric_key])
                for r in rows
            ]
            color, fmt = styles.get(k, ("#333333", "-o"))
            meta = ds_data["metadata"]
            det_pct = meta.get("detection_rate", meta["detected_faces"] / max(meta["total_images"], 1)) * 100.0
            lbl = f"{DISPLAY_LABELS.get(k, k)} (det {det_pct:.1f}%)"
            line, = ax.plot(xs, ys, fmt, color=color, linewidth=2.0, markersize=5, label=lbl)
            if p_idx == 0:
                legend_handles.append(line)
                legend_labels.append(lbl)

        l_def = ax.axvline(
            default_min_sim,
            color="#444444",
            linestyle="-.",
            linewidth=1.3,
            label=rf"Default $\tau_{{\mathrm{{sim}}}}={default_min_sim:.2f}$",
        )
        if p_idx == 0:
            legend_handles.append(l_def)
            legend_labels.append(l_def.get_label())

        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel(rf"Edge floor $\tau_{{\mathrm{{sim}}}}$ ($\gamma = {default_res:.2f}$)", fontsize=9)
        ax.set_xticks(GRID_MIN_SIMS)
        ax.set_xticklabels([f"{x:.2f}" for x in GRID_MIN_SIMS], fontsize=8)
        ax.tick_params(axis="y", labelsize=8.5)
        ax.grid(True, linestyle=":", alpha=0.45)
        if use_log:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0.25, 1.02)

    fig.legend(
        legend_handles,
        legend_labels,
        loc="outside upper center",
        ncol=len(legend_handles),
        frameon=False,
        fontsize=8.5,
        columnspacing=1.2,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_pdf = out_png.with_suffix(".pdf")
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    return [out_png, out_pdf]


def run_dataset_benchmark(
    dataset_name: str,
    dataset_dir: Path,
    args,
) -> dict:
    degradation = DEGRADATION_PRESETS.get(dataset_name)
    if dataset_name == "lfw":
        dataset_dir = ensure_lfw(dataset_dir)
    elif dataset_name in HF_DATASETS:
        dataset_dir = ensure_hf_dataset(dataset_name, dataset_dir, max_images=args.max_images)
    elif degradation is not None:
        base_name = degradation["base"]
        dataset_dir = ensure_hf_dataset(base_name, dataset_dir, max_images=args.max_images)

    items = collect_labeled_images(dataset_dir, max_images=args.max_images)
    suffix = f"_{args.max_images}" if args.max_images > 0 else "_full"
    cache_npz = args.cache_npz or (dataset_dir.parent / f"{dataset_name}_{args.backend}{suffix}.npz")

    embeddings, true_labels, names, meta = extract_or_load_embeddings(
        items,
        cache_path=cache_npz,
        backend=args.backend,
        model_name=args.model_name,
        det_thresh=args.det_thresh,
        det_size=tuple(args.det_size),
        ctx_id=args.ctx_id,
        cache_dir=args.cache_dir,
        workers=args.workers,
        degradation=degradation,
    )
    image_ids = np.arange(len(embeddings), dtype=np.int64)

    det_rate = meta["detected_faces"] / max(meta["total_images"], 1) * 100.0
    print(
        f"\n================ {dataset_name.upper()} ================\n"
        f"Dataset: {dataset_dir} | Backend: {meta['backend']} ({meta['model_name']}) | "
        f"Detection: {meta['detected_faces']}/{meta['total_images']} ({det_rate:.2f}%) | "
        f"Identities: {len(names)}"
    )

    t0 = time.perf_counter()
    c1 = cluster_embeddings(embeddings, image_ids, args.distance_threshold)
    t1 = time.perf_counter()
    m1, imp1 = evaluate_clustering(true_labels, c1, names)
    print_report(f"{dataset_name.upper()} — Stage 1 only (UPGMA dist<={args.distance_threshold})", m1, imp1, t1 - t0)

    t2 = time.perf_counter()
    c2 = merge_confident_clusters(embeddings, image_ids, c1, min_sim=args.min_sim, resolution=args.resolution)
    t3 = time.perf_counter()
    m2, imp2 = evaluate_clustering(true_labels, c2, names)
    print_report(
        f"{dataset_name.upper()} — Full Pipeline (UPGMA<={args.distance_threshold} + Leiden min_sim={args.min_sim}, res={args.resolution})",
        m2,
        imp2,
        (t1 - t0) + (t3 - t2),
    )

    sweep_results: list[dict] = []
    if args.sweep:
        print(f"\n=== {dataset_name.upper()} Parameter Sweep (Precision-First View) ===")
        header = (
            f"{'Config':34s} | {'B3-P':>6s} | {'B3-R':>6s} | {'F0.5':>6s} | "
            f"{'Pair-P':>6s} | {'Pure%':>6s} | {'Impure':>6s} | {'False':>5s} | {'Cls/P':>5s} | {'Time':>5s}"
        )
        print(header)
        print("-" * len(header))
        configs: list[tuple[str, float, float | None, float | None]] = [
            (f"UPGMA {d_th:.2f} (Stage 1)", d_th, None, None)
            for d_th in STAGE1_SWEEP_DISTS
        ]
        for m_sim in GRID_MIN_SIMS:
            for res in GRID_RESOLUTIONS:
                configs.append(
                    (
                        f"UPGMA {args.distance_threshold:.2f} + Leiden({m_sim:.2f}, {res:.2f})",
                        args.distance_threshold,
                        m_sim,
                        res,
                    )
                )

        s1_cache: dict[float, tuple[np.ndarray, float]] = {}
        for label, d_th, m_sim, res in configs:
            if d_th not in s1_cache:
                ts = time.perf_counter()
                s1_cache[d_th] = (cluster_embeddings(embeddings, image_ids, d_th), time.perf_counter() - ts)
            base_lbls, base_t = s1_cache[d_th]
            if m_sim is None:
                pred, dt = base_lbls, base_t
            else:
                ts = time.perf_counter()
                pred = merge_confident_clusters(embeddings, image_ids, base_lbls, min_sim=m_sim, resolution=res)
                dt = base_t + (time.perf_counter() - ts)
            ms, _ = evaluate_clustering(true_labels, pred, names)
            sweep_results.append(
                {
                    "name": label,
                    "distance_threshold": d_th,
                    "min_sim": m_sim,
                    "resolution": res,
                    "runtime_seconds": round(dt, 4),
                    "metrics": ms,
                }
            )
            print(
                f"{label:34s} | {ms['b3_prec']:6.4f} | {ms['b3_rec']:6.4f} | {ms['b3_f05']:6.4f} | "
                f"{ms['pair_prec']:6.4f} | {ms['pure_cluster_rate']*100:5.1f}% | {ms['impure_clusters']:6d} | "
                f"{ms['false_assignments']:5d} | {ms['mean_clusters_per_multi_person']:5.2f} | {dt:4.2f}s"
            )

    stage1_grid: list[dict] = []
    if args.sweep and args.stage1_interaction:
        # Stage 1 (UPGMA dist) x Stage 2 (None + Leiden min_sim at fixed resolution)
        for d_th in STAGE1_SWEEP_DISTS:
            if d_th not in s1_cache:
                ts = time.perf_counter()
                s1_cache[d_th] = (cluster_embeddings(embeddings, image_ids, d_th), time.perf_counter() - ts)
            base_lbls, base_t = s1_cache[d_th]
            ms_s1, _ = evaluate_clustering(true_labels, base_lbls, names)
            stage1_grid.append(
                {
                    "name": f"UPGMA {d_th:.2f} (Stage 1)",
                    "distance_threshold": d_th,
                    "min_sim": None,
                    "resolution": None,
                    "runtime_seconds": round(base_t, 4),
                    "metrics": ms_s1,
                }
            )
            for m_sim in GRID_MIN_SIMS:
                ts = time.perf_counter()
                pred = merge_confident_clusters(embeddings, image_ids, base_lbls, min_sim=m_sim, resolution=args.resolution)
                dt = base_t + (time.perf_counter() - ts)
                ms, _ = evaluate_clustering(true_labels, pred, names)
                stage1_grid.append(
                    {
                        "name": f"UPGMA {d_th:.2f} + Leiden({m_sim:.2f}, {args.resolution:.2f})",
                        "distance_threshold": d_th,
                        "min_sim": m_sim,
                        "resolution": args.resolution,
                        "runtime_seconds": round(dt, 4),
                        "metrics": ms,
                    }
                )

    return {
        "dataset_dir": str(dataset_dir),
        "cache_npz": str(cache_npz),
        "metadata": meta,
        "grid_axes": {
            "stage1_distance_thresholds": STAGE1_SWEEP_DISTS,
            "min_sim": GRID_MIN_SIMS,
            "resolution": GRID_RESOLUTIONS,
        },
        "stage1": {
            "distance_threshold": args.distance_threshold,
            "runtime_seconds": round(t1 - t0, 4),
            "metrics": m1,
            "worst_impure_clusters": imp1[:10],
        },
        "full_pipeline": {
            "distance_threshold": args.distance_threshold,
            "min_sim": args.min_sim,
            "resolution": args.resolution,
            "stage1_seconds": round(t1 - t0, 4),
            "stage2_seconds": round(t3 - t2, 4),
            "runtime_seconds": round((t1 - t0) + (t3 - t2), 4),
            "metrics": m2,
            "worst_impure_clusters": imp2[:10],
        },
        "sweep": sweep_results,
        "stage1_grid": stage1_grid,
    }


def run_bw_invariance_benchmark(dataset_name: str, dataset_dir: Path, args) -> dict:
    """Compare All-Color, All-B&W, and Mixed 50% Color / 50% B&W on the same images."""
    if dataset_name == "lfw":
        dataset_dir = ensure_lfw(dataset_dir)
    elif dataset_name in HF_DATASETS:
        dataset_dir = ensure_hf_dataset(dataset_name, dataset_dir, max_images=args.max_images)

    items = collect_labeled_images(dataset_dir, max_images=args.max_images)
    suffix = f"_{args.max_images}" if args.max_images > 0 else "_full"
    color_npz = dataset_dir.parent / f"{dataset_name}_{args.backend}{suffix}.npz"
    gray_npz = dataset_dir.parent / f"{dataset_name}_gray_{args.backend}{suffix}.npz"

    color_emb, color_y, color_names, color_meta = extract_or_load_embeddings(
        items,
        cache_path=color_npz,
        backend=args.backend,
        model_name=args.model_name,
        det_thresh=args.det_thresh,
        det_size=tuple(args.det_size),
        ctx_id=args.ctx_id,
        cache_dir=args.cache_dir,
        workers=args.workers,
        degradation=None,
    )
    gray_emb, gray_y, gray_names, gray_meta = extract_or_load_embeddings(
        items,
        cache_path=gray_npz,
        backend=args.backend,
        model_name=args.model_name,
        det_thresh=args.det_thresh,
        det_size=tuple(args.det_size),
        ctx_id=args.ctx_id,
        cache_dir=args.cache_dir,
        workers=args.workers,
        degradation={"grayscale": True},
    )

    color_raw = np.load(color_npz, allow_pickle=False)
    gray_raw = np.load(gray_npz, allow_pickle=False)
    color_idx = (
        color_raw["item_indices"].astype(np.int64)
        if "item_indices" in color_raw
        else np.arange(len(color_emb), dtype=np.int64)
    )
    gray_idx = (
        gray_raw["item_indices"].astype(np.int64)
        if "item_indices" in gray_raw
        else np.arange(len(gray_emb), dtype=np.int64)
    )

    # Align common detected faces by original image index for direct comparison + 50/50 mix
    gray_pos = {int(idx): pos for pos, idx in enumerate(gray_idx.tolist())}
    shared_c: list[int] = []
    shared_g: list[int] = []
    for c_pos, idx in enumerate(color_idx.tolist()):
        if idx in gray_pos:
            shared_c.append(c_pos)
            shared_g.append(gray_pos[idx])

    c_mat = color_emb[shared_c]
    g_mat = gray_emb[shared_g]
    y_shared = color_y[shared_c]
    self_sims = np.sum(c_mat * g_mat, axis=1)

    # Alternating 50% Color / 50% B&W within every person's photos
    is_gray = np.zeros(len(c_mat), dtype=bool)
    seen_per_person: Counter[int] = Counter()
    for pos, pid in enumerate(y_shared.tolist()):
        if seen_per_person[pid] % 2 == 1:
            is_gray[pos] = True
        seen_per_person[pid] += 1
    mixed_mat = np.where(is_gray[:, None], g_mat, c_mat).astype(np.float32)

    def _run_full(mat: np.ndarray, y_lbl: np.ndarray, nms: list[str]) -> tuple[np.ndarray, dict, float]:
        ids = np.arange(len(mat), dtype=np.int64)
        t0 = time.perf_counter()
        c1 = cluster_embeddings(mat, ids, args.distance_threshold)
        c2 = merge_confident_clusters(mat, ids, c1, min_sim=args.min_sim, resolution=args.resolution)
        dt = time.perf_counter() - t0
        metrics, _ = evaluate_clustering(y_lbl, c2, nms)
        return c2, metrics, dt

    _, m_color, t_color = _run_full(color_emb, color_y, color_names)
    _, m_gray, t_gray = _run_full(gray_emb, gray_y, gray_names)
    c_mixed, m_mixed, t_mixed = _run_full(mixed_mat, y_shared, color_names)

    # Same-modality vs Cross-modality (Color <-> B&W) same-person pair recall on Mixed 50/50
    by_person: dict[int, list[int]] = defaultdict(list)
    for pos, pid in enumerate(y_shared.tolist()):
        by_person[pid].append(pos)
    same_mod_tot = same_mod_hit = 0
    cross_mod_tot = cross_mod_hit = 0
    for positions in by_person.values():
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                pi, pj = positions[i], positions[j]
                hit = int(c_mixed[pi] == c_mixed[pj])
                if is_gray[pi] == is_gray[pj]:
                    same_mod_tot += 1
                    same_mod_hit += hit
                else:
                    cross_mod_tot += 1
                    cross_mod_hit += hit

    result = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "dataset": dataset_name,
        "config": {
            "backend": args.backend,
            "model_name": args.model_name if args.backend == "insightface" else "auraface",
            "max_images": args.max_images,
            "distance_threshold": args.distance_threshold,
            "min_sim": args.min_sim,
            "resolution": args.resolution,
        },
        "detection": {
            "color_detected": color_meta["detected_faces"],
            "color_total": color_meta["total_images"],
            "color_rate": round(color_meta["detected_faces"] / max(color_meta["total_images"], 1), 6),
            "gray_detected": gray_meta["detected_faces"],
            "gray_total": gray_meta["total_images"],
            "gray_rate": round(gray_meta["detected_faces"] / max(gray_meta["total_images"], 1), 6),
            "shared_faces": len(self_sims),
        },
        "embedding_self_similarity": {
            "mean": round(float(np.mean(self_sims)), 6),
            "std": round(float(np.std(self_sims)), 6),
            "median": round(float(np.median(self_sims)), 6),
            "p05": round(float(np.percentile(self_sims, 5)), 6),
            "p01": round(float(np.percentile(self_sims, 1)), 6),
            "min": round(float(np.min(self_sims)), 6),
            "frac_ge_0_90": round(float(np.mean(self_sims >= 0.90)), 6),
            "frac_ge_0_80": round(float(np.mean(self_sims >= 0.80)), 6),
        },
        "clustering": {
            "all_color": {"runtime_seconds": round(t_color, 4), "metrics": m_color},
            "all_bw": {"runtime_seconds": round(t_gray, 4), "metrics": m_gray},
            "mixed_50_50": {
                "runtime_seconds": round(t_mixed, 4),
                "gray_faces": int(is_gray.sum()),
                "color_faces": int((~is_gray).sum()),
                "same_modality_pair_recall": round(same_mod_hit / max(same_mod_tot, 1), 6),
                "cross_modality_pair_recall": round(cross_mod_hit / max(cross_mod_tot, 1), 6),
                "metrics": m_mixed,
            },
        },
    }

    s = result["embedding_self_similarity"]
    print(f"\n=== B&W Invariance Summary ({dataset_name.upper()}) ===")
    print(
        f"  Detection: Color {result['detection']['color_detected']}/{result['detection']['color_total']} "
        f"({result['detection']['color_rate']*100:.2f}%) vs B&W {result['detection']['gray_detected']}/{result['detection']['gray_total']} "
        f"({result['detection']['gray_rate']*100:.2f}%)"
    )
    print(
        f"  cos(e_color, e_gray): mean={s['mean']:.4f} +/- {s['std']:.4f}, median={s['median']:.4f}, "
        f"p05={s['p05']:.4f}, p01={s['p01']:.4f}, >=0.90: {s['frac_ge_0_90']*100:.1f}%"
    )
    for label, entry in [
        ("All-Color", result["clustering"]["all_color"]),
        ("All-B&W", result["clustering"]["all_bw"]),
        ("Mixed 50/50", result["clustering"]["mixed_50_50"]),
    ]:
        m = entry["metrics"]
        print(
            f"  {label:12s}: B3-P={m['b3_prec']:.4f} B3-R={m['b3_rec']:.4f} F0.5={m['b3_f05']:.4f} "
            f"Pair-R={m['pair_rec']:.4f} False={m['false_assignments']} Cls/P={m['mean_clusters_per_multi_person']:.2f}"
        )
    mx = result["clustering"]["mixed_50_50"]
    print(
        f"  Mixed 50/50 pair recall: same-modality={mx['same_modality_pair_recall']:.4f}, "
        f"cross-modality (Color<->B&W)={mx['cross_modality_pair_recall']:.4f}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark face_labeler clustering on LFW, CPLFW, CALFW, degraded CPLFW, or any person/*.jpg folder."
    )
    parser.add_argument(
        "--dataset",
        choices=["lfw", "cplfw", "calfw", "cplfw_48px", "cplfw_32px", "both", "standard", "all", "custom"],
        default="all",
    )
    parser.add_argument("--dataset_dir", type=Path, default=None, help="Directory for --dataset custom (or override)")
    parser.add_argument("--work_dir", type=Path, default=Path("work/benchmarks"))
    parser.add_argument("--cache_npz", type=Path, default=None)
    parser.add_argument("--output_json", type=Path, default=Path("benchmarks/clustering_sweep.json"))
    parser.add_argument("--output_heatmap", type=Path, default=Path("benchmarks/gridsearch_heatmap.png"))
    parser.add_argument("--output_stage1_plot", type=Path, default=Path("benchmarks/stage1_sweep.png"))
    parser.add_argument("--output_degradation_heatmap", type=Path, default=Path("benchmarks/degradation_heatmap.png"))
    parser.add_argument("--output_degradation_plot", type=Path, default=Path("benchmarks/degradation_summary.png"))
    parser.add_argument("--max_images", type=int, default=3000, help="Stratified subset size per dataset (0 = all)")
    parser.add_argument("--backend", choices=["insightface", "auraface"], default="insightface")
    parser.add_argument("--model_name", default="buffalo_l")
    parser.add_argument("--det_thresh", type=float, default=0.4)
    parser.add_argument("--det_size", type=int, nargs=2, default=(320, 320))
    parser.add_argument("--ctx_id", type=int, default=-1)
    parser.add_argument("--workers", type=int, default=8, help="Parallel CPU extraction workers")
    parser.add_argument("--cache_dir", type=Path, default=Path.home() / ".cache" / "face-embeddings")
    parser.add_argument("--distance_threshold", type=float, default=0.42)
    parser.add_argument("--min_sim", type=float, default=0.44)
    parser.add_argument("--resolution", type=float, default=0.15)
    parser.add_argument("--sweep", action="store_true", help="Run parameter sweeps and generate plots")
    parser.add_argument("--no_plots", action="store_true", help="Skip generating heatmap/curve plots")
    parser.add_argument("--stage1_interaction", action="store_true", help="Also log full Stage 1 x Stage 2 grid")
    parser.add_argument("--bw_invariance", action="store_true", help="Run Color vs B&W vs Mixed 50/50 invariance test")
    parser.add_argument("--output_bw_json", type=Path, default=Path("benchmarks/bw_invariance.json"))
    args = parser.parse_args()

    if args.bw_invariance:
        ds_name = args.dataset if args.dataset in {"lfw", "cplfw", "calfw"} else "calfw"
        ddir = args.dataset_dir or (args.work_dir / ds_name)
        bw_report = run_bw_invariance_benchmark(ds_name, ddir, args)
        if args.output_bw_json:
            args.output_bw_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_bw_json.write_text(json.dumps(bw_report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"\nSaved B&W invariance report to {args.output_bw_json}")
        return

    if args.dataset == "custom":
        if args.dataset_dir is None:
            parser.error("--dataset_dir is required when --dataset custom")
        targets = [(args.dataset_dir.name, args.dataset_dir)]
    elif args.dataset == "both":
        targets = [("lfw", args.work_dir / "lfw"), ("cplfw", args.work_dir / "cplfw")]
    elif args.dataset == "standard":
        targets = [
            ("lfw", args.work_dir / "lfw"),
            ("cplfw", args.work_dir / "cplfw"),
            ("calfw", args.work_dir / "calfw"),
        ]
    elif args.dataset == "all":
        targets = [
            ("lfw", args.work_dir / "lfw"),
            ("cplfw", args.work_dir / "cplfw"),
            ("calfw", args.work_dir / "calfw"),
            ("cplfw_48px", args.work_dir / "cplfw"),
            ("cplfw_32px", args.work_dir / "cplfw"),
        ]
    elif args.dataset in DEGRADATION_PRESETS:
        base_name = DEGRADATION_PRESETS[args.dataset]["base"]
        targets = [(args.dataset, args.dataset_dir or (args.work_dir / base_name))]
    else:
        targets = [(args.dataset, args.dataset_dir or (args.work_dir / args.dataset))]

    report = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "config": {
            "backend": args.backend,
            "model_name": args.model_name if args.backend == "insightface" else "auraface",
            "det_thresh": args.det_thresh,
            "det_size": list(args.det_size),
            "max_images": args.max_images,
            "distance_threshold": args.distance_threshold,
            "min_sim": args.min_sim,
            "resolution": args.resolution,
        },
        "datasets": {},
    }

    for name, ddir in targets:
        report["datasets"][name] = run_dataset_benchmark(name, ddir, args)

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved JSON benchmark report to {args.output_json}")

    if args.sweep and not args.no_plots:
        std_keys = [k for k in ["lfw", "cplfw", "calfw"] if k in report["datasets"]]
        deg_keys = [k for k in ["cplfw", "cplfw_48px", "cplfw_32px"] if k in report["datasets"]]

        if args.output_heatmap:
            saved = plot_gridsearch_heatmaps(
                report,
                args.output_heatmap,
                default_min_sim=args.min_sim,
                default_res=args.resolution,
                dataset_keys=std_keys or None,
                title_prefix="Stage 2 Leiden CPM Grid Search (Standard Benchmarks)",
            )
            if saved:
                print("Saved Stage 2 grid-search heatmaps to:", ", ".join(str(p) for p in saved))

        if args.output_stage1_plot:
            saved_s1 = plot_stage1_curves(
                report,
                args.output_stage1_plot,
                default_dist=args.distance_threshold,
                dataset_keys=std_keys or None,
            )
            if saved_s1:
                print("Saved Stage 1 sweep plots to:", ", ".join(str(p) for p in saved_s1))

        if len(deg_keys) >= 2 and args.output_degradation_heatmap:
            saved_dh = plot_gridsearch_heatmaps(
                report,
                args.output_degradation_heatmap,
                default_min_sim=args.min_sim,
                default_res=args.resolution,
                dataset_keys=deg_keys,
                title_prefix="Archival Resolution & Blur Degradation Grid Search (CPLFW)",
            )
            if saved_dh:
                print("Saved degradation heatmaps to:", ", ".join(str(p) for p in saved_dh))

        if len(deg_keys) >= 2 and args.output_degradation_plot:
            saved_dp = plot_degradation_summary(
                report,
                args.output_degradation_plot,
                default_min_sim=args.min_sim,
                default_res=args.resolution,
            )
            if saved_dp:
                print("Saved degradation summary plots to:", ", ".join(str(p) for p in saved_dp))


if __name__ == "__main__":
    main()

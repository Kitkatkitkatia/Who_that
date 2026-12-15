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
CPLFW_HF_REPO = "marcelohaps/cplfw"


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


def ensure_cplfw(dataset_dir: Path, max_images: int = 0, seed: int = 0) -> Path:
    """Download CPLFW (Cross-Pose LFW) images from HuggingFace into person_name/*.jpg layout."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    index_cache = dataset_dir.parent / "cplfw_hf_index.json"
    if index_cache.is_file():
        rfilenames: list[str] = json.loads(index_cache.read_text(encoding="utf-8"))
    else:
        print(f"Fetching {CPLFW_HF_REPO} file index from HuggingFace...")
        api_url = f"https://huggingface.co/api/datasets/{CPLFW_HF_REPO}"
        meta = json.loads(urllib.request.urlopen(api_url, timeout=30).read())
        rfilenames = sorted(
            s["rfilename"] for s in meta.get("siblings", []) if s["rfilename"].endswith(".jpg")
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
        url = f"https://huggingface.co/datasets/{CPLFW_HF_REPO}/resolve/main/{rf}"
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
                desc="Downloading CPLFW",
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


def _init_worker(
    backend: str,
    model_name: str,
    det_thresh: float,
    det_size: tuple[int, int],
    ctx_id: int,
    cache_dir: str,
    ort_threads: int,
) -> None:
    global _WORKER_EXTRACTOR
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


def _extract_one(item: tuple[str, str]) -> tuple[str, np.ndarray | None]:
    person_name, img_path = item
    img = cv2.imread(img_path)
    if img is None:
        return person_name, None
    h, w = img.shape[:2]
    face = pick_subject_face(_WORKER_EXTRACTOR.get_all_embeddings(img), w, h)  # type: ignore[union-attr]
    if face is None:
        return person_name, None
    return person_name, l2_normalize(face["embedding"])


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
    missed = 0

    str_items = [(name, str(p)) for name, p in items]
    ort_threads = max(1, (os.cpu_count() or 4) // max(workers, 1)) if ctx_id < 0 else 0
    ort_threads = min(ort_threads, 2) if workers > 1 else min(ort_threads, 4)

    t0 = time.perf_counter()
    if workers > 1 and ctx_id < 0:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(backend, model_name, det_thresh, det_size, ctx_id, str(cache_dir), ort_threads),
        ) as pool:
            results = pool.map(_extract_one, str_items, chunksize=8)
            for person_name, emb in tqdm(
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
    else:
        _init_worker(backend, model_name, det_thresh, det_size, ctx_id, str(cache_dir), ort_threads)
        for person_name, emb in tqdm(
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
    extract_seconds = time.perf_counter() - t0

    emb_mat = np.vstack(embeddings).astype(np.float32)
    lbl_arr = np.asarray(true_labels, dtype=np.int64)
    meta = {
        "backend": backend,
        "model_name": model_name,
        "det_size": list(det_size),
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


def run_dataset_benchmark(
    dataset_name: str,
    dataset_dir: Path,
    args,
) -> dict:
    if dataset_name == "lfw":
        dataset_dir = ensure_lfw(dataset_dir)
    elif dataset_name == "cplfw":
        dataset_dir = ensure_cplfw(dataset_dir, max_images=args.max_images)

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
        configs = [
            ("UPGMA 0.38 (Stage 1)", 0.38, None, None),
            ("UPGMA 0.42 (Stage 1)", 0.42, None, None),
            ("UPGMA 0.48 (Stage 1)", 0.48, None, None),
            ("UPGMA 0.42 + Leiden(0.55, 0.25)", 0.42, 0.55, 0.25),
            ("UPGMA 0.42 + Leiden(0.52, 0.20)", 0.42, 0.52, 0.20),
            ("UPGMA 0.42 + Leiden(0.48, 0.20)", 0.42, 0.48, 0.20),
            ("UPGMA 0.42 + Leiden(0.44, 0.25)", 0.42, 0.44, 0.25),
            ("UPGMA 0.42 + Leiden(0.44, 0.15)", 0.42, 0.44, 0.15),
            ("UPGMA 0.42 + Leiden(0.40, 0.15)", 0.42, 0.40, 0.15),
        ]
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

    return {
        "dataset_dir": str(dataset_dir),
        "cache_npz": str(cache_npz),
        "metadata": meta,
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark face_labeler clustering on LFW, CPLFW (Cross-Pose LFW), or any person/*.jpg folder."
    )
    parser.add_argument("--dataset", choices=["lfw", "cplfw", "both", "custom"], default="both")
    parser.add_argument("--dataset_dir", type=Path, default=None, help="Directory for --dataset custom (or override)")
    parser.add_argument("--work_dir", type=Path, default=Path("work/benchmarks"))
    parser.add_argument("--cache_npz", type=Path, default=None)
    parser.add_argument("--output_json", type=Path, default=Path("benchmarks/clustering_sweep.json"))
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
    parser.add_argument("--sweep", action="store_true", help="Run a parameter sweep highlighting precision vs recall")
    args = parser.parse_args()

    if args.dataset == "custom":
        if args.dataset_dir is None:
            parser.error("--dataset_dir is required when --dataset custom")
        targets = [(args.dataset_dir.name, args.dataset_dir)]
    elif args.dataset == "both":
        targets = [("lfw", args.work_dir / "lfw"), ("cplfw", args.work_dir / "cplfw")]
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


if __name__ == "__main__":
    main()

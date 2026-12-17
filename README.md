# ML-Assisted Metadata Labeling for EPFL Archival Images (`Who_that`)

**EPFL CS-433 Machine Learning, ML4Science Project**  
*Authors: Maguette Diouf, Katia Häfliger, Robin Herberich*

An end-to-end, human-in-the-loop machine learning pipeline for generating structured per-image metadata (face counts, recognized personalities, and EPFL campus buildings) from the Alain Herzog archival photograph collection.

* **Face Labeling (`src/face_labeler/`):** Detects faces, extracts L2-normalized 512-D embeddings (`InsightFace` or `AuraFace`), clusters recurring individuals via **Constrained UPGMA + Signed Leiden CPM** (enforcing same-photo cannot-link), provides a local **FastAPI** cluster-first labeling UI, propagates verified labels via per-image Hungarian matching, and exports `.json`/`.csv` metadata plus `.npz` exemplars.
* **Building Classification (`src/scripts/*buildings*.py`, `fuzzy_kmeans.py`):** Extracts **DINOv3** visual features and performs multi-label campus building recognition using grouped data augmentation, Fuzzy k-Means, and supervised multi-label classification.

---

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| `src/face_labeler/cli.py` | CLI entry point (`face-labeler`: `extract`, `cluster`, `serve`, `propagate`, `export`, `reset`) |
| `src/face_labeler/extractors/` | Face detection and 512-D embedding backends (`insightface` and `auraface`) |
| `src/face_labeler/recognition/matching.py` | Constrained UPGMA, Signed Leiden CPM, top-k scoring, and Hungarian propagation |
| `src/face_labeler/workflows/` | Pipeline orchestration for extraction, clustering, propagation, and export |
| `src/face_labeler/storage/sqlite.py` | SQLite workspace store (`labels.db`), undo history, and cannot-link checks |
| `src/face_labeler/web/` | Local FastAPI web UI for cluster review, triage, bulk stragglers, and gallery audit |
| `src/scripts/benchmark_clustering.py` | Automated LFW, CPLFW, CALFW, degradation, B&W invariance, and backend benchmarks |
| `src/scripts/*buildings*.py`, `fuzzy_kmeans.py` | Building classification pipeline (split, augmentation, DINOv3 embeddings, Fuzzy k-Means, evaluation) |
| `src/notebooks/` | Exploratory analysis and visualization notebooks |
| `demo_photos/` | 22 Public Domain press photos (crowds, group meetings, portraits) for quick reviewer testing |
| `benchmarks/` | Logged JSON benchmark sweeps and generated report figures (`.png` / `.pdf`) |

---

## Setup & Installation

Tested on **Linux (Python 3.12)**; requires **Python ≥ 3.10**.

```bash
python3 -m venv .venv
source .venv/bin/activate

# Install face labeling, web UI, and benchmarking dependencies
pip install -e ".[web,insightface,auraface,benchmark]"

# (Optional) Building classification dependencies (PyTorch + Transformers)
pip install -e ".[buildings]"
```

Alternatively, install the pinned face-labeling environment from `requirements.txt`:

```bash
pip install -r requirements.txt
pip install --no-deps -e .
```

**Pretrained model weights:**
* **InsightFace (`buffalo_l`):** Downloaded automatically on first run to `~/.insightface/models/buffalo_l` (non-commercial research license).
* **AuraFace (`YuNet` + `AuraFace-v1`):** Downloaded automatically on first run to `~/.cache/face-embeddings/` (Apache-2.0/MIT license).
* **DINOv3 (buildings):** Gated weights on Hugging Face; accept the model license and run `hf auth login` before running `generate_building_embeddings.py`.

---

## Data Preparation & Availability

Due to archival privacy and copyright constraints, raw image datasets are excluded from this repository:

1. **EPFL Archival Photographs (Alain Herzog collection):** Provided offline by the EPFL archive team. Point `--input_folder` to any local photo directory to run `face-labeler`.
2. **Included Demo Set (`demo_photos/`):** 22 varied high-resolution (`~2048 px`) Public Domain press photographs (`7.7 MB`, featuring crowds, cabinet/Oval Office group meetings, candid scenes, and portraits; attributions in [`demo_photos/SOURCES.md`](demo_photos/SOURCES.md)) so reviewers can test the full extraction, clustering, propagation, and web UI pipeline immediately.
3. **Public Face Benchmarks (Automatic Download):** `src/scripts/benchmark_clustering.py` automatically downloads and caches all evaluation datasets into `work/benchmarks/`:
   * **LFW** (`13,233` images, `5,749` identities) — scikit-learn Figshare mirror.
   * **CPLFW** (`11,648` cross-pose images) — Hugging Face (`marcelohaps/cplfw`).
   * **CALFW** (`12,174` raw cross-age images) — Hugging Face (`marcelohaps/calfw`).
   * **Degraded CPLFW (`~48 px`, `~32 px`)** and **Grayscale / Mixed 50-50 CALFW** — generated deterministically (`seed=0`) from the downloaded splits.

---

## Usage: Face Labeling Pipeline

All default hyperparameters match the report (`det_thresh=0.4`, `min_store_size=24`, `min_face_size=48`, `distance_threshold=0.42`, `min_sim=0.44`, `resolution=0.15`, `low_thresh=0.32`, `high_thresh=0.50`, `top_k=3`). Run `face-labeler <cmd> --help` to inspect or override any flag.

```bash
# 1. Detect faces, save 160x160 preview crops, and store embeddings in SQLite
#    (uses the included 22-photo demo_photos/ set; replace with your own photo folder)
face-labeler extract --input_folder ./demo_photos --workspace ./work/demo --backend insightface

# 2. Run two-stage constrained clustering (UPGMA + Signed Leiden CPM)
face-labeler cluster --workspace ./work/demo

# 3. Launch the local labeling UI at http://127.0.0.1:8000
face-labeler serve --input_folder ./demo_photos --workspace ./work/demo

# 4. Auto-assign high-confidence matches from verified exemplars
face-labeler propagate --workspace ./work/demo

# 5. Export verified exemplars (.npz) and per-image metadata (.json or .csv)
face-labeler export --workspace ./work/demo --output_npz ./output/refs.npz --output_labels ./output/labels.json
```

* Use `--backend auraface` with a separate `--workspace` for the open-source fallback (workspaces enforce model consistency).
* Re-run `cluster` → `serve` → `propagate` iteratively as needed (`verified` labels stay locked), or clear labels while preserving embeddings with `face-labeler reset --workspace ./work --yes`.

**Labeling UI modes:**
* **Clusters:** Largest-first bulk verification showing medoid + outlier crops, with *Ignore* (false detections) and *Hide stranger* (absorb recurring bystanders without exporting).
* **Triage:** Keyboard-driven review of borderline faces in `[low_thresh, high_thresh)` (`1`–`5`, `Enter`, `N`, `S`, `X`, `Z`).
* **Bulk Stragglers:** Per-person ranked retrieval with range selection (`Shift`-click) for hard poses.
* **Images:** Per-person photo gallery with bounding-box overlays (`Space` previews full-photo context anywhere).

---

## Reproducing the Face-Labeling Benchmarks & Figures

All benchmark results and report figures are tracked in [`benchmarks/`](benchmarks/):

| Benchmark (`3,000` images, `InsightFace`) | Det. Rate | BCubed Prec. | BCubed Recall | BCubed F0.5 | False Assign. | Artifact |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| LFW (standard) | 100.0% | 0.999 | 0.994 | 0.998 | 3 | [clustering_sweep.json](benchmarks/clustering_sweep.json) |
| CALFW (cross-age) | 100.0% | 0.997 | 0.918 | 0.980 | 6 | [gridsearch_heatmap.png](benchmarks/gridsearch_heatmap.png) |
| CPLFW (`~80 px`, cross-pose) | 99.6% | 0.998 | 0.797 | 0.950 | 5 | [stage1_sweep.png](benchmarks/stage1_sweep.png) |
| CPLFW (`~48 px`, at cutoff) | 99.7% | 0.998 | 0.658 | 0.905 | 4 | [degradation_summary.png](benchmarks/degradation_summary.png) |
| CPLFW (`~32 px`, below cutoff) | 99.3% | 0.998 | 0.479 | 0.820 | 5 | [degradation_heatmap.png](benchmarks/degradation_heatmap.png) |
| CALFW B&W / Mixed 50-50 | 100.0% | 0.997 | 0.908 / 0.911 | 0.978 / 0.979 | 6 / 6 | [bw_invariance.json](benchmarks/bw_invariance.json) |

To reproduce all logs and figures from scratch:

```bash
# 1. Full 5-dataset sweep (InsightFace) + all 4 report figures
python src/scripts/benchmark_clustering.py \
    --dataset all --backend insightface --max_images 3000 --workers 8 --sweep \
    --output_json benchmarks/clustering_sweep.json

# 2. Black-and-white invariance test on CALFW (All-Color vs. All-B&W vs. Mixed 50/50)
python src/scripts/benchmark_clustering.py \
    --dataset calfw --backend insightface --max_images 3000 --workers 8 --bw_invariance \
    --output_bw_json benchmarks/bw_invariance.json

# 3. Backend comparison: AuraFace on LFW, CPLFW, and CALFW
python src/scripts/benchmark_clustering.py \
    --dataset standard --backend auraface --max_images 3000 --workers 8 --sweep --no_plots \
    --output_json benchmarks/clustering_sweep_auraface.json
```

*Note:* Initial CPU extraction takes ~5–8 min per 3,000-image split (`--workers 8`) and caches embeddings in `work/benchmarks/*.npz`; subsequent sweep and plot re-runs take `< 30 s`. Pass `--ctx_id 0 --workers 1` to use a CUDA GPU.

---

## Usage: Building Classification Pipeline

```bash
# 1. Stratified train/test split (with perceptual duplicate checking)
python src/scripts/split_buildings.py --data ./building_dataset --out ./data_split

# 2. Augment training split only (preserves source-original grouping to avoid leakage)
python src/scripts/augment_buildings.py --train ./data_split/train --out ./data_split/train_aug

# 3. Extract DINOv3 embeddings
python src/scripts/generate_building_embeddings.py --images ./data_split/train_aug --out ./emb_train.npz
python src/scripts/generate_building_embeddings.py --images ./data_split/test      --out ./emb_test.npz

# 4. Fit Fuzzy k-means with grouped cross-validation and evaluate
python src/scripts/fuzzy_kmeans.py --embeddings ./emb_train.npz --out ./fkm_model.npz
python src/scripts/evaluate_building.py --model ./fkm_model.npz --embeddings ./emb_test.npz
```

---

## External Models, Libraries & Datasets

* **Face detection & recognition:** [InsightFace](https://github.com/deepinsight/insightface) (`buffalo_l`: SCRFD + ArcFace ResNet-50), [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), [AuraFace-v1](https://huggingface.co/fal/AuraFace-v1) (Apache-2.0/MIT), [ONNX Runtime](https://onnxruntime.ai/).
* **Clustering, matching & UI:** [SciPy](https://scipy.org/), [python-igraph](https://python.igraph.org/), [leidenalg](https://github.com/vtraag/leidenalg), [FastAPI](https://fastapi.tiangolo.com/).
* **Benchmark datasets:** [LFW (scikit-learn mirror)](https://scikit-learn.org/stable/datasets/real_world.html#the-labeled-faces-in-the-wild-face-recognition-dataset), [CALFW](https://huggingface.co/datasets/marcelohaps/calfw), [CPLFW](https://huggingface.co/datasets/marcelohaps/cplfw).
* **Building features:** [DINOv3 (`facebook/dinov3-vith16plus-pretrain-lvd1689m`)](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m).

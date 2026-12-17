# ML-Assisted Metadata Labeling for EPFL Archival Images (`Who_that`)

**EPFL CS-433 Machine Learning, ML4Science Project**  
*Authors: Maguette Diouf, Katia Häfliger, Robin Herberich*

An end-to-end, human-in-the-loop machine learning pipeline for generating structured per-image metadata (face counts, recognized personalities, and EPFL campus buildings) from the Alain Herzog archival photograph collection.

* **Face Labeling (`src/face_labeler/`):** Detects faces, extracts L2-normalized 512-D embeddings (`InsightFace` or `AuraFace`), clusters recurring individuals via **Constrained UPGMA + Signed Leiden CPM** (enforcing same-photo cannot-link), provides a local **FastAPI** cluster-first labeling UI, propagates verified labels via per-image Hungarian matching, and exports `.json`/`.csv` metadata plus `.npz` exemplars.
* **Building Classification (`src/scripts/*buildings*.py`, `train_*.py`):** Extracts **DINOv3** visual features and performs multi-label campus building recognition using grouped data augmentation, Fuzzy k-Means, and a supervised multi-label head.

---

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| `src/face_labeler/cli.py` | CLI entry point (`face-labeler`: `extract`, `cluster`, `serve`, `propagate`, `export`, `reset`) |
| `src/face_labeler/extractors/` | Face detection and 512-D embedding backends (`insightface` and `auraface`) |
| `src/face_labeler/recognition/matching.py` | Constrained UPGMA, Signed Leiden CPM, top-k scoring, and Hungarian propagation |
| `src/face_labeler/workflows/` | Pipeline orchestration for extraction, clustering, propagation, and export |
| `src/face_labeler/storage/sqlite.py` | SQLite workspace store (`labels.db`), undo history, and cannot-link checks |
| `src/face_labeler/web/` | Local FastAPI web UI for cluster review, triage, bulk stragglers, gallery audit, and built-in user manual |
| `src/scripts/benchmark_clustering.py` | Automated LFW, CPLFW, CALFW, degradation, B&W invariance, and backend benchmarks |
| `src/scripts/*buildings*.py`, `train_*.py` | Building classification pipeline (split, augmentation, DINOv3 embeddings, Fuzzy k-Means, multi-label head, evaluation) |
| `src/notebooks/` | Interactive inference (`predict_buildings.ipynb`) and exploratory notebooks |
| `demo_photos/` | 22 Public Domain press photos (crowds, group meetings, portraits, plus a `nested_folder/` subfolder) for quick face-labeling tests |
| `demo_buildings/` | 8 openly licensed Wikimedia Commons EPFL building photos (`manifest.csv` + `SOURCES.md`) for testing building inference |
| `out/` | Trained multi-label building checkpoints (`building_head.pt`) and logged evaluation CSVs |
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
* **DINOv3 (buildings):** Gated weights on Hugging Face; accept the model license and run `hf auth login` before running `src/scripts/generate_building_embeddings.py` or `src/notebooks/predict_buildings.ipynb`.

---

## Data Preparation & Availability

Due to archival privacy and copyright constraints, raw image datasets are excluded from this repository:

1. **EPFL Archival Photographs (Alain Herzog collection):** Provided offline by the EPFL archive team. Point `--input_folder` to any local photo directory to run `face-labeler`.
2. **Included Demo Sets (`demo_photos/`, `demo_buildings/`):**
   * `demo_photos/`: 22 varied high-resolution (`~2048 px`) Public Domain press photographs (`7.7 MB`, featuring crowds, cabinet/Oval Office group meetings, candid scenes, portraits, and a `nested_folder/` subdirectory demonstrating recursive indexing; attributions in [`demo_photos/SOURCES.md`](demo_photos/SOURCES.md)) for testing the full `face-labeler` pipeline immediately.
   * `demo_buildings/`: 8 openly licensed Wikimedia Commons photographs of EPFL campus buildings (`2.3 MB`, with `manifest.csv` and attributions in [`demo_buildings/SOURCES.md`](demo_buildings/SOURCES.md)) for testing the trained building classifier (`out/multi_model/building_head.pt`) without requiring the private campus dataset.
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

* Exported `.json` and `.csv` metadata include both portable relative paths (`image`) and resolved `full_path` values (recorded automatically during `extract`, or overridable via `export --input_folder`).
* Use `--backend auraface` with a separate `--workspace` for the open-source fallback (workspaces enforce model consistency).
* Re-run `cluster` → `serve` → `propagate` iteratively as needed (`verified` labels stay locked), or clear labels while preserving embeddings with `face-labeler reset --workspace ./work --yes`.

**Labeling UI modes** (supports automatic light/dark mode toggle and global `Undo (Z)`):
* **Clusters:** Largest-first bulk verification showing medoid + outlier crops, with *Ignore* (false detections) and *Hide stranger* (absorb recurring bystanders without exporting).
* **Triage:** Keyboard-driven review of borderline faces in `[low_thresh, high_thresh)` (`1`–`5`, `Enter`, `N`, `S`, `X`, `Z`).
* **Bulk Stragglers:** Per-person ranked retrieval with range selection (`Shift`-click) for hard poses.
* **Images:** Per-person photo gallery with bounding-box overlays, per-photo *Unlabel* (reversible with `Z`), and *Include auto* toggle (`Space` previews full-photo context anywhere).
* **Help:** Built-in user manual explaining the workflow, actions, and keyboard shortcuts.

![Clusters tab](docs/ui_clusters.png)

![Images tab](docs/ui_images.png)

**Exported output format (`face-labeler export`):**
* **JSON (`--output_labels labels.json`):** Self-describing per-image metadata with model provenance, pixel dimensions, total detected face count (including unlabeled/ignored faces), and verified (plus `auto` with `--include_auto`) bounding boxes in `[x1, y1, x2, y2]` pixel coordinates (`hidden` strangers are excluded):
  ```json
  {
    "schema_version": 1,
    "model": { "backend": "insightface", "model_id": "buffalo_l" },
    "export": {
      "include_auto": false,
      "coord_space": "oriented_pixels_xyxy",
      "input_folder": "/path/to/demo_photos"
    },
    "images": [
      {
        "image": "nested_folder/demo_05.jpg",
        "full_path": "/path/to/demo_photos/nested_folder/demo_05.jpg",
        "width": 2048,
        "height": 1365,
        "faces_detected": 18,
        "faces": [
          { "person_id": 1, "name": "Barack Obama", "status": "verified", "bbox": [1619.0, 613.5, 1712.0, 735.6] }
        ]
      }
    ]
  }
  ```
* **CSV (`--output_labels labels.csv`):** Flat table with columns `image,full_path,faces_detected,people` (semicolon-separated names).
* **Exemplar embeddings (`--output_npz refs.npz`):** NumPy archive mapping each non-hidden person name to an `(N, 512)` `float32` array of L2-normalized verified embeddings.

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

**Quick reviewer test (no private dataset required):**
Using the included trained checkpoint (`out/multi_model/building_head.pt`) and the 8 openly licensed EPFL photos in `demo_buildings/` (requires `hf auth login` for DINOv3):
* Open and run [`src/notebooks/predict_buildings.ipynb`](src/notebooks/predict_buildings.ipynb) (configured by default to `demo_buildings/`) to inspect predicted probabilities and patch-level heatmaps, **or**
* Run CLI embedding extraction and evaluation on the demo set:
  ```bash
  python src/scripts/generate_building_embeddings.py --images ./demo_buildings --out ./work/demo_buildings.npz
  python src/scripts/evaluate_building.py --model ./out/multi_model/building_head.pt --embeddings ./work/demo_buildings.npz
  ```

**Full training & evaluation pipeline (on a local `<data>/<building>/*.jpg` dataset):**

```bash
# 1. Stratified train/test split (with perceptual duplicate checking)
python src/scripts/split_buildings.py --data ./building_dataset --out ./data_split

# 2. Augment training split only (preserves source-original grouping to avoid leakage)
python src/scripts/augment_buildings.py --train ./data_split/train --out ./data_split/train_aug

# 3. Extract DINOv3 CLS + patch embeddings
python src/scripts/generate_building_embeddings.py --images ./data_split/train_aug --out ./emb_train.npz
python src/scripts/generate_building_embeddings.py --images ./data_split/test      --out ./emb_test.npz

# 4a. Train & evaluate Fuzzy k-Means (grouped CV)
python src/scripts/train_fuzzy_k_means.py --embeddings ./emb_train.npz --out ./fkm_model.npz
python src/scripts/evaluate_building.py   --model ./fkm_model.npz --embeddings ./emb_test.npz

# 4b. Train & evaluate supervised multi-label head (CLS + top-k patch pooling)
python src/scripts/train_multilabel_head.py --embeddings ./emb_train.npz --out ./building_head.pt
python src/scripts/evaluate_building.py     --model ./building_head.pt --embeddings ./emb_test.npz
```

---

## Building Classification Results

| Method | Exact-match | Nb misses | Nb extra | Images with a miss | Images with an extra | Precision | Recall | F1 | Top-1 hit | mAP (scores) |
|---|---|---|---|---|---|---|---|---|---|---|
| Supervised | 20/45 | 4 | 36 | 3 | 24 | 0.586 | 0.927 | 0.718 [0.66-0.79] | 0.978 | 0.966 |
| Supervised + aug | 21/45 | 4 | 36 | 4 | 22 | 0.586 | 0.927 | 0.718 [0.65-0.79] | 1.0 | 0.985 |
| Fuzzy k-means | 35/45 | 11 | 4 | 8 | 4 | 0.917 | 0.8 | 0.854 [0.77-0.94] | 0.933 | 0.858 |
| Fuzzy k-means + aug | 34/45 | 10 | 5 | 8 | 5 | 0.9 | 0.818 | 0.857 [0.77-0.93] | 0.911 | 0.857 |

---

## External Models, Libraries & Datasets

* **Face detection & recognition:** [InsightFace](https://github.com/deepinsight/insightface) (`buffalo_l`: SCRFD + ArcFace ResNet-50), [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), [AuraFace-v1](https://huggingface.co/fal/AuraFace-v1) (Apache-2.0/MIT), [ONNX Runtime](https://onnxruntime.ai/).
* **Clustering, matching & UI:** [SciPy](https://scipy.org/), [python-igraph](https://python.igraph.org/), [leidenalg](https://github.com/vtraag/leidenalg), [FastAPI](https://fastapi.tiangolo.com/).
* **Benchmark datasets:** [LFW (scikit-learn mirror)](https://scikit-learn.org/stable/datasets/real_world.html#the-labeled-faces-in-the-wild-face-recognition-dataset), [CALFW](https://huggingface.co/datasets/marcelohaps/calfw), [CPLFW](https://huggingface.co/datasets/marcelohaps/cplfw).
* **Building features:** [DINOv3 (`facebook/dinov3-vith16plus-pretrain-lvd1689m`)](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m).

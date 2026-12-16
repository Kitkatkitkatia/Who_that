# Who_that

Face and place recognition for image metadata generation on EPFL archival images from the Culturage Heritage & Innovation Center (CHC).

## Face recognition - Done
Goal: Identify people on EPFL images

Using [InsightFace](https://www.insightface.ai), an open-source tool-kit for facial analysis.

1. face detection
2. face embedding
3. embedding clustering (K-means type)

Finally individual faces (each cluster) are labeled manually by users through a web app.

## Place identification - Work in Progress
Goal: Identify EPFL buildings on images

Using [DINOv3](https://ai.meta.com/research/dinov3/), a vision foundation model, places are embedded and then assigned to a building class.

* References : embeddings of the refs images are averaged to represent embedding of the class
* Queries : image is assigned to closest (similarity wise) class embedding

TO DO: Fine Tuning on selected EPFL building images. 

## Face vs Place

Both tasks are similar, but places are a finite, known set whereas faces are numerous and not always known. These differences influence our implemented solution.

# Quick start

## Face Labeler

Cluster-first local UI for labeling detected faces and exporting verified exemplars (`.npz`) plus per-image labels (`.json` or `.csv`).

### Requirements

Install the package and its UI dependencies into your face-extraction environment:

```bash
pip install -e ".[web]"
```

The installed `face-labeler` command is the supported entry point.

### Workflow

```bash
# 1. Detect faces, align/save 160x160 crops, and store embeddings in SQLite
face-labeler extract --input_folder ./photos --workspace ./work --backend insightface

# 2. Over-cluster unlabeled faces (enforces same-photo cannot-link)
face-labeler cluster --workspace ./work --min_face_size 48 --min_det_score 0.55 --distance_threshold 0.48

# 3. Label clusters, triage borderline faces, and bulk-assign stragglers
face-labeler serve --input_folder ./photos --workspace ./work

# 4. Auto-assign high-confidence matches from verified exemplars
face-labeler propagate --workspace ./work --high_thresh 0.50

# 5. Export verified exemplars and resolved image labels
face-labeler export --workspace ./work --output_npz ./refs.npz --output_labels ./labels.json

# Reset all labels while keeping the indexed faces and their embeddings
face-labeler reset --workspace ./work --yes
```

Open `http://127.0.0.1:8000` after starting `serve`. Re-run `cluster` -> `serve` -> `propagate` as needed; `verified` faces stay locked.
The `reset` command clears face assignments (including ignored/auto labels), clusters, people, and undo history. It preserves face embeddings, indexed images, model metadata, and crops. It does not modify previously exported files such as `labels.json` or `refs.npz`; export again after relabeling.

### UI Modes & Shortcuts

* **Clusters:** Shows medoid crops first and farthest members last so bad merges stand out. Verify with an existing or new name, **Ignore** junk, or **Hide stranger** to absorb a recurring unknown without exporting them.
* **Triage:** Reviews borderline faces one by one.
  * `1`–`5`: assign candidate
  * `Enter`: accept candidate #1
  * `N`: new person
  * `S`: skip for this session (returns on reload)
  * `X`: ignore
* **Bulk Stragglers:** Lists unassigned faces ranked by similarity to one person. Click or `Shift`-click a range to assign or ignore together.
* **Global:** `Space` toggles the full-photo bounding-box overlay for the hovered face; `Z` undoes the last assignment.

### Outputs & Notes

* `work/labels.db` holds working state, `verified` exemplars, and model metadata (`backend`, `model_id`). Use a new `--workspace` if you switch models.
* `refs.npz` stores `(K, 512)` float32 exemplar arrays per non-hidden person and works with `get_image_face_labels.py`.
* `labels.json` includes `width`, `height`, `faces_detected` (all stored detections), and exported `faces`. Pass `--include_auto` to include `auto` matches, or use `.csv` for `--output_labels`.
* When hiding strangers often, keep `--high_thresh` conservative (`0.52`–`0.58`) so real people are not quietly absorbed.
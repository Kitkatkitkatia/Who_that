from contextlib import closing
import json
from pathlib import Path

import numpy as np

from ..recognition.matching import (
    cluster_embeddings,
    decode_embedding,
    merge_confident_clusters,
    plan_propagation,
    score_candidates,
)
from ..storage.sqlite import (
    fetch_clusterable_faces,
    fetch_propagation_targets,
    fetch_verified_pairs,
    load_verified_exemplars,
    open_db,
    reset_labels,
    write_clusters,
    write_propagation,
)


def run_cluster(args) -> None:
    """Cluster eligible unlabeled faces via Stage 1 constrained UPGMA and Stage 2 signed Leiden CPM."""
    with closing(open_db(Path(args.workspace).resolve())) as conn:
        rows = fetch_clusterable_faces(conn)
        eligible = []
        embeddings = []
        for row in rows:
            x1, y1, x2, y2 = json.loads(row["bbox_json"])
            if min(x2 - x1, y2 - y1) < args.min_face_size:
                continue
            if row["det_score"] is not None and row["det_score"] < args.min_det_score:
                continue
            eligible.append(row)
            embeddings.append(decode_embedding(row["embedding"]))

        if not eligible:
            write_clusters(conn, [])
            print("No eligible faces to cluster.")
            return

        matrix = np.vstack(embeddings).astype(np.float32)
        image_ids = np.array([row["image_id"] for row in eligible], dtype=np.int64)
        labels = cluster_embeddings(matrix, image_ids, args.distance_threshold)
        labels = merge_confident_clusters(
            matrix,
            image_ids,
            labels,
            min_sim=getattr(args, "min_sim", 0.44),
            resolution=getattr(args, "resolution", 0.15),
        )
        write_clusters(
            conn,
            [(int(cluster_id), int(row["id"])) for row, cluster_id in zip(eligible, labels)],
        )

    print(f"Clustered {len(eligible)} faces into {len(set(labels.tolist()))} clusters.")


def run_propagate(args) -> None:
    """Auto-assign unlabeled faces matching verified exemplars via per-image bipartite matching."""
    with closing(open_db(Path(args.workspace).resolve())) as conn:
        people = load_verified_exemplars(conn, include_hidden=True)
        if not people:
            print("No verified exemplars yet; label a few clusters first.")
            return

        rows = fetch_propagation_targets(conn)
        if not rows:
            print("No unlabeled/auto faces to update.")
            return

        verified_pairs = fetch_verified_pairs(conn)
        candidates = np.vstack([decode_embedding(row["embedding"]) for row in rows]).astype(
            np.float32
        )
        scores = score_candidates(candidates, [person["matrix"] for person in people], top_k=args.top_k)
        face_ids = [int(row["id"]) for row in rows]
        image_ids = [int(row["image_id"]) for row in rows]
        assigned = plan_propagation(
            face_ids,
            image_ids,
            scores,
            [person["id"] for person in people],
            verified_pairs,
            args.high_thresh,
        )
        write_propagation(conn, face_ids, assigned)

    print(f"Auto-assigned {len(assigned)} of {len(rows)} faces (threshold >= {args.high_thresh:.2f}).")


def run_reset(args) -> None:
    workspace = Path(args.workspace).resolve()
    database = workspace / "labels.db"
    if not database.is_file():
        raise FileNotFoundError(f"No labels database found at {database}")

    with closing(open_db(workspace)) as conn:
        face_count = reset_labels(conn)

    print(
        f"Reset labels for {face_count} faces in {workspace}; "
        "face embeddings and indexed images were preserved."
    )

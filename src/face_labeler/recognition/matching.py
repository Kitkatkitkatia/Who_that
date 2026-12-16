import igraph as ig
import leidenalg
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform


def l2_normalize(vec: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        return None
    return (arr / norm).astype(np.float32)


def decode_embedding(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def cluster_embeddings(
    embeddings: np.ndarray,
    image_ids: np.ndarray,
    distance_threshold: float,
) -> np.ndarray:
    """Stage 1: Constrained average-linkage clustering (UPGMA) on cosine distances.

    Enforces a same-photo cannot-link prior by assigning a prohibitive distance
    penalty to face pairs sharing an image_id before cutting at distance_threshold.
    """
    n = len(embeddings)
    if n <= 1 or distance_threshold < 0.0:
        return np.arange(n, dtype=np.int64)

    dist = np.clip(1.0 - (embeddings @ embeddings.T), 0.0, 2.0).astype(np.float64)
    # Same-photo cannot-link: any conflicting pair has UPGMA avg >= penalty / (n^2 / 4) >> threshold.
    penalty = max(1e6, float(n) * float(n) * max(distance_threshold, 2.0) * 10.0)
    dist[image_ids[:, None] == image_ids[None, :]] = penalty
    np.fill_diagonal(dist, 0.0)

    z_mat = linkage(squareform(dist, checks=False), method="average")
    return (fcluster(z_mat, t=distance_threshold, criterion="distance") - 1).astype(np.int64)


def pick_cluster_samples(embeddings: np.ndarray, limit: int = 10) -> list[tuple[int, float]]:
    """Select representative faces ordered from closest to the cluster medoid to farthest outliers."""
    dist_mat = np.clip(1.0 - (embeddings @ embeddings.T), 0.0, 2.0)
    medoid_idx = int(np.argmin(dist_mat.mean(axis=1)))
    order = np.argsort(dist_mat[medoid_idx]).tolist()
    half = limit // 2
    picked = order if len(order) <= limit else order[:half] + order[-(limit - half) :]
    return [(idx, float(dist_mat[medoid_idx, idx])) for idx in picked]


def score_candidates(
    cand_matrix: np.ndarray,
    exemplar_matrices: list[np.ndarray],
    top_k: int,
) -> np.ndarray:
    """Score candidate faces against each person via mean top-k cosine similarity to verified exemplars."""
    scores = np.full((cand_matrix.shape[0], len(exemplar_matrices)), -1.0, dtype=np.float32)
    for idx, mat in enumerate(exemplar_matrices):
        sims = cand_matrix @ mat.T
        k = min(top_k, sims.shape[1])
        top_vals = np.partition(sims, -k, axis=1)[:, -k:]
        scores[:, idx] = top_vals.mean(axis=1)
    return scores


def plan_propagation(
    face_ids: list[int],
    image_ids: list[int],
    scores: np.ndarray,
    person_ids: list[int],
    verified_pairs: set[tuple[int, int]],
    high_thresh: float,
) -> dict[int, int]:
    """Assign high-confidence faces per image via maximum-weight bipartite matching (Hungarian algorithm)."""
    if not face_ids or not person_ids:
        return {}

    offset = max(0.0, 1e-6 - high_thresh)
    by_image: dict[int, list[int]] = {}
    for r_idx, img_id in enumerate(image_ids):
        by_image.setdefault(img_id, []).append(r_idx)

    assigned: dict[int, int] = {}
    for img_id, rows in by_image.items():
        cols = [j for j, pid in enumerate(person_ids) if (img_id, pid) not in verified_pairs]
        if not cols:
            continue
        sub = scores[np.ix_(rows, cols)]
        valid = sub >= high_thresh
        if not valid.any():
            continue
        weights = np.where(valid, sub.astype(np.float64) + offset, 0.0)
        for r, c in zip(*linear_sum_assignment(weights, maximize=True)):
            if valid[r, c]:
                assigned[face_ids[rows[r]]] = person_ids[cols[c]]
    return assigned


def merge_confident_clusters(
    embeddings: np.ndarray,
    image_ids: np.ndarray,
    labels: np.ndarray,
    min_sim: float = 0.44,
    resolution: float = 0.15,
) -> np.ndarray:
    """Stage 2: Refine sub-clusters using Signed Leiden CPM community detection.

    Builds a signed graph with positive cosine-similarity edges (>= min_sim) for
    cross-image pairs and large negative penalty edges for same-image pairs to
    enforce cannot-link while recombining pose and lighting sub-clusters.
    """
    n = len(embeddings)
    if n <= 1:
        return labels.copy()

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    valid = np.isfinite(norms[:, 0]) & (norms[:, 0] > 0.0)
    normed = np.zeros_like(embeddings, dtype=np.float32)
    normed[valid] = embeddings[valid] / norms[valid]

    sim = normed @ normed.T
    sim[~valid, :] = -1.0
    sim[:, ~valid] = -1.0

    r, c = np.nonzero(sim >= min_sim)
    pos = (r < c) & (image_ids[r] != image_ids[c])
    sr, sc = np.nonzero(image_ids[:, None] == image_ids[None, :])
    neg = sr < sc

    edges = list(zip(r[pos].tolist(), c[pos].tolist())) + list(zip(sr[neg].tolist(), sc[neg].tolist()))
    penalty = -max(1e6, float(n) * float(n))
    weights = sim[r[pos], c[pos]].tolist() + [penalty] * int(neg.sum())

    graph = ig.Graph(n=n, edges=edges, directed=False)
    _, init = np.unique(labels, return_inverse=True)
    part = leidenalg.find_partition(
        graph,
        leidenalg.CPMVertexPartition,
        weights=weights,
        initial_membership=init.tolist(),
        resolution_parameter=resolution,
        seed=0,
    )
    return np.asarray(part.membership, dtype=np.int64)

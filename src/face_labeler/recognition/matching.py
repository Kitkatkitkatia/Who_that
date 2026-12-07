import numpy as np
import heapq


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
    n = len(embeddings)
    if n == 0:
        return np.array([], dtype=np.int64)
    if n == 1:
        return np.array([0], dtype=np.int64)

    dist = np.clip(1.0 - (embeddings @ embeddings.T), 0.0, 2.0).astype(np.float64)
    np.fill_diagonal(dist, 0.0)

    alive = np.ones(n, dtype=bool)
    ver = [0] * n
    sizes = [1] * n
    members = [[i] for i in range(n)]
    cluster_images = [{int(image_ids[i])} for i in range(n)]

    heap: list[tuple[float, int, int, int, int]] = []
    for i in range(n):
        js = np.flatnonzero(dist[i, i + 1 :] <= distance_threshold) + (i + 1)
        for j in js:
            j_idx = int(j)
            if cluster_images[i].isdisjoint(cluster_images[j_idx]):
                heapq.heappush(heap, (float(dist[i, j_idx]), i, j_idx, 0, 0))

    while heap:
        _, u, v, vu, vv = heapq.heappop(heap)
        if not (alive[u] and alive[v]) or ver[u] != vu or ver[v] != vv:
            continue
        if not cluster_images[u].isdisjoint(cluster_images[v]):
            continue

        nu, nv = sizes[u], sizes[v]
        alive[v] = False
        ver[u] += 1
        ver[v] += 1
        sizes[u] = nu + nv
        members[u].extend(members[v])
        members[v] = []
        cluster_images[u].update(cluster_images[v])

        # Exact UPGMA distance update over true face distances
        d_row = (nu * dist[u] + nv * dist[v]) / (nu + nv)
        dist[u] = d_row
        dist[:, u] = d_row
        dist[u, u] = 0.0

        candidates = np.flatnonzero(alive & (d_row <= distance_threshold))
        for k in candidates:
            k_idx = int(k)
            if k_idx == u or not cluster_images[u].isdisjoint(cluster_images[k_idx]):
                continue
            a, b = (u, k_idx) if u < k_idx else (k_idx, u)
            heapq.heappush(heap, (float(d_row[k_idx]), a, b, ver[a], ver[b]))

    labels = np.empty(n, dtype=np.int64)
    for label, root in enumerate(np.flatnonzero(alive)):
        labels[members[int(root)]] = label
    return labels


def pick_cluster_samples(embeddings: np.ndarray, limit: int = 10) -> list[tuple[int, float]]:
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
    proposals: list[tuple[float, int, int]] = []
    for r_idx in range(len(face_ids)):
        for p_idx, person_id in enumerate(person_ids):
            score = float(scores[r_idx, p_idx])
            if score >= high_thresh:
                proposals.append((score, r_idx, person_id))
    proposals.sort(key=lambda item: item[0], reverse=True)

    claimed_faces: set[int] = set()
    claimed_pairs = set(verified_pairs)
    assigned: dict[int, int] = {}

    for _, r_idx, person_id in proposals:
        face_id = face_ids[r_idx]
        image_id = image_ids[r_idx]
        if face_id in claimed_faces or (image_id, person_id) in claimed_pairs:
            continue
        claimed_faces.add(face_id)
        claimed_pairs.add((image_id, person_id))
        assigned[face_id] = person_id

    return assigned

def merge_confident_clusters(
    embeddings: np.ndarray,
    image_ids: np.ndarray,
    labels: np.ndarray,
    min_border_sim: float = 0.44,
    strong_sim: float = 0.50,
    min_margin: float = 0.06,
    top_k: int = 3,
    support_fraction: float = 0.70,
) -> np.ndarray:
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
    np.fill_diagonal(sim, -1.0)

    raw_members: dict[int, list[int]] = {}
    images: dict[int, set[int]] = {}
    img_clusters: dict[int, set[int]] = {}
    for idx, cid in enumerate(labels.tolist()):
        img_id = int(image_ids[idx])
        raw_members.setdefault(cid, []).append(idx)
        images.setdefault(cid, set()).add(img_id)
        img_clusters.setdefault(img_id, set()).add(cid)

    members = {cid: np.asarray(idxs, dtype=np.int64) for cid, idxs in raw_members.items()}
    ver = {cid: 0 for cid in members}
    pct = 100.0 * (1.0 - support_fraction)

    # Exact bound: top-k mean cannot clear min_border_sim if pair max is lower
    adj_max: dict[int, dict[int, float]] = {cid: {} for cid in members}
    for i in range(n):
        ci = int(labels[i])
        row_nbrs = adj_max[ci]
        js = np.flatnonzero(sim[i, i + 1 :] >= min_border_sim) + (i + 1)
        for j in js:
            j_idx = int(j)
            cj = int(labels[j_idx])
            if ci == cj:
                continue
            val = float(sim[i, j_idx])
            if val > row_nbrs.get(cj, -1.0):
                row_nbrs[cj] = val
                adj_max[cj][ci] = val

    def orient(a: int, b: int) -> tuple[int, int]:
        na, nb = len(members[a]), len(members[b])
        if na < nb or (na == nb and a < b):
            return a, b
        return b, a

    def directed_support(small_id: int, target_id: int) -> float:
        block = sim[np.ix_(members[small_id], members[target_id])]
        k = min(top_k, block.shape[1])
        per_face = np.partition(block, -k, axis=1)[:, -k:].mean(axis=1)
        return float(np.percentile(per_face, pct))

    def conflicts_of(cid: int) -> set[int]:
        out_set: set[int] = set()
        for img_id in images[cid]:
            out_set.update(img_clusters[img_id])
        out_set.discard(cid)
        return out_set

    heap: list[tuple[float, int, int, int, int]] = []
    for a, nbrs in adj_max.items():
        for b in nbrs:
            if a >= b or not images[a].isdisjoint(images[b]):
                continue
            s_id, l_id = orient(a, b)
            sc = directed_support(s_id, l_id)
            if sc >= min_border_sim:
                heapq.heappush(heap, (-sc, s_id, l_id, 0, 0))

    while heap:
        neg_score, small_id, large_id, vs, vl = heapq.heappop(heap)
        if small_id not in members or large_id not in members:
            continue
        if ver[small_id] != vs or ver[large_id] != vl:
            continue
        if not images[small_id].isdisjoint(images[large_id]):
            continue

        score = -neg_score
        if score < strong_sim:
            rivals = conflicts_of(small_id) | conflicts_of(large_id)
            rivals.discard(small_id)
            rivals.discard(large_id)
            rival_best = -1.0
            for other_id in rivals:
                rival_score = directed_support(small_id, other_id)
                if rival_score > rival_best:
                    rival_best = rival_score
            if score - rival_best < min_margin:
                continue

        members[large_id] = np.concatenate([members[large_id], members.pop(small_id)])
        small_imgs = images.pop(small_id)
        for img_id in small_imgs:
            img_clusters[img_id].discard(small_id)
            img_clusters[img_id].add(large_id)
        images[large_id].update(small_imgs)

        ver[large_id] += 1
        ver.pop(small_id)

        small_nbrs = adj_max.pop(small_id)
        large_nbrs = adj_max[large_id]
        small_nbrs.pop(large_id, None)
        large_nbrs.pop(small_id, None)

        for nbr, val in small_nbrs.items():
            adj_max[nbr].pop(small_id, None)
            best_val = max(val, large_nbrs.get(nbr, -1.0))
            large_nbrs[nbr] = best_val
            adj_max[nbr][large_id] = best_val

        for nbr in large_nbrs:
            if not images[large_id].isdisjoint(images[nbr]):
                continue
            s_id, l_id = orient(large_id, nbr)
            sc = directed_support(s_id, l_id)
            if sc >= min_border_sim:
                heapq.heappush(heap, (-sc, s_id, l_id, ver[s_id], ver[l_id]))

    out = np.empty(n, dtype=np.int64)
    for new_id, idxs in enumerate(members.values()):
        out[idxs] = new_id
    return out

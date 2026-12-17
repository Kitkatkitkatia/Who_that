from contextlib import closing
import json
import sqlite3
import cv2
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..recognition.matching import decode_embedding, pick_cluster_samples, score_candidates
from ..storage.sqlite import (
    ConflictError,
    assign_faces,
    fetch_cluster_rows,
    fetch_people,
    fetch_straggler_candidates,
    fetch_unlabeled_faces,
    get_image_rel_path,
    load_verified_exemplars,
    open_db,
    undo_last,
    fetch_labeled_people_counts,
    fetch_labeled_images,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def resolve_input_image(input_root: Path, rel_path: str) -> Path | None:
    root = input_root.resolve()
    relative = Path(rel_path)
    if relative.is_absolute() or ".." in relative.parts:
        return None

    direct = (root / relative).resolve()
    if direct.is_relative_to(root) and direct.is_file():
        return direct

    parts = relative.parts
    if not parts:
        return None

    matches = []
    for candidate in root.rglob("*"):
        if candidate.name != parts[-1]:
            continue
        resolved = candidate.resolve()
        if not resolved.is_file() or not resolved.is_relative_to(root):
            continue
        if resolved.relative_to(root).parts[-len(parts):] == parts:
            matches.append(resolved)
            if len(matches) > 1:
                return None
    return matches[0] if matches else None


class AssignBody(BaseModel):
    face_ids: list[int]
    name: str | None = None
    status: Literal["verified", "ignored", "unlabeled"] = "verified"
    hidden: bool = False
    force: bool = False
    must_be_new: bool = False


def parse_skip_ids(raw: str) -> set[int]:
    return {int(part.strip()) for part in raw.split(",") if part.strip().isdigit()}


def face_payload(row: sqlite3.Row) -> dict:
    return {
        "id": int(row["id"]),
        "image_id": int(row["image_id"]),
        "bbox": json.loads(row["bbox_json"]),
        "width": int(row["width"]),
        "height": int(row["height"]),
    }


def build_app(
    input_dir: Path,
    workspace: Path,
    low_thresh: float,
    high_thresh: float,
    top_k: int,
) -> FastAPI:
    app = FastAPI()
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    input_root = Path(input_dir).resolve()

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/crop/{face_id}")
    def get_crop(face_id: int):
        path = workspace / "crops" / f"{face_id}.jpg"
        if not path.is_file():
            raise HTTPException(404, "Crop missing")
        return FileResponse(path)

    @app.get("/image/{image_id}")
    def get_image(image_id: int):
        with closing(open_db(workspace)) as conn:
            rel_path = get_image_rel_path(conn, image_id)
        if not rel_path:
            raise HTTPException(404, "Image missing")
        img_path = resolve_input_image(input_root, rel_path)
        if img_path is None:
            raise HTTPException(404, "Image file missing on disk")
        return FileResponse(img_path)

    @app.get("/api/people")
    def get_people():
        with closing(open_db(workspace)) as conn:
            return fetch_people(conn)

    @app.get("/api/clusters")
    def get_clusters(
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=25, ge=1, le=100),
        min_size: int = Query(default=2, ge=1),
    ):
        with closing(open_db(workspace)) as conn:
            rows = fetch_cluster_rows(conn)

        grouped: dict[int, list[sqlite3.Row]] = {}
        for row in rows:
            grouped.setdefault(int(row["cluster_id"]), []).append(row)

        ordered = sorted(
            grouped.items(),
            key=lambda kv: (-len(kv[1]), kv[0]),
        )
        eligible = [(cid, items) for cid, items in ordered if len(items) >= min_size]
        page = eligible[offset : offset + limit]

        clusters = []
        for cid, items in page:
            mat = np.vstack([decode_embedding(r["embedding"]) for r in items]).astype(np.float32)
            samples = []
            for idx, dist in pick_cluster_samples(mat):
                payload = face_payload(items[idx])
                payload["dist"] = dist
                samples.append(payload)

            clusters.append(
                {
                    "cluster_id": cid,
                    "total": len(items),
                    "face_ids": [int(r["id"]) for r in items],
                    "samples": samples,
                }
            )

        return {
            "total_clusters": len(eligible),
            "hidden_small": len(ordered) - len(eligible),
            "offset": offset,
            "limit": limit,
            "clusters": clusters,
        }

    @app.get("/api/triage")
    def get_triage(skip: str = Query(default="")):
        skip_ids = parse_skip_ids(skip)
        with closing(open_db(workspace)) as conn:
            people = load_verified_exemplars(conn, include_hidden=False)
            rows = fetch_unlabeled_faces(conn)

        active_rows = [r for r in rows if int(r["id"]) not in skip_ids]
        skipped_count = len(rows) - len(active_rows)

        if not active_rows:
            return {"remaining": 0, "skipped_count": skipped_count, "face": None, "candidates": []}
        if not people:
            return {
                "remaining": len(active_rows),
                "skipped_count": skipped_count,
                "face": face_payload(active_rows[0]),
                "candidates": [],
            }

        cand = np.vstack([decode_embedding(r["embedding"]) for r in active_rows]).astype(np.float32)
        sim = score_candidates(cand, [p["matrix"] for p in people], top_k=top_k)
        best = sim.max(axis=1)

        gray_idx = [i for i, s in enumerate(best.tolist()) if low_thresh <= s < high_thresh]
        gray_idx.sort(key=lambda i: abs(float(best[i]) - 0.5 * (low_thresh + high_thresh)))
        chosen = gray_idx[0] if gray_idx else int(np.argmax(best))

        top_order = np.argsort(-sim[chosen])[:5].tolist()
        cands = [
            {
                "name": people[p_idx]["name"],
                "thumb_face_id": people[p_idx]["thumb_face_id"],
                "score": float(sim[chosen, p_idx]),
            }
            for p_idx in top_order
        ]
        return {
            "remaining": len(gray_idx) if gray_idx else len(active_rows),
            "skipped_count": skipped_count,
            "face": face_payload(active_rows[chosen]),
            "candidates": cands,
        }

    @app.get("/api/stragglers")
    def get_stragglers(person: str):
        with closing(open_db(workspace)) as conn:
            people = [
                p for p in load_verified_exemplars(conn, include_hidden=False)
                if p["name"] == person
            ]
            if not people:
                return []
            rows = fetch_straggler_candidates(conn)

        if not rows:
            return []
        cand = np.vstack([decode_embedding(r["embedding"]) for r in rows]).astype(np.float32)
        scores = score_candidates(cand, [people[0]["matrix"]], top_k=top_k)[:, 0]
        order = np.argsort(-scores)[:120].tolist()

        out = []
        for idx in order:
            payload = face_payload(rows[idx])
            payload["score"] = float(scores[idx])
            out.append(payload)
        return out

    @app.post("/api/assign")
    def post_assign(body: AssignBody):
        with closing(open_db(workspace)) as conn:
            try:
                updated = assign_faces(
                    conn,
                    face_ids=body.face_ids,
                    name=body.name,
                    status=body.status,
                    hidden=body.hidden,
                    force=body.force,
                    must_be_new=body.must_be_new,
                )
            except LookupError as exc:
                raise HTTPException(404, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            except ConflictError as exc:
                raise HTTPException(409, str(exc)) from exc
        return {"updated": updated}

    @app.post("/api/undo")
    def post_undo():
        with closing(open_db(workspace)) as conn:
            try:
                restored = undo_last(conn)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        return {"restored": restored}

    @app.get("/thumb/{image_id}")
    def get_image_thumb(image_id: int, max_side: int = Query(default=640, ge=160, le=1280)):
        with closing(open_db(workspace)) as conn:
            row = conn.execute("SELECT rel_path FROM images WHERE id = ?", (image_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Image not found")

        thumb_path = workspace / "thumbs" / f"{image_id}_{max_side}.jpg"
        if not thumb_path.exists():
            src_path = resolve_input_image(input_root, row["rel_path"])
            if src_path is None:
                raise HTTPException(status_code=404, detail="Image file missing on disk")
            img = cv2.imread(str(src_path))
            if img is None:
                raise HTTPException(status_code=404, detail="Source file unreadable")
            h, w = img.shape[:2]
            scale = max_side / max(h, w)
            if scale < 1.0:
                img = cv2.resize(
                    img,
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            thumb_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(thumb_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

        return FileResponse(thumb_path, media_type="image/jpeg")

    @app.get("/api/labeled-images")
    def get_labeled_images(
        person: str | None = None,
        include_auto: bool = Query(default=False),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=30, ge=1, le=100),
    ):
        statuses = ("verified", "auto") if include_auto else ("verified",)
        with closing(open_db(workspace)) as conn:
            people = [
                {"name": r["name"], "image_count": int(r["image_count"])}
                for r in fetch_labeled_people_counts(conn, statuses)
            ]
            active = (
                person
                if any(p["name"] == person for p in people)
                else (people[0]["name"] if people else None)
            )
            if active is None:
                return {
                    "people": [],
                    "person": None,
                    "total": 0,
                    "offset": offset,
                    "limit": limit,
                    "images": [],
                }
            total, rows = fetch_labeled_images(conn, active, statuses, offset=offset, limit=limit)

        images = [
            {
                "image_id": int(r["image_id"]),
                "rel_path": r["rel_path"],
                "width": int(r["width"]),
                "height": int(r["height"]),
                "face_ids": [int(fid) for fid in json.loads(r["face_ids_json"])],
                "bboxes": [
                    json.loads(b) if isinstance(b, str) else b
                    for b in json.loads(r["bboxes_json"])
                ],
            }
            for r in rows
        ]
        return {
            "people": people,
            "person": active,
            "total": total,
            "offset": offset,
            "limit": limit,
            "images": images,
        }

    return app


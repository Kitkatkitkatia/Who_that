from contextlib import closing
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from ..extractors.factory import create_extractor
from ..recognition.matching import l2_normalize
from ..storage.sqlite import check_or_record_model, open_db

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def save_face_crop(img: np.ndarray, bbox: list[float], out_path: Path, size: int = 160) -> None:
    """Save a padded square JPEG preview crop expanded by 1.35x around the face bounding box."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    side = max(bw, bh) * 1.35
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    sx1 = max(0, int(round(cx - side / 2)))
    sy1 = max(0, int(round(cy - side / 2)))
    sx2 = min(w, int(round(cx + side / 2)))
    sy2 = min(h, int(round(cy + side / 2)))

    crop = img[sy1:sy2, sx1:sx2]
    if crop.size == 0:
        return
    ch, cw = crop.shape[:2]
    canvas_side = max(ch, cw)
    canvas = np.zeros((canvas_side, canvas_side, 3), dtype=crop.dtype)
    oy = (canvas_side - ch) // 2
    ox = (canvas_side - cw) // 2
    canvas[oy : oy + ch, ox : ox + cw] = crop
    resized = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), resized, [cv2.IMWRITE_JPEG_QUALITY, 90])


def extract_folder(args) -> None:
    """Detect faces in all new images under input_folder, store L2-normalized embeddings in SQLite, and save crops."""
    input_dir = Path(args.input_folder).resolve()
    workspace = Path(args.workspace).resolve()
    with closing(open_db(workspace)) as conn:
        check_or_record_model(conn, args.backend, args.model_name)
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('input_folder', ?)",
            (str(input_dir),),
        )
        conn.commit()

        image_paths = sorted(
            p for p in input_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        existing_paths = {
            row["rel_path"] for row in conn.execute("SELECT rel_path FROM images").fetchall()
        }
        pending = [
            (p, p.relative_to(input_dir).as_posix())
            for p in image_paths
            if p.relative_to(input_dir).as_posix() not in existing_paths
        ]
        skipped_images = len(image_paths) - len(pending)

        if not pending:
            print(f"No new images to index ({skipped_images} already indexed in {workspace}).")
            return

        extractor = create_extractor(
            args.backend,
            model_name=args.model_name,
            cache_dir=args.cache_dir,
            det_thresh=args.det_thresh,
            det_size=tuple(args.det_size),
            ctx_id=args.ctx_id,
        )
        added_images = 0
        added_faces = 0

        bar = tqdm(pending, total=len(pending), desc="Extracting", unit="img", dynamic_ncols=True)
        with bar as items:
            for image_path, rel_path in items:
                img = cv2.imread(str(image_path))
                if img is None:
                    message = f"[warn] Could not read image: {rel_path}"
                    bar.write(message)
                    continue

                h, w = img.shape[:2]
                cur = conn.execute(
                    "INSERT INTO images (rel_path, width, height) VALUES (?, ?, ?)",
                    (rel_path, w, h),
                )
                inserted_image_id = cur.lastrowid
                if inserted_image_id is None:
                    raise RuntimeError(f"SQLite did not return an ID for image {rel_path}")
                image_id = inserted_image_id
                added_images += 1

                for face in extractor.get_all_embeddings(img):
                    emb = l2_normalize(face["embedding"])
                    if emb is None:
                        continue
                    bbox = [round(float(v), 2) for v in face["bbox"]]
                    det_score = face.get("det_score")
                    det_val = float(det_score) if det_score is not None else None
                    short_side = min(bbox[2] - bbox[0], bbox[3] - bbox[1])
                    status = "ignored" if short_side < args.min_store_size else "unlabeled"

                    fcur = conn.execute(
                        """
                        INSERT INTO faces (image_id, bbox_json, det_score, embedding, status)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (image_id, json.dumps(bbox), det_val, emb.tobytes(), status),
                    )
                    inserted_face_id = fcur.lastrowid
                    if inserted_face_id is None:
                        raise RuntimeError(f"SQLite did not return an ID for a face in {rel_path}")
                    face_id = inserted_face_id
                    save_face_crop(img, bbox, workspace / "crops" / f"{face_id}.jpg")
                    added_faces += 1

                conn.commit()
                bar.set_postfix(faces=added_faces, refresh=False)


    print(
        f"Indexed {added_images} new images and {added_faces} faces "
        f"({skipped_images} skipped) into {workspace}"
    )
from contextlib import closing
import csv
import json
from pathlib import Path

import numpy as np

from ..storage.sqlite import load_verified_exemplars, open_db


def export_workspace(args) -> None:
    with closing(open_db(Path(args.workspace).resolve())) as conn:
        people = load_verified_exemplars(conn, include_hidden=False)
        if not people:
            raise ValueError("No non-hidden verified exemplars to export.")

        npz_path = Path(args.output_npz).with_suffix(".npz")
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {p["name"]: p["matrix"].astype(np.float32) for p in people}
        np.savez(npz_path, **arrays)  # type: ignore[arg-type]
        print(f"Saved exemplar arrays for {len(arrays)} people to {npz_path}")

        if not args.output_labels:
            return

        status_filter = ("verified", "auto") if args.include_auto else ("verified",)
        placeholders = ",".join("?" for _ in status_filter)
        meta = {
            r["key"]: r["value"]
            for r in conn.execute("SELECT key, value FROM meta").fetchall()
        }
        image_rows = conn.execute(
            """
            SELECT i.id, i.rel_path, i.width, i.height, COUNT(f.id) AS faces_detected
            FROM images i
            LEFT JOIN faces f ON f.image_id = i.id
            GROUP BY i.id, i.rel_path, i.width, i.height
            ORDER BY i.rel_path
            """
        ).fetchall()
        tag_rows = conn.execute(
            f"""
            SELECT f.image_id, p.id AS person_id, p.name, f.status, f.bbox_json
            FROM faces f
            JOIN people p ON p.id = f.person_id
            WHERE p.hidden = 0 AND f.status IN ({placeholders})
            """,
            status_filter,
        ).fetchall()

    by_image: dict[int, list[dict]] = {}
    for tr in tag_rows:
        by_image.setdefault(int(tr["image_id"]), []).append(
            {
                "person_id": int(tr["person_id"]),
                "name": tr["name"],
                "status": tr["status"],
                "bbox": json.loads(tr["bbox_json"]),
            }
        )

    raw_root = getattr(args, "input_folder", None) or meta.get("input_folder")
    input_root = Path(raw_root).resolve() if raw_root else None

    def resolve_full_path(rel_path: str) -> str | None:
        return str((input_root / rel_path).resolve()) if input_root is not None else None

    out_path = Path(args.output_labels)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    if out_path.suffix.lower() == ".csv":
        with tmp_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "full_path", "faces_detected", "people"])
            for img_row in image_rows:
                names = sorted({item["name"] for item in by_image.get(int(img_row["id"]), [])})
                writer.writerow(
                    [
                        img_row["rel_path"],
                        resolve_full_path(img_row["rel_path"]) or "",
                        int(img_row["faces_detected"]),
                        ";".join(names),
                    ]
                )
    else:
        payload = {
            "schema_version": 1,
            "model": {
                "backend": meta.get("backend"),
                "model_id": meta.get("model_id"),
            },
            "export": {
                "include_auto": bool(args.include_auto),
                "coord_space": "oriented_pixels_xyxy",
                "input_folder": str(input_root) if input_root is not None else None,
            },
            "images": [
                {
                    "image": img_row["rel_path"],
                    "full_path": resolve_full_path(img_row["rel_path"]),
                    "width": int(img_row["width"]),
                    "height": int(img_row["height"]),
                    "faces_detected": int(img_row["faces_detected"]),
                    "faces": by_image.get(int(img_row["id"]), []),
                }
                for img_row in image_rows
            ],
        }
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    tmp_path.replace(out_path)
    print(f"Saved image labels to {out_path}")
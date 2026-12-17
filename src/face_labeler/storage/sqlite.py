import json
import sqlite3
from pathlib import Path

import numpy as np

from ..recognition.matching import decode_embedding

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY,
    rel_path TEXT NOT NULL UNIQUE,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS people (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    hidden INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY,
    image_id INTEGER NOT NULL REFERENCES images(id),
    bbox_json TEXT NOT NULL,
    det_score REAL,
    embedding BLOB NOT NULL,
    person_id INTEGER REFERENCES people(id),
    cluster_id INTEGER,
    status TEXT NOT NULL DEFAULT 'unlabeled'
        CHECK (status IN ('unlabeled', 'auto', 'verified', 'ignored'))
);

CREATE TABLE IF NOT EXISTS undo_log (
    id INTEGER PRIMARY KEY,
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_faces_status ON faces(status);
CREATE INDEX IF NOT EXISTS idx_faces_cluster ON faces(cluster_id);
CREATE INDEX IF NOT EXISTS idx_faces_person ON faces(person_id);
"""

NOT_HIDDEN_AUTO_SQL = """
(
    f.person_id IS NULL
    OR NOT EXISTS (
        SELECT 1 FROM people p WHERE p.id = f.person_id AND p.hidden = 1
    )
)
"""


class ConflictError(Exception):
    pass


def open_db(workspace: Path) -> sqlite3.Connection:
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "crops").mkdir(exist_ok=True)
    conn = sqlite3.connect(workspace / "labels.db")
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    return conn


def check_or_record_model(conn: sqlite3.Connection, backend: str, model_name: str) -> None:
    model_id = model_name if backend == "insightface" else "auraface"
    for key, val in (("backend", backend), ("model_id", model_id)):
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        if row is None:
            conn.execute("INSERT INTO meta (key, value) VALUES (?, ?)", (key, val))
        elif row["value"] != val:
            raise ValueError(
                f"Workspace uses {key}={row['value']!r}, got {val!r}. "
                "Use a separate --workspace when switching embedding models."
            )
    conn.commit()


def load_verified_exemplars(conn: sqlite3.Connection, include_hidden: bool = True) -> list[dict]:
    where = "" if include_hidden else "WHERE hidden = 0"
    people = conn.execute(
        f"SELECT id, name, hidden FROM people {where} ORDER BY LOWER(name)"
    ).fetchall()
    out = []
    for p in people:
        rows = conn.execute(
            "SELECT id, embedding FROM faces WHERE person_id = ? AND status = 'verified' ORDER BY id",
            (p["id"],),
        ).fetchall()
        if not rows:
            continue
        mat = np.vstack([decode_embedding(r["embedding"]) for r in rows]).astype(np.float32)
        out.append(
            {
                "id": int(p["id"]),
                "name": p["name"],
                "hidden": bool(p["hidden"]),
                "thumb_face_id": int(rows[0]["id"]),
                "matrix": mat,
            }
        )
    return out


def fetch_clusterable_faces(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    conn.execute("UPDATE faces SET cluster_id = NULL WHERE status IN ('unlabeled', 'auto')")
    return conn.execute(
        f"""
        SELECT f.id, f.image_id, f.bbox_json, f.det_score, f.embedding
        FROM faces f
        WHERE f.status IN ('unlabeled', 'auto')
          AND {NOT_HIDDEN_AUTO_SQL}
        """
    ).fetchall()


def write_clusters(conn: sqlite3.Connection, updates: list[tuple[int, int]]) -> None:
    if updates:
        conn.executemany("UPDATE faces SET cluster_id = ? WHERE id = ?", updates)
    conn.commit()


def fetch_propagation_targets(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT id, image_id, embedding FROM faces WHERE status IN ('unlabeled', 'auto')"
    ).fetchall()


def fetch_verified_pairs(conn: sqlite3.Connection) -> set[tuple[int, int]]:
    rows = conn.execute(
        "SELECT image_id, person_id FROM faces WHERE status = 'verified' AND person_id IS NOT NULL"
    ).fetchall()
    return {(int(r["image_id"]), int(r["person_id"])) for r in rows}


def write_propagation(
    conn: sqlite3.Connection,
    face_ids: list[int],
    assigned: dict[int, int],
) -> None:
    updates = [
        (assigned[fid], "auto", fid) if fid in assigned else (None, "unlabeled", fid)
        for fid in face_ids
    ]
    conn.executemany("UPDATE faces SET person_id = ?, status = ? WHERE id = ?", updates)
    conn.commit()


def get_image_rel_path(conn: sqlite3.Connection, image_id: int) -> str | None:
    row = conn.execute("SELECT rel_path FROM images WHERE id = ?", (image_id,)).fetchone()
    return str(row["rel_path"]) if row else None


def fetch_people(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        """
        SELECT p.id, p.name, p.hidden,
               EXISTS(
                   SELECT 1 FROM faces f
                   WHERE f.person_id = p.id AND f.status = 'verified'
               ) AS has_exemplars
        FROM people p
        WHERE p.hidden = 0
        ORDER BY LOWER(p.name)
        """
    ).fetchall()
    return [
        {
            "id": int(r["id"]),
            "name": r["name"],
            "hidden": bool(r["hidden"]),
            "has_exemplars": bool(r["has_exemplars"]),
        }
        for r in rows
    ]


def fetch_cluster_rows(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        f"""
        SELECT f.id, f.image_id, f.bbox_json, f.cluster_id, f.embedding, i.width, i.height
        FROM faces f
        JOIN images i ON i.id = f.image_id
        WHERE f.cluster_id IS NOT NULL
          AND f.status IN ('unlabeled', 'auto')
          AND {NOT_HIDDEN_AUTO_SQL}
        ORDER BY f.cluster_id, f.id
        """
    ).fetchall()


def fetch_unlabeled_faces(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT f.id, f.image_id, f.bbox_json, f.embedding, i.width, i.height
        FROM faces f
        JOIN images i ON i.id = f.image_id
        WHERE f.status = 'unlabeled'
        ORDER BY f.id
        """
    ).fetchall()


def fetch_straggler_candidates(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        f"""
        SELECT f.id, f.image_id, f.bbox_json, f.embedding, i.width, i.height
        FROM faces f
        JOIN images i ON i.id = f.image_id
        WHERE f.status IN ('unlabeled', 'auto')
          AND {NOT_HIDDEN_AUTO_SQL}
        """
    ).fetchall()


def assign_faces(
    conn: sqlite3.Connection,
    face_ids: list[int],
    name: str | None,
    status: str = "verified",
    hidden: bool = False,
    force: bool = False,
    must_be_new: bool = False,
) -> int:
    unique_ids = list(dict.fromkeys(face_ids))
    if not unique_ids:
        raise ValueError("No face_ids provided")

    placeholders = ",".join("?" for _ in unique_ids)
    rows = conn.execute(
        f"SELECT id, image_id, person_id, status FROM faces WHERE id IN ({placeholders})",
        unique_ids,
    ).fetchall()
    if not rows:
        raise LookupError("Faces not found")

    person_id = None
    if status not in ("ignored", "unlabeled"):
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("Person name required")
        existing = conn.execute("SELECT id FROM people WHERE name = ?", (clean_name,)).fetchone()
        if existing:
            if must_be_new:
                raise ConflictError("Name collision; retry")
            person_id = int(existing["id"])
        else:
            cursor = conn.execute(
                "INSERT INTO people (name, hidden) VALUES (?, ?)",
                (clean_name, 1 if hidden else 0),
            )
            inserted_person_id = cursor.lastrowid
            if inserted_person_id is None:
                raise RuntimeError("SQLite did not return an ID for the new person")
            person_id = inserted_person_id

        if not force:
            img_ids = [int(r["image_id"]) for r in rows]
            if len(img_ids) != len(set(img_ids)):
                raise ConflictError("Same-photo cannot-link: duplicate image in selection")
            img_ph = ",".join("?" for _ in img_ids)
            conflict = conn.execute(
                f"""
                SELECT 1 FROM faces
                WHERE person_id = ? AND status = 'verified'
                  AND image_id IN ({img_ph})
                  AND id NOT IN ({placeholders})
                """,
                [person_id, *img_ids, *unique_ids],
            ).fetchone()
            if conflict:
                raise ConflictError("Same-photo cannot-link: person already verified in image")

    undo_snapshot = [
        {"id": int(r["id"]), "person_id": r["person_id"], "status": r["status"]}
        for r in rows
    ]
    conn.execute(
        "INSERT INTO undo_log (payload_json) VALUES (?)",
        (json.dumps(undo_snapshot),),
    )
    conn.executemany(
        "UPDATE faces SET person_id = ?, status = ? WHERE id = ?",
        [(person_id, status, int(r["id"])) for r in rows],
    )
    conn.commit()
    return len(rows)


def undo_last(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT id, payload_json FROM undo_log ORDER BY id DESC LIMIT 1").fetchone()
    if not row:
        raise ValueError("Nothing to undo")
    snapshot = json.loads(row["payload_json"])
    conn.executemany(
        "UPDATE faces SET person_id = ?, status = ? WHERE id = ?",
        [(item["person_id"], item["status"], item["id"]) for item in snapshot],
    )
    conn.execute("DELETE FROM undo_log WHERE id = ?", (row["id"],))
    conn.commit()
    return len(snapshot)


def reset_labels(conn: sqlite3.Connection) -> int:
    face_count = int(conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0])
    with conn:
        conn.execute(
            "UPDATE faces SET person_id = NULL, cluster_id = NULL, status = 'unlabeled'"
        )
        conn.execute("DELETE FROM people")
        conn.execute("DELETE FROM undo_log")
    return face_count


def fetch_labeled_people_counts(
    conn: sqlite3.Connection,
    statuses: tuple[str, ...],
) -> list[sqlite3.Row]:
    placeholders = ",".join("?" for _ in statuses)
    return conn.execute(
        f"""
        SELECT p.name, COUNT(DISTINCT f.image_id) AS image_count
        FROM faces f
        JOIN people p ON p.id = f.person_id
        JOIN images i ON i.id = f.image_id
        WHERE p.hidden = 0
          AND f.status IN ({placeholders})
        GROUP BY p.id, p.name
        ORDER BY image_count DESC, p.name
        """,
        [*statuses],
    ).fetchall()


def fetch_labeled_images(
    conn: sqlite3.Connection,
    person_name: str,
    statuses: tuple[str, ...],
    offset: int = 0,
    limit: int = 30,
) -> tuple[int, list[sqlite3.Row]]:
    placeholders = ",".join("?" for _ in statuses)
    where = f"""
        FROM faces f
        JOIN people p ON p.id = f.person_id
        JOIN images i ON i.id = f.image_id
        WHERE p.hidden = 0
          AND p.name = ?
          AND f.status IN ({placeholders})
    """
    params = [person_name, *statuses]
    total = int(
        conn.execute(f"SELECT COUNT(DISTINCT f.image_id) {where}", params).fetchone()[0]
    )
    rows = conn.execute(
        f"""
        SELECT
            i.id AS image_id,
            i.rel_path,
            i.width,
            i.height,
            json_group_array(f.id) AS face_ids_json,
            json_group_array(f.bbox_json) AS bboxes_json
        {where}
        GROUP BY i.id, i.rel_path, i.width, i.height
        ORDER BY i.rel_path
        LIMIT ? OFFSET ?
        """,
        [*params, limit, offset],
    ).fetchall()
    return total, rows
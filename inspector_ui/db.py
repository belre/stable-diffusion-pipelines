"""SQLite storage layer for Inspector WebUI (POSIX relative paths for cross-platform portability)."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

VALID_STATUSES = (
    "auto_adopted",
    "pending",
    "adopt",
    "re_erase",
    "re_add",
    "manual_needed",
    "ng",
)

VALID_LAYER_TYPES = (
    "erase_mask",
    "erase_color_hint",
    "add_mask",
    "add_color_hint",
    "manual_mask",
)

VALID_STAGES = (
    "orig",
    "pass1",
    "pass2",
    "re_erase",
    "re_add",
    "manual_edit",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "-", text.strip().lower()).strip("-")
    return s or "snapshot"


def to_posix_rel(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    base_character TEXT NOT NULL DEFAULT '',
    revision_label TEXT NOT NULL DEFAULT 'revision-001',
    storage_rel_dir TEXT NOT NULL,
    config_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    orig_file_name TEXT NOT NULL,
    orig_rel_path TEXT NOT NULL,
    audit_bucket TEXT NOT NULL DEFAULT 'unknown',
    is_repair_target INTEGER NOT NULL DEFAULT 1,
    facing TEXT NOT NULL DEFAULT 'unknown',
    framing TEXT NOT NULL DEFAULT 'unknown',
    body_facing TEXT NOT NULL DEFAULT 'unknown',
    camera_angle TEXT NOT NULL DEFAULT 'unknown',
    head_scale REAL,
    extra_meta_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending',
    current_rev_id INTEGER,
    pass1_rev_id INTEGER,
    round_count INTEGER NOT NULL DEFAULT 0,
    has_manual_edit INTEGER NOT NULL DEFAULT 0,
    note TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    UNIQUE(project_id, orig_file_name)
);

CREATE INDEX IF NOT EXISTS idx_assets_project_status ON assets(project_id, status);
CREATE INDEX IF NOT EXISTS idx_assets_project_meta ON assets(project_id, facing, framing, camera_angle);

CREATE TABLE IF NOT EXISTS asset_revisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    parent_rev_id INTEGER,
    stage TEXT NOT NULL,
    round_no INTEGER NOT NULL DEFAULT 0,
    seed INTEGER,
    rel_path TEXT NOT NULL,
    template_name TEXT NOT NULL DEFAULT '',
    params_json TEXT NOT NULL DEFAULT '{}',
    job_id INTEGER,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_revisions_asset ON asset_revisions(asset_id, id);

CREATE TABLE IF NOT EXISTS asset_layers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    layer_type TEXT NOT NULL,
    version_no INTEGER NOT NULL DEFAULT 1,
    source TEXT NOT NULL DEFAULT 'import',
    rel_path TEXT NOT NULL,
    sha256 TEXT NOT NULL DEFAULT '',
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_layers_asset_active ON asset_layers(asset_id, layer_type, is_active);

CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    job_type TEXT NOT NULL,
    template_name TEXT NOT NULL DEFAULT '',
    params_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'queued',
    progress INTEGER NOT NULL DEFAULT 0,
    total INTEGER NOT NULL DEFAULT 0,
    message TEXT NOT NULL DEFAULT '',
    log_rel_path TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_jobs_project ON jobs(project_id, id DESC);
"""


class InspectorDB:
    """Thread-safe SQLite manager storing POSIX relative paths under workspace_dir."""

    def __init__(self, workspace_dir: Path | str):
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.projects_dir = self.workspace_dir / "projects"
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.workspace_dir / "inspector.db"
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.session() as conn:
            conn.executescript(SCHEMA_SQL)

    def resolve_path(self, rel_path: str) -> Path:
        """Resolve a stored POSIX relative path safely inside workspace_dir."""
        target = (self.workspace_dir / Path(rel_path)).resolve()
        ws = self.workspace_dir.resolve()
        if target != ws and ws not in target.parents:
            raise ValueError(f"Path escapes workspace: {rel_path}")
        return target

    # --- Settings ---

    def get_setting(self, key: str, default: str = "") -> str:
        with self.session() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self.session() as conn:
            conn.execute(
                "INSERT INTO settings(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    # --- Projects ---

    def suggest_next_project_name(self, base_character: str) -> tuple[str, str]:
        base = slugify(base_character or "character")
        with self.session() as conn:
            rows = conn.execute(
                "SELECT slug FROM projects WHERE base_character = ? OR slug LIKE ?",
                (base, f"{base}-revision-%"),
            ).fetchall()
        max_rev = 0
        pat = re.compile(rf"^{re.escape(base)}-revision-(\d+)$")
        for r in rows:
            m = pat.match(r["slug"])
            if m:
                max_rev = max(max_rev, int(m.group(1)))
        rev_label = f"revision-{max_rev + 1:03d}"
        return f"{base}-{rev_label}", rev_label

    def create_project(
        self,
        name: str,
        base_character: str = "",
        revision_label: str = "",
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            clean_name, auto_rev = self.suggest_next_project_name(base_character or "snapshot")
            revision_label = revision_label or auto_rev
        slug = slugify(clean_name)
        base_char = slugify(base_character) if base_character else slug.split("-revision-")[0]
        if not revision_label:
            m = re.search(r"(revision-\d+)$", slug)
            revision_label = m.group(1) if m else "revision-001"

        storage_dir = self.projects_dir / slug
        storage_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("orig", "layers", "revisions", "exports", "logs"):
            (storage_dir / sub).mkdir(parents=True, exist_ok=True)
        storage_rel = to_posix_rel(storage_dir, self.workspace_dir)
        now = utc_now_iso()

        with self.session() as conn:
            cur = conn.execute(
                """
                INSERT INTO projects(slug, name, base_character, revision_label, storage_rel_dir, config_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (slug, clean_name, base_char, revision_label, storage_rel, json.dumps(config or {}, ensure_ascii=False), now),
            )
            pid = int(cur.lastrowid)
        return self.get_project(pid)

    def get_project(self, project_id: int) -> dict[str, Any] | None:
        with self.session() as conn:
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            if not row:
                return None
            return self._enrich_project(conn, dict(row))

    def get_project_by_slug(self, slug: str) -> dict[str, Any] | None:
        with self.session() as conn:
            row = conn.execute("SELECT * FROM projects WHERE slug = ?", (slug,)).fetchone()
            if not row:
                return None
            return self._enrich_project(conn, dict(row))

    def list_projects(self) -> list[dict[str, Any]]:
        with self.session() as conn:
            rows = conn.execute("SELECT * FROM projects ORDER BY id DESC").fetchall()
            return [self._enrich_project(conn, dict(r)) for r in rows]

    def _enrich_project(self, conn: sqlite3.Connection, proj: dict[str, Any]) -> dict[str, Any]:
        proj["config"] = json.loads(proj.pop("config_json", "{}") or "{}")
        counts = {s: 0 for s in VALID_STATUSES}
        rows = conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM assets WHERE project_id = ? GROUP BY status",
            (proj["id"],),
        ).fetchall()
        total = 0
        for r in rows:
            st = r["status"]
            cnt = int(r["cnt"])
            counts[st] = cnt
            total += cnt
        repair_cnt = conn.execute(
            "SELECT COUNT(*) AS cnt FROM assets WHERE project_id = ? AND is_repair_target = 1",
            (proj["id"],),
        ).fetchone()["cnt"]
        proj["stats"] = {
            "total": total,
            "repair_targets": int(repair_cnt),
            "by_status": counts,
        }
        return proj

    # --- Assets & Revisions & Layers ---

    def insert_asset(
        self,
        project_id: int,
        orig_file_name: str,
        orig_rel_path: str,
        audit_bucket: str = "unknown",
        is_repair_target: bool = True,
        facing: str = "unknown",
        framing: str = "unknown",
        body_facing: str = "unknown",
        camera_angle: str = "unknown",
        head_scale: float | None = None,
        extra_meta: dict[str, Any] | None = None,
        status: str = "pending",
    ) -> int:
        now = utc_now_iso()
        with self.session() as conn:
            cur = conn.execute(
                """
                INSERT INTO assets(
                    project_id, orig_file_name, orig_rel_path, audit_bucket, is_repair_target,
                    facing, framing, body_facing, camera_angle, head_scale, extra_meta_json,
                    status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    orig_file_name,
                    orig_rel_path,
                    audit_bucket,
                    1 if is_repair_target else 0,
                    facing or "unknown",
                    framing or "unknown",
                    body_facing or "unknown",
                    camera_angle or "unknown",
                    head_scale,
                    json.dumps(extra_meta or {}, ensure_ascii=False),
                    status,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def add_revision(
        self,
        asset_id: int,
        stage: str,
        rel_path: str,
        parent_rev_id: int | None = None,
        round_no: int = 0,
        seed: int | None = None,
        template_name: str = "",
        params: dict[str, Any] | None = None,
        job_id: int | None = None,
        set_as_current: bool = True,
        set_as_pass1: bool = False,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.session() as conn:
            cur = conn.execute(
                """
                INSERT INTO asset_revisions(
                    asset_id, parent_rev_id, stage, round_no, seed, rel_path,
                    template_name, params_json, job_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    asset_id,
                    parent_rev_id,
                    stage,
                    round_no,
                    seed,
                    rel_path,
                    template_name,
                    json.dumps(params or {}, ensure_ascii=False),
                    job_id,
                    now,
                ),
            )
            rev_id = int(cur.lastrowid)
            updates = ["updated_at = ?"]
            vals: list[Any] = [now]
            if set_as_current:
                updates.append("current_rev_id = ?")
                vals.append(rev_id)
            if set_as_pass1 or stage in ("pass1", "re_erase"):
                updates.append("pass1_rev_id = ?")
                vals.append(rev_id)
            if stage == "manual_edit":
                updates.append("has_manual_edit = 1")
            if round_no > 0:
                updates.append("round_count = MAX(round_count, ?)")
                vals.append(round_no)
            vals.append(asset_id)
            conn.execute(f"UPDATE assets SET {', '.join(updates)} WHERE id = ?", vals)
            row = conn.execute("SELECT * FROM asset_revisions WHERE id = ?", (rev_id,)).fetchone()
            return self._format_revision(dict(row))

    def add_layer(
        self,
        asset_id: int,
        layer_type: str,
        rel_path: str,
        source: str = "import",
        sha256: str = "",
        mark_manual: bool = False,
    ) -> dict[str, Any]:
        if layer_type not in VALID_LAYER_TYPES:
            raise ValueError(f"Unsupported layer_type: {layer_type}")
        now = utc_now_iso()
        with self.session() as conn:
            max_v = conn.execute(
                "SELECT COALESCE(MAX(version_no), 0) AS mv FROM asset_layers WHERE asset_id = ? AND layer_type = ?",
                (asset_id, layer_type),
            ).fetchone()["mv"]
            conn.execute(
                "UPDATE asset_layers SET is_active = 0 WHERE asset_id = ? AND layer_type = ?",
                (asset_id, layer_type),
            )
            cur = conn.execute(
                """
                INSERT INTO asset_layers(
                    asset_id, layer_type, version_no, source, rel_path, sha256, is_active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (asset_id, layer_type, int(max_v) + 1, source, rel_path, sha256, now),
            )
            layer_id = int(cur.lastrowid)
            if mark_manual or source in ("psd_upload", "png_upload"):
                conn.execute(
                    "UPDATE assets SET has_manual_edit = 1, updated_at = ? WHERE id = ?",
                    (now, asset_id),
                )
            row = conn.execute("SELECT * FROM asset_layers WHERE id = ?", (layer_id,)).fetchone()
            return dict(row)

    def get_active_layers(self, asset_id: int) -> dict[str, dict[str, Any]]:
        with self.session() as conn:
            rows = conn.execute(
                "SELECT * FROM asset_layers WHERE asset_id = ? AND is_active = 1",
                (asset_id,),
            ).fetchall()
            return {r["layer_type"]: dict(r) for r in rows}

    def list_layer_history(self, asset_id: int) -> list[dict[str, Any]]:
        with self.session() as conn:
            rows = conn.execute(
                "SELECT * FROM asset_layers WHERE asset_id = ? ORDER BY layer_type, version_no DESC",
                (asset_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_revisions(self, asset_id: int) -> list[dict[str, Any]]:
        with self.session() as conn:
            rows = conn.execute(
                "SELECT * FROM asset_revisions WHERE asset_id = ? ORDER BY id ASC",
                (asset_id,),
            ).fetchall()
            return [self._format_revision(dict(r)) for r in rows]

    def _format_revision(self, rev: dict[str, Any]) -> dict[str, Any]:
        rev["params"] = json.loads(rev.pop("params_json", "{}") or "{}")
        return rev

    def _format_asset(self, conn: sqlite3.Connection, row: dict[str, Any], include_details: bool = False) -> dict[str, Any]:
        row["is_repair_target"] = bool(row["is_repair_target"])
        row["has_manual_edit"] = bool(row["has_manual_edit"])
        row["extra_meta"] = json.loads(row.pop("extra_meta_json", "{}") or "{}")

        # Attach current_rev & pass1_rev paths for quick rendering
        current_path = row["orig_rel_path"]
        current_stage = "orig"
        if row.get("current_rev_id"):
            cr = conn.execute(
                "SELECT rel_path, stage, round_no, seed FROM asset_revisions WHERE id = ?",
                (row["current_rev_id"],),
            ).fetchone()
            if cr:
                current_path = cr["rel_path"]
                current_stage = cr["stage"]
        row["current_rel_path"] = current_path
        row["current_stage"] = current_stage

        pass1_path = None
        if row.get("pass1_rev_id"):
            p1 = conn.execute(
                "SELECT rel_path FROM asset_revisions WHERE id = ?",
                (row["pass1_rev_id"],),
            ).fetchone()
            if p1:
                pass1_path = p1["rel_path"]
        row["pass1_rel_path"] = pass1_path

        if include_details:
            revs = conn.execute(
                "SELECT * FROM asset_revisions WHERE asset_id = ? ORDER BY id ASC",
                (row["id"],),
            ).fetchall()
            row["revisions"] = [self._format_revision(dict(r)) for r in revs]
            layers = conn.execute(
                "SELECT * FROM asset_layers WHERE asset_id = ? AND is_active = 1",
                (row["id"],),
            ).fetchall()
            row["active_layers"] = {l["layer_type"]: dict(l) for l in layers}
            layer_hist = conn.execute(
                "SELECT * FROM asset_layers WHERE asset_id = ? ORDER BY id DESC",
                (row["id"],),
            ).fetchall()
            row["layer_history"] = [dict(l) for l in layer_hist]
        return row

    def get_asset(self, asset_id: int, include_details: bool = True) -> dict[str, Any] | None:
        with self.session() as conn:
            row = conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
            if not row:
                return None
            return self._format_asset(conn, dict(row), include_details=include_details)

    def list_assets(
        self,
        project_id: int,
        status: str | None = None,
        repair_only: bool | None = None,
        facing: str | None = None,
        framing: str | None = None,
        camera_angle: str | None = None,
        min_round: int | None = None,
        has_manual_edit: bool | None = None,
        search: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> dict[str, Any]:
        clauses = ["project_id = ?"]
        params: list[Any] = [project_id]

        if status and status != "all":
            clauses.append("status = ?")
            params.append(status)
        if repair_only is True:
            clauses.append("is_repair_target = 1")
        elif repair_only is False:
            clauses.append("is_repair_target = 0")
        if facing and facing != "all":
            clauses.append("facing = ?")
            params.append(facing)
        if framing and framing != "all":
            clauses.append("framing = ?")
            params.append(framing)
        if camera_angle and camera_angle != "all":
            clauses.append("camera_angle = ?")
            params.append(camera_angle)
        if min_round is not None:
            clauses.append("round_count >= ?")
            params.append(min_round)
        if has_manual_edit is not None:
            clauses.append("has_manual_edit = ?")
            params.append(1 if has_manual_edit else 0)
        if search:
            like = f"%{search.strip()}%"
            clauses.append("(orig_file_name LIKE ? OR note LIKE ? OR CAST(id AS TEXT) = ?)")
            params.extend([like, like, search.strip()])

        where_sql = " AND ".join(clauses)
        with self.session() as conn:
            total = conn.execute(f"SELECT COUNT(*) AS cnt FROM assets WHERE {where_sql}", params).fetchone()["cnt"]
            rows = conn.execute(
                f"SELECT * FROM assets WHERE {where_sql} ORDER BY id ASC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
            items = [self._format_asset(conn, dict(r), include_details=False) for r in rows]

            # Filter facet values for UI dropdowns
            facets: dict[str, list[str]] = {}
            for col in ("facing", "framing", "camera_angle", "audit_bucket"):
                frows = conn.execute(
                    f"SELECT DISTINCT {col} FROM assets WHERE project_id = ? ORDER BY {col}",
                    (project_id,),
                ).fetchall()
                facets[col] = [str(fr[col]) for fr in frows if fr[col]]

        return {"total": int(total), "items": items, "facets": facets}

    def update_asset(
        self,
        asset_id: int,
        status: str | None = None,
        current_rev_id: int | None = None,
        pass1_rev_id: int | None = None,
        note: str | None = None,
        facing: str | None = None,
        framing: str | None = None,
        camera_angle: str | None = None,
    ) -> dict[str, Any] | None:
        updates = ["updated_at = ?"]
        vals: list[Any] = [utc_now_iso()]

        if status is not None:
            if status not in VALID_STATUSES:
                raise ValueError(f"Invalid status: {status}")
            updates.append("status = ?")
            vals.append(status)
        if current_rev_id is not None:
            updates.append("current_rev_id = ?")
            vals.append(current_rev_id)
        if pass1_rev_id is not None:
            updates.append("pass1_rev_id = ?")
            vals.append(pass1_rev_id)
        if note is not None:
            updates.append("note = ?")
            vals.append(note)
        if facing is not None:
            updates.append("facing = ?")
            vals.append(facing)
        if framing is not None:
            updates.append("framing = ?")
            vals.append(framing)
        if camera_angle is not None:
            updates.append("camera_angle = ?")
            vals.append(camera_angle)

        vals.append(asset_id)
        with self.session() as conn:
            conn.execute(f"UPDATE assets SET {', '.join(updates)} WHERE id = ?", vals)
        return self.get_asset(asset_id, include_details=True)

    # --- Jobs ---

    def create_job(
        self,
        project_id: int,
        job_type: str,
        template_name: str = "",
        params: dict[str, Any] | None = None,
        total: int = 0,
        log_rel_path: str = "",
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.session() as conn:
            cur = conn.execute(
                """
                INSERT INTO jobs(project_id, job_type, template_name, params_json, status, progress, total, message, log_rel_path, created_at)
                VALUES (?, ?, ?, ?, 'queued', 0, ?, '', ?, ?)
                """,
                (project_id, job_type, template_name, json.dumps(params or {}, ensure_ascii=False), total, log_rel_path, now),
            )
            jid = int(cur.lastrowid)
        return self.get_job(jid)

    def update_job(
        self,
        job_id: int,
        status: str | None = None,
        progress: int | None = None,
        total: int | None = None,
        message: str | None = None,
        finished: bool = False,
    ) -> dict[str, Any] | None:
        updates = []
        vals: list[Any] = []
        if status is not None:
            updates.append("status = ?")
            vals.append(status)
        if progress is not None:
            updates.append("progress = ?")
            vals.append(progress)
        if total is not None:
            updates.append("total = ?")
            vals.append(total)
        if message is not None:
            updates.append("message = ?")
            vals.append(message)
        if finished:
            updates.append("finished_at = ?")
            vals.append(utc_now_iso())
        if not updates:
            return self.get_job(job_id)
        vals.append(job_id)
        with self.session() as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(updates)} WHERE id = ?", vals)
        return self.get_job(job_id)

    def get_job(self, job_id: int) -> dict[str, Any] | None:
        with self.session() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["params"] = json.loads(d.pop("params_json", "{}") or "{}")
            return d

    def list_jobs(self, project_id: int, limit: int = 30) -> list[dict[str, Any]]:
        with self.session() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE project_id = ? ORDER BY id DESC LIMIT ?",
                (project_id, limit),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["params"] = json.loads(d.pop("params_json", "{}") or "{}")
                out.append(d)
            return out

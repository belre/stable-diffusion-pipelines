"""FastAPI application for Inspector WebUI (cross-platform local / remote server)."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from .comfy_runner import (
    DEFAULT_TEMPLATES_DIR,
    ComfyJobManager,
    check_comfy_models,
    list_templates,
)
from .db import InspectorDB, to_posix_rel
from .exporter import export_project_to_dir, export_project_zip_bytes
from .importer import import_snapshot, import_snapshot_from_zip
from .prep_runner import PrepJobManager, discover_default_yolo_weights
from .psd_io import (
    PSD_LAYER_SPEC,
    build_asset_psd,
    build_bulk_psd_zip,
    build_bulk_psd_zip_to_file,
    collect_bulk_psd_targets,
    import_asset_psd,
    parse_psd_filename,
    save_single_layer_png,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ImportProjectRequest(BaseModel):
    project_name: str = ""
    base_character: str = ""
    source_dir: str = ""
    confirmed_csv: str = ""
    prep_csv: str = ""
    batch_csv: str = ""
    adopted_csv: str = ""


class UpdateAssetRequest(BaseModel):
    task_key: str | None = None
    status: str | None = None
    current_rev_id: int | None = None
    pass1_rev_id: int | None = None
    note: str | None = None
    facing: str | None = None
    framing: str | None = None
    camera_angle: str | None = None


class DeleteRevisionsRequest(BaseModel):
    revision_ids: list[int]
    task_key: str | None = None


class CreateTaskRequest(BaseModel):
    task_key: str
    label: str = ""
    erase_template: str = "braid_re_erase"
    add_template: str = "braid_re_add"
    config: dict[str, Any] = Field(default_factory=dict)
    initial_status_mode: str = "pending_all"


class UpdateTaskRequest(BaseModel):
    label: str | None = None
    erase_template: str | None = None
    add_template: str | None = None
    config: dict[str, Any] | None = None


class ComfyConfigRequest(BaseModel):
    comfy_url: str
    auth_token: str = ""


class RunJobRequest(BaseModel):
    project_id: int
    task_key: str | None = None
    template_name: str
    asset_ids: list[int] | None = None
    target_status: str | None = None
    comfy_url: str | None = None
    auth_token: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class RunPrepJobRequest(BaseModel):
    project_id: int
    task_key: str | None = None
    target_statuses: list[str] | None = None
    asset_ids: list[int] | None = None
    overwrite: bool = False
    params: dict[str, Any] = Field(default_factory=dict)


class ExportRequest(BaseModel):
    task_key: str | None = None
    output_dir: str = ""
    include_auto_adopted: bool = True
    include_adopted: bool = True
    include_framing: bool = True
    include_camera_angle: bool = False


def create_app(
    workspace_dir: Path | str | None = None,
    comfy_url: str | None = None,
    templates_dir: Path | str | None = None,
    prep_manager: PrepJobManager | None = None,
) -> FastAPI:
    ws = Path(workspace_dir or os.environ.get("INSPECTOR_WORKSPACE", "./inspector_workspace")).resolve()
    tdir = Path(templates_dir).resolve() if templates_dir else DEFAULT_TEMPLATES_DIR
    default_comfy = comfy_url or os.environ.get("INSPECTOR_COMFY_URL", "http://127.0.0.1:8188")

    db = InspectorDB(ws)
    if not db.get_setting("comfy_url"):
        db.set_setting("comfy_url", default_comfy)
    if os.environ.get("INSPECTOR_COMFY_TOKEN") and not db.get_setting("comfy_auth_token"):
        db.set_setting("comfy_auth_token", os.environ["INSPECTOR_COMFY_TOKEN"])

    thumb_cache_dir = ws / ".thumb_cache"
    thumb_cache_dir.mkdir(parents=True, exist_ok=True)
    job_manager = ComfyJobManager(db=db, templates_dir=tdir)
    pm = prep_manager or PrepJobManager(db=db)

    app = FastAPI(title="Inspector WebUI", version="0.1.0")
    app.state.db = db
    app.state.job_manager = job_manager
    app.state.prep_manager = pm
    app.state.templates_dir = tdir

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            return HTMLResponse("<h1>Inspector WebUI</h1><p>Frontend assets not found.</p>")
        return HTMLResponse(index_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "workspace_dir": str(ws),
            "comfy_url": db.get_setting("comfy_url", default_comfy),
        }

    # --- Projects, Tasks & Import ---

    @app.get("/api/projects")
    def api_list_projects() -> dict[str, Any]:
        return {"projects": db.list_projects()}

    @app.get("/api/projects/suggest-name")
    def api_suggest_name(base_character: str = Query("maniol-elvish")) -> dict[str, str]:
        name, rev = db.suggest_next_project_name(base_character)
        return {"suggested_name": name, "revision_label": rev}

    @app.post("/api/projects/import")
    def api_import_project(req: ImportProjectRequest) -> dict[str, Any]:
        try:
            return import_snapshot(
                db=db,
                project_name=req.project_name,
                base_character=req.base_character,
                source_dir=req.source_dir or None,
                confirmed_csv=req.confirmed_csv or None,
                prep_csv=req.prep_csv or None,
                batch_csv=req.batch_csv or None,
                adopted_csv=req.adopted_csv or None,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/import-zip")
    async def api_import_project_zip(
        file: UploadFile = File(...),
        project_name: str = Form(""),
        base_character: str = Form(""),
    ) -> dict[str, Any]:
        try:
            raw = await file.read()
            with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tf:
                tf.write(raw)
                tmp_zip = Path(tf.name)
            try:
                return import_snapshot_from_zip(
                    db=db,
                    zip_path=tmp_zip,
                    project_name=project_name,
                    base_character=base_character,
                )
            finally:
                tmp_zip.unlink(missing_ok=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}")
    def api_get_project(project_id: int, task_key: str | None = Query(None)) -> dict[str, Any]:
        proj = db.get_project(project_id, task_key=task_key)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        return proj

    @app.get("/api/projects/{project_id}/tasks")
    def api_list_tasks(project_id: int) -> dict[str, Any]:
        if not db.get_project(project_id):
            raise HTTPException(status_code=404, detail="Project not found")
        return {"tasks": db.list_tasks(project_id)}

    @app.post("/api/projects/{project_id}/tasks")
    def api_create_task(project_id: int, req: CreateTaskRequest) -> dict[str, Any]:
        if not db.get_project(project_id):
            raise HTTPException(status_code=404, detail="Project not found")
        try:
            return db.create_task(
                project_id=project_id,
                task_key=req.task_key,
                label=req.label,
                erase_template=req.erase_template,
                add_template=req.add_template,
                config=req.config,
                initial_status_mode=req.initial_status_mode,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/projects/{project_id}/tasks/{task_key}")
    def api_update_task(project_id: int, task_key: str, req: UpdateTaskRequest) -> dict[str, Any]:
        updated = db.update_task(
            project_id=project_id,
            task_key=task_key,
            label=req.label,
            erase_template=req.erase_template,
            add_template=req.add_template,
            config=req.config,
        )
        if not updated:
            raise HTTPException(status_code=404, detail="Task not found")
        return updated

    # --- Assets & Revisions ---

    @app.get("/api/projects/{project_id}/assets")
    def api_list_assets(
        project_id: int,
        task_key: str | None = Query(None),
        status: str | None = Query(None),
        repair_only: bool | None = Query(None),
        facing: str | None = Query(None),
        framing: str | None = Query(None),
        camera_angle: str | None = Query(None),
        min_round: int | None = Query(None),
        has_manual_edit: bool | None = Query(None),
        search: str | None = Query(None),
        limit: int = Query(120, ge=1, le=2000),
        offset: int = Query(0, ge=0),
    ) -> dict[str, Any]:
        if not db.get_project(project_id):
            raise HTTPException(status_code=404, detail="Project not found")
        return db.list_assets(
            project_id=project_id,
            task_key=task_key,
            status=status,
            repair_only=repair_only,
            facing=facing,
            framing=framing,
            camera_angle=camera_angle,
            min_round=min_round,
            has_manual_edit=has_manual_edit,
            search=search,
            limit=limit,
            offset=offset,
        )

    @app.get("/api/assets/{asset_id}")
    def api_get_asset(asset_id: int, task_key: str | None = Query(None)) -> dict[str, Any]:
        asset = db.get_asset(asset_id, include_details=True, task_key=task_key)
        if not asset:
            raise HTTPException(status_code=404, detail="Asset not found")
        return asset

    @app.patch("/api/assets/{asset_id}")
    def api_update_asset(asset_id: int, req: UpdateAssetRequest) -> dict[str, Any]:
        try:
            updated = db.update_asset(
                asset_id=asset_id,
                task_key=req.task_key,
                status=req.status,
                current_rev_id=req.current_rev_id,
                pass1_rev_id=req.pass1_rev_id,
                note=req.note,
                facing=req.facing,
                framing=req.framing,
                camera_angle=req.camera_angle,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not updated:
            raise HTTPException(status_code=404, detail="Asset not found")
        return updated

    @app.post("/api/assets/{asset_id}/revisions/delete")
    def api_delete_revisions(asset_id: int, req: DeleteRevisionsRequest) -> dict[str, Any]:
        try:
            return db.delete_revisions(
                asset_id=asset_id,
                revision_ids=req.revision_ids,
                task_key=req.task_key,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- PSD Round-Trip & Single PNG Fallback ---

    @app.get("/api/psd-help")
    def api_psd_help() -> dict[str, Any]:
        return {
            "layers": [
                {"name": name, "kind": kind, "default_visible": vis, "description": desc}
                for name, kind, vis, desc in PSD_LAYER_SPEC
            ]
        }

    @app.get("/api/assets/{asset_id}/psd")
    def api_download_psd(asset_id: int, task_key: str | None = Query(None)) -> Response:
        try:
            psd_bytes, filename = build_asset_psd(db, asset_id, task_key=task_key)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(
            content=psd_bytes,
            media_type="image/vnd.adobe.photoshop",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.post("/api/assets/{asset_id}/psd")
    async def api_upload_psd(
        asset_id: int,
        file: UploadFile = File(...),
        task_key: str | None = Query(None),
    ) -> dict[str, Any]:
        try:
            data = await file.read()
            return import_asset_psd(db, asset_id, data, task_key=task_key)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"PSD 解析エラー: {exc}") from exc

    @app.post("/api/assets/{asset_id}/layers/{layer_type}")
    async def api_upload_single_layer(
        asset_id: int,
        layer_type: str,
        file: UploadFile = File(...),
        task_key: str | None = Query(None),
    ) -> dict[str, Any]:
        try:
            data = await file.read()
            return save_single_layer_png(db, asset_id, layer_type, data, task_key=task_key)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/psd-bulk-zip-job")
    def api_start_psd_bulk_zip_job(
        project_id: int,
        task_key: str | None = Query(None),
        statuses: str = Query("re_erase,re_add"),
    ) -> dict[str, Any]:
        import threading
        from datetime import datetime, timezone

        st_list = [s.strip() for s in statuses.split(",") if s.strip()]
        try:
            proj, tk, target_statuses, target_assets = collect_bulk_psd_targets(
                db=db,
                project_id=project_id,
                task_key=task_key,
                statuses=st_list,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not target_assets:
            raise HTTPException(
                status_code=400,
                detail=f"対象ステータス ({', '.join(target_statuses)}) に該当するアセットが 0 件です",
            )

        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        st_tag = "_".join(target_statuses)
        zip_name = f"{proj['slug']}_{tk}_{st_tag}_psds_{ts}.zip"
        out_zip = db.resolve_path(proj["storage_rel_dir"]) / "exports" / zip_name
        out_zip.parent.mkdir(parents=True, exist_ok=True)
        zip_rel = to_posix_rel(out_zip, db.workspace_dir)

        job = db.create_job(
            project_id=project_id,
            job_type="psd_bulk_zip",
            template_name="psd_bulk_zip",
            params={
                "statuses": target_statuses,
                "download_rel_path": zip_rel,
                "download_name": zip_name,
            },
            total=len(target_assets),
            task_key=tk,
        )

        def _worker() -> None:
            db.update_job(job["id"], status="running", message=f"PSD ZIP 生成中 (0/{len(target_assets)})")
            try:
                def _cb(done: int, total: int, fname: str) -> None:
                    db.update_job(job["id"], progress=done, message=f"生成中: {fname} ({done}/{total})")

                count = build_bulk_psd_zip_to_file(
                    db=db,
                    project_id=project_id,
                    out_zip_path=out_zip,
                    task_key=tk,
                    statuses=target_statuses,
                    on_progress=_cb,
                )
                size_mb = out_zip.stat().st_size / (1024 * 1024)
                db.update_job(
                    job["id"],
                    status="completed",
                    progress=count,
                    message=f"ZIP 準備完了 ({count} 枚 / {size_mb:.1f} MB)",
                    finished=True,
                )
            except Exception as exc:
                db.update_job(job["id"], status="failed", message=str(exc), finished=True)

        threading.Thread(target=_worker, daemon=True, name=f"psd-zip-{job['id']}").start()
        return job

    @app.get("/api/jobs/{job_id}/download")
    def api_download_job_artifact(job_id: int) -> FileResponse:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        rel = job.get("params", {}).get("download_rel_path")
        dname = job.get("params", {}).get("download_name") or "download.zip"
        if not rel:
            raise HTTPException(status_code=404, detail="No downloadable artifact for this job")
        target = db.resolve_path(rel)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Artifact file not ready or missing")
        return FileResponse(target, media_type="application/zip", filename=dname)

    @app.get("/api/projects/{project_id}/psd-bulk.zip")
    def api_download_psd_bulk_zip(
        project_id: int,
        task_key: str | None = Query(None),
        statuses: str = Query("re_erase,re_add"),
    ) -> Response:
        st_list = [s.strip() for s in statuses.split(",") if s.strip()]
        try:
            zbytes, filename, count = build_bulk_psd_zip(
                db=db,
                project_id=project_id,
                task_key=task_key,
                statuses=st_list,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return Response(
            content=zbytes,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-PSD-Count": str(count),
            },
        )

    @app.post("/api/projects/{project_id}/psd-bulk")
    async def api_upload_psd_bulk(
        project_id: int,
        files: list[UploadFile] = File(...),
        task_key: str | None = Query(None),
    ) -> dict[str, Any]:
        if not db.get_project(project_id):
            raise HTTPException(status_code=404, detail="Project not found")
        default_tk = task_key or db.get_default_task_key(project_id)
        # Fallback index by orig_file_name stem in case user renamed away _asset<id>
        all_assets = db.list_assets(project_id=project_id, task_key=default_tk, limit=100000)["items"]
        stem_to_id = {Path(a["orig_file_name"]).stem.lower(): a["id"] for a in all_assets}
        valid_ids = {a["id"] for a in all_assets}

        results: list[dict[str, Any]] = []
        updated_count = 0
        unchanged_count = 0
        error_count = 0

        for uf in files:
            fname = uf.filename or "unknown.psd"
            aid, parsed_tk = parse_psd_filename(fname)
            tk = parsed_tk or default_tk
            if aid is None:
                stem = Path(fname).stem.lower()
                aid = stem_to_id.get(stem)
            if aid is None or aid not in valid_ids:
                error_count += 1
                results.append(
                    {
                        "file_name": fname,
                        "asset_id": aid,
                        "task_key": tk,
                        "status": "error",
                        "updated_layers": [],
                        "message": "ファイル名から対象アセットを特定できませんでした（*_asset<ID>_<task>_work.psd 形式を確認してください）",
                    }
                )
                continue

            try:
                raw = await uf.read()
                res = import_asset_psd(db, aid, raw, task_key=tk)
                upd_names = [f"{l['layer_type']}(v{l['version_no']})" for l in res.get("updated_layers", [])]
                if res.get("manual_revision"):
                    upd_names.append(f"manual_edit(rev#{res['manual_revision']['id']})")
                if upd_names:
                    updated_count += 1
                    st = "updated"
                    msg = ", ".join(upd_names)
                else:
                    unchanged_count += 1
                    st = "unchanged"
                    msg = "変更のあるレイヤーなし"
                results.append(
                    {
                        "file_name": fname,
                        "asset_id": aid,
                        "task_key": tk,
                        "status": st,
                        "updated_layers": upd_names,
                        "message": msg,
                    }
                )
            except Exception as exc:
                error_count += 1
                results.append(
                    {
                        "file_name": fname,
                        "asset_id": aid,
                        "task_key": tk,
                        "status": "error",
                        "updated_layers": [],
                        "message": str(exc),
                    }
                )

        return {
            "total": len(files),
            "updated": updated_count,
            "unchanged": unchanged_count,
            "errors": error_count,
            "results": results,
        }

    # --- ComfyUI Templates, Config, Models, Jobs ---

    @app.get("/api/templates")
    def api_list_templates() -> dict[str, Any]:
        return {"templates": list_templates(tdir)}

    @app.get("/api/comfy/config")
    def api_get_comfy_config() -> dict[str, Any]:
        return {
            "comfy_url": db.get_setting("comfy_url", default_comfy),
            "has_auth_token": bool(db.get_setting("comfy_auth_token", "")),
        }

    @app.post("/api/comfy/config")
    def api_set_comfy_config(req: ComfyConfigRequest) -> dict[str, Any]:
        db.set_setting("comfy_url", req.comfy_url.strip())
        if req.auth_token is not None:
            db.set_setting("comfy_auth_token", req.auth_token.strip())
        return api_get_comfy_config()

    @app.get("/api/comfy/models")
    def api_comfy_models(comfy_url: str | None = Query(None)) -> dict[str, Any]:
        url = (comfy_url or db.get_setting("comfy_url", default_comfy)).strip()
        token = db.get_setting("comfy_auth_token", "")
        return check_comfy_models(url, auth_token=token)

    @app.post("/api/jobs")
    def api_submit_job(req: RunJobRequest) -> dict[str, Any]:
        url = (req.comfy_url or db.get_setting("comfy_url", default_comfy)).strip()
        token = req.auth_token if req.auth_token is not None else db.get_setting("comfy_auth_token", "")
        try:
            return job_manager.submit_batch(
                project_id=req.project_id,
                template_name=req.template_name,
                comfy_url=url,
                params=req.params,
                asset_ids=req.asset_ids,
                target_status=req.target_status,
                auth_token=token,
                task_key=req.task_key,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/prep/defaults")
    def api_prep_defaults() -> dict[str, Any]:
        return {
            "erase_yolo_weights": db.get_setting("prep_erase_yolo_weights", "") or discover_default_yolo_weights(),
            "side": db.get_setting("prep_side", "right"),
        }

    @app.post("/api/jobs/prep")
    def api_submit_prep_job(req: RunPrepJobRequest) -> dict[str, Any]:
        if not db.get_project(req.project_id):
            raise HTTPException(status_code=404, detail="Project not found")
        if req.params.get("erase_yolo_weights") is not None:
            db.set_setting("prep_erase_yolo_weights", str(req.params.get("erase_yolo_weights", "")).strip())
        if req.params.get("side"):
            db.set_setting("prep_side", str(req.params.get("side")))
        try:
            return pm.submit_prep_job(
                project_id=req.project_id,
                task_key=req.task_key,
                target_statuses=req.target_statuses,
                asset_ids=req.asset_ids,
                overwrite=req.overwrite,
                params=req.params,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/jobs")
    def api_list_jobs(project_id: int) -> dict[str, Any]:
        return {"jobs": db.list_jobs(project_id)}

    @app.get("/api/jobs/{job_id}")
    def api_get_job(job_id: int) -> dict[str, Any]:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        log_tail = ""
        if job.get("log_rel_path"):
            lp = db.resolve_path(job["log_rel_path"])
            if lp.is_file():
                lines = lp.read_text(encoding="utf-8", errors="replace").splitlines()
                log_tail = "\n".join(lines[-40:])
        job["log_tail"] = log_tail
        return job

    # --- Export ---

    @app.post("/api/projects/{project_id}/export")
    def api_export_dir(project_id: int, req: ExportRequest) -> dict[str, Any]:
        try:
            return export_project_to_dir(
                db=db,
                project_id=project_id,
                output_dir=req.output_dir or None,
                task_key=req.task_key,
                include_auto_adopted=req.include_auto_adopted,
                include_adopted=req.include_adopted,
                include_framing=req.include_framing,
                include_camera_angle=req.include_camera_angle,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/export.zip")
    def api_export_zip(
        project_id: int,
        task_key: str | None = Query(None),
        include_auto_adopted: bool = Query(True),
        include_adopted: bool = Query(True),
        include_framing: bool = Query(True),
        include_camera_angle: bool = Query(False),
    ) -> Response:
        try:
            zbytes, filename = export_project_zip_bytes(
                db=db,
                project_id=project_id,
                task_key=task_key,
                include_auto_adopted=include_auto_adopted,
                include_adopted=include_adopted,
                include_framing=include_framing,
                include_camera_angle=include_camera_angle,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(
            content=zbytes,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    # --- Managed File & Thumbnail Serving ---

    @app.get("/files/{rel_path:path}")
    def serve_file(rel_path: str, thumb: int | None = Query(None, ge=64, le=1200)) -> FileResponse:
        try:
            target = db.resolve_path(rel_path)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not target.is_file():
            raise HTTPException(status_code=404, detail="File not found")

        if thumb:
            stat = target.stat()
            key = hashlib.sha1(f"{rel_path}:{stat.st_mtime_ns}:{thumb}".encode("utf-8")).hexdigest()
            tpath = thumb_cache_dir / f"{key}.jpg"
            if not tpath.is_file():
                with Image.open(target) as im:
                    rgb = im.convert("RGB")
                    rgb.thumbnail((thumb, thumb), Image.Resampling.LANCZOS)
                    rgb.save(tpath, format="JPEG", quality=86)
            return FileResponse(tpath, media_type="image/jpeg")

        return FileResponse(target)

    return app

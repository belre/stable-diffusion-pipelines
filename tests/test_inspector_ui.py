"""End-to-end automated tests for Inspector WebUI Phase 1 (MVP)."""

from __future__ import annotations

import io
import json
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from psd_tools import PSDImage

from inspector_ui.app import create_app
from inspector_ui.psd_io import write_multilayer_psd


def _make_solid_png(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (128, 128)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def _make_mask_png(path: Path, box: tuple[int, int, int, int], size: tuple[int, int] = (128, 128)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0]), dtype=np.uint8)
    x0, y0, x1, y1 = box
    arr[y0:y1, x0:x1] = 255
    Image.fromarray(arr, mode="L").save(path)
    return path


def _create_sample_dataset(root: Path) -> Path:
    """Create a realistic sample dataset with both_ok, hidden_arm_ok, and repair targets."""
    img_ok1 = _make_solid_png(root / "imgs" / "front" / "cowboy_shot" / "ok_01.png", (40, 120, 200))
    img_ok2 = _make_solid_png(root / "imgs" / "side_left" / "upper_body" / "ok_02.png", (60, 140, 180))
    img_rep = _make_solid_png(root / "imgs" / "side_right" / "cowboy_shot" / "rep_01.png", (180, 90, 70))

    erase_m = _make_mask_png(root / "prep" / "rep_01_erase_mask.png", (20, 20, 50, 50))
    erase_g = _make_solid_png(root / "prep" / "rep_01_erase_guided.png", (170, 95, 75))
    add_m = _make_mask_png(root / "prep" / "rep_01_add_mask.png", (70, 30, 100, 90))
    add_g = _make_solid_png(root / "prep" / "rep_01_add_guided.png", (210, 60, 60))

    p1_img = _make_solid_png(root / "batch" / "rep_01_p1.png", (175, 92, 72))
    p2_img = _make_solid_png(root / "batch" / "rep_01_p2.png", (190, 80, 75))

    pd.DataFrame(
        [
            {
                "file_name": "ok_01.png",
                "file_path": str(img_ok1),
                "confirmed_bucket": "both_ok",
                "facing": "front",
                "framing": "cowboy_shot",
                "camera_angle": "eye_level",
                "head_scale": 0.22,
            },
            {
                "file_name": "ok_02.png",
                "file_path": str(img_ok2),
                "confirmed_bucket": "hidden_arm_ok",
                "facing": "side_left",
                "framing": "upper_body",
                "camera_angle": "from_above",
                "head_scale": 0.35,
            },
            {
                "file_name": "rep_01.png",
                "file_path": str(img_rep),
                "confirmed_bucket": "fix_braid_only",
                "facing": "side_right",
                "framing": "cowboy_shot",
                "camera_angle": "eye_level",
                "head_scale": 0.28,
            },
        ]
    ).to_csv(root / "confirmed_merged_all.csv", index=False)

    pd.DataFrame(
        [
            {
                "file_name": "rep_01.png",
                "file_path": str(img_rep),
                "orientation": "side_right",
                "erase_mask_path": str(erase_m),
                "erase_guided_path": str(erase_g),
                "mask_path": str(add_m),
                "guided_path": str(add_g),
                "status": "ok",
            }
        ]
    ).to_csv(root / "braid_inpaint_prep.csv", index=False)

    pd.DataFrame(
        [
            {
                "file_name": "rep_01.png",
                "orientation": "side_right",
                "seed": 123456789,
                "orig_path": str(img_rep),
                "pass1_path": str(p1_img),
                "final_path": str(p2_img),
            }
        ]
    ).to_csv(root / "comfy_batch_results.csv", index=False)

    return root


class _MockComfyState:
    def __init__(self) -> None:
        self.received_prompts: list[dict] = []
        self.uploaded_images: dict[str, bytes] = {}
        self.counter = 0


def _start_mock_comfy_server() -> tuple[ThreadingHTTPServer, str, _MockComfyState]:
    state = _MockComfyState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/object_info/CheckpointLoaderSimple":
                body = json.dumps(
                    {"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["anikawaxl_v4.safetensors", "alt_ckpt.safetensors"]]}}}}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/object_info/LoraLoader":
                body = json.dumps(
                    {"LoraLoader": {"input": {"required": {"lora_name": [["maniol-elvish-v4.safetensors", "other.safetensors"]]}}}}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path.startswith("/history/"):
                pid = self.path.split("/history/", 1)[1]
                body = json.dumps(
                    {
                        pid: {
                            "status": {"status_str": "success"},
                            "outputs": {"11": {"images": [{"filename": f"{pid}.png", "subfolder": "", "type": "output"}]}},
                        }
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path.startswith("/view?"):
                buf = io.BytesIO()
                Image.new("RGB", (256, 256), (30, 210, 120)).save(buf, format="PNG")
                raw = buf.getvalue()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.end_headers()
                self.wfile.write(raw)
                return

            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            if self.path == "/upload/image":
                state.counter += 1
                name = f"uploaded_{state.counter}.png"
                state.uploaded_images[name] = raw
                body = json.dumps({"name": name}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/prompt":
                payload = json.loads(raw.decode("utf-8"))
                state.received_prompts.append(payload["prompt"])
                state.counter += 1
                body = json.dumps({"prompt_id": f"mock_{state.counter}"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", state


def test_multilayer_psd_roundtrip_writer_and_reader():
    """Pure Python PSD writer output must be readable by psd-tools with exact layer fidelity."""
    img_a = Image.new("RGBA", (64, 64), (12, 34, 56, 255))
    arr_b = np.zeros((64, 64, 4), dtype=np.uint8)
    arr_b[10:30, 15:45] = [255, 255, 255, 255]
    img_b = Image.fromarray(arr_b, mode="RGBA")

    psd_bytes = write_multilayer_psd(
        [("orig", img_a, True), ("add_mask", img_b, False)],
        canvas_size=(64, 64),
    )
    psd = PSDImage.open(io.BytesIO(psd_bytes))
    assert (psd.width, psd.height) == (64, 64)
    names = [layer.name for layer in psd]
    assert names == ["orig", "add_mask"]

    comp_orig = np.array(psd[0].topil().convert("RGB"))
    assert tuple(comp_orig[0, 0]) == (12, 34, 56)

    assert psd[1].visible is False
    comp_mask = np.array(psd[1].topil().convert("RGBA"))
    assert tuple(comp_mask[20, 20]) == (255, 255, 255, 255)
    assert int(comp_mask[0, 0, 3]) == 0


def test_end_to_end_import_psd_comfy_and_export(tmp_path: Path):
    """Test full Phase 1 workflow: import -> filter -> PSD edit -> ComfyUI batch -> export (dir & ZIP)."""
    dataset_dir = _create_sample_dataset(tmp_path / "source_data")
    workspace_dir = tmp_path / "inspector_workspace"
    server, comfy_url, comfy_state = _start_mock_comfy_server()

    try:
        app = create_app(workspace_dir=workspace_dir, comfy_url=comfy_url)
        client = TestClient(app)

        # 1. Suggest snapshot name & import via path
        sug = client.get("/api/projects/suggest-name", params={"base_character": "maniol-elvish"}).json()
        assert sug["suggested_name"] == "maniol-elvish-revision-001"

        imp = client.post(
            "/api/projects/import",
            json={
                "project_name": sug["suggested_name"],
                "base_character": "maniol-elvish",
                "source_dir": str(dataset_dir),
            },
        )
        assert imp.status_code == 200, imp.text
        imp_data = imp.json()
        assert imp_data["imported"] == 3
        proj_id = imp_data["project"]["id"]
        stats = imp_data["project"]["stats"]
        assert stats["total"] == 3
        assert stats["repair_targets"] == 1
        assert stats["by_status"]["auto_adopted"] == 2
        assert stats["by_status"]["pending"] == 1

        # Next suggested name increments cleanly
        sug2 = client.get("/api/projects/suggest-name", params={"base_character": "maniol-elvish"}).json()
        assert sug2["suggested_name"] == "maniol-elvish-revision-002"

        # 2. Repair-only filter returns only rep_01.png; all returns 3
        rep_list = client.get(f"/api/projects/{proj_id}/assets", params={"repair_only": "true"}).json()
        assert rep_list["total"] == 1
        rep_asset = rep_list["items"][0]
        assert rep_asset["orig_file_name"] == "rep_01.png"
        assert "/" in rep_asset["orig_rel_path"] and "\\" not in rep_asset["orig_rel_path"]
        aid = rep_asset["id"]

        # 3. Download PSD -> modify only add_mask -> re-upload PSD
        psd_dl = client.get(f"/api/assets/{aid}/psd")
        assert psd_dl.status_code == 200
        dl_psd = PSDImage.open(io.BytesIO(psd_dl.content))
        assert "add_mask" in [l.name for l in dl_psd]

        # Simulate Photocraft editing add_mask + leaving other layers untouched
        modified_mask = np.zeros((128, 128, 4), dtype=np.uint8)
        modified_mask[10:110, 50:115] = [255, 255, 255, 255]
        new_layers = []
        for layer in dl_psd:
            if layer.name == "add_mask":
                new_layers.append(("add_mask", Image.fromarray(modified_mask, mode="RGBA"), True))
            else:
                comp = layer.composite()
                img = comp if comp is not None else Image.new("RGBA", (128, 128), (0, 0, 0, 0))
                new_layers.append((layer.name, img, bool(layer.visible)))
        edited_psd_bytes = write_multilayer_psd(new_layers, (128, 128))

        psd_up = client.post(
            f"/api/assets/{aid}/psd",
            files={"file": ("edited.psd", edited_psd_bytes, "image/vnd.adobe.photoshop")},
        )
        assert psd_up.status_code == 200, psd_up.text
        up_data = psd_up.json()
        updated_types = [l["layer_type"] for l in up_data["updated_layers"]]
        assert updated_types == ["add_mask"]
        assert up_data["updated_layers"][0]["version_no"] == 2
        assert up_data["updated_layers"][0]["source"] == "psd_upload"
        assert up_data["asset"]["has_manual_edit"] is True

        # 4. Single PNG fallback upload
        png_buf = io.BytesIO()
        Image.new("RGB", (128, 128), (255, 20, 20)).save(png_buf, format="PNG")
        png_res = client.post(
            f"/api/assets/{aid}/layers/add_color_hint",
            files={"file": ("hint.png", png_buf.getvalue(), "image/png")},
        )
        assert png_res.status_code == 200
        assert png_res.json()["layer"]["version_no"] == 2

        # 5. ComfyUI models check & dynamic template batch execution (2 seeds)
        models = client.get("/api/comfy/models").json()
        assert models["connected"] is True
        assert "anikawaxl_v4.safetensors" in models["ckpts"]

        client.patch(f"/api/assets/{aid}", json={"status": "re_add"})
        job_res = client.post(
            "/api/jobs",
            json={
                "project_id": proj_id,
                "template_name": "braid_re_add",
                "target_status": "re_add",
                "params": {
                    "denoise": 0.72,
                    "lora_strength": 0.85,
                    "num_seeds": 2,
                    "seed": 500001,
                    "extra_positive": "sharp red tie",
                },
            },
        )
        assert job_res.status_code == 200, job_res.text
        job_id = job_res.json()["id"]

        # Wait for async job completion
        for _ in range(50):
            jstat = client.get(f"/api/jobs/{job_id}").json()
            if jstat["status"] in ("completed", "completed_with_errors", "failed"):
                break
            time.sleep(0.1)
        assert jstat["status"] == "completed", jstat
        assert jstat["progress"] == 2
        assert len(comfy_state.received_prompts) == 2

        # Verify dynamic parameter injection into ComfyUI JSON
        p0 = comfy_state.received_prompts[0]
        assert pytest.approx(p0["8"]["inputs"]["denoise"]) == 0.72
        assert pytest.approx(p0["20"]["inputs"]["strength_model"]) == 0.85
        assert "sharp red tie" in p0["4"]["inputs"]["text"]

        # Asset should return to 'pending' for review and have new revisions
        detail = client.get(f"/api/assets/{aid}").json()
        assert detail["status"] == "pending"
        re_add_revs = [r for r in detail["revisions"] if r["stage"] == "re_add"]
        assert len(re_add_revs) == 2

        # 6. Adopt the repaired asset and export (auto_adopted + adopt merged)
        client.patch(f"/api/assets/{aid}", json={"status": "adopt", "current_rev_id": re_add_revs[1]["id"]})
        exp_dir = tmp_path / "final_export"
        exp = client.post(
            f"/api/projects/{proj_id}/export",
            json={
                "output_dir": str(exp_dir),
                "include_auto_adopted": True,
                "include_adopted": True,
                "include_framing": True,
                "include_camera_angle": True,
            },
        )
        assert exp.status_code == 200, exp.text
        exp_data = exp.json()
        assert exp_data["exported_count"] == 3
        manifest = pd.read_csv(exp_dir / "video_keyframes_manifest.csv")
        assert len(manifest) == 3
        assert (exp_dir / "front" / "cowboy_shot" / "eye_level" / "ok_01.png").is_file()
        assert (exp_dir / "side_right" / "cowboy_shot" / "eye_level" / "repaired_rep_01.png").is_file()

        # 7. ZIP export download (for remote hosting)
        zres = client.get(f"/api/projects/{proj_id}/export.zip")
        assert zres.status_code == 200
        with zipfile.ZipFile(io.BytesIO(zres.content), "r") as zf:
            names = zf.namelist()
            assert "video_keyframes_manifest.csv" in names
            assert any(n.endswith("repaired_rep_01.png") for n in names)

        # 8. ZIP upload import (for remote hosting)
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w") as zf:
            for p in dataset_dir.rglob("*"):
                if p.is_file():
                    zf.write(p, arcname=p.relative_to(dataset_dir).as_posix())
        zimp = client.post(
            "/api/projects/import-zip",
            data={"project_name": "maniol-elvish-revision-002", "base_character": "maniol-elvish"},
            files={"file": ("snapshot.zip", zip_buf.getvalue(), "application/zip")},
        )
        assert zimp.status_code == 200, zimp.text
        assert zimp.json()["imported"] == 3
    finally:
        server.shutdown()


def test_multi_part_task_switching_and_pagination(tmp_path: Path):
    """Verify independent status/layers per target part (braid -> armband) and list pagination."""
    dataset_dir = _create_sample_dataset(tmp_path / "src_tasks")
    app = create_app(workspace_dir=tmp_path / "ws_tasks")
    client = TestClient(app)

    imp = client.post(
        "/api/projects/import",
        json={"project_name": "maniol-elvish-revision-001", "base_character": "maniol-elvish", "source_dir": str(dataset_dir)},
    ).json()
    proj_id = imp["project"]["id"]

    # Default task is 'braid'
    tasks = client.get(f"/api/projects/{proj_id}/tasks").json()["tasks"]
    assert [t["task_key"] for t in tasks] == ["braid"]

    # Pagination check: limit=2, offset=0 -> 2 items, offset=2 -> 1 item
    p0 = client.get(f"/api/projects/{proj_id}/assets", params={"task_key": "braid", "limit": 2, "offset": 0}).json()
    p1 = client.get(f"/api/projects/{proj_id}/assets", params={"task_key": "braid", "limit": 2, "offset": 2}).json()
    assert p0["total"] == 3 and len(p0["items"]) == 2
    assert p1["total"] == 3 and len(p1["items"]) == 1

    rep_id = [a["id"] for a in p0["items"] + p1["items"] if a["orig_file_name"] == "rep_01.png"][0]
    # Adopt rep_01 in braid task
    client.patch(f"/api/assets/{rep_id}", json={"task_key": "braid", "status": "adopt"})

    # Create second target part task 'armband'
    arm = client.post(
        f"/api/projects/{proj_id}/tasks",
        json={
            "task_key": "armband",
            "label": "armband (腕飾り)",
            "initial_status_mode": "pending_all",
            "config": {"work_size": 768, "context_mult": 2.8, "add_denoise": 0.65},
        },
    )
    assert arm.status_code == 200, arm.text
    assert arm.json()["stats"]["by_status"]["pending"] == 3

    # Update armband task settings
    upd = client.patch(
        f"/api/projects/{proj_id}/tasks/armband",
        json={"config": {"context_mult": 2.5}},
    )
    assert upd.status_code == 200
    assert upd.json()["config"]["context_mult"] == 2.5

    # Verify statuses are independent: braid=adopt, armband=pending, but current_rel_path is shared!
    a_braid = client.get(f"/api/assets/{rep_id}", params={"task_key": "braid"}).json()
    a_arm = client.get(f"/api/assets/{rep_id}", params={"task_key": "armband"}).json()
    assert a_braid["status"] == "adopt"
    assert a_arm["status"] == "pending"
    assert a_arm["current_rel_path"] == a_braid["current_rel_path"]
    # Layers are isolated per task: braid has add_mask, armband starts clean
    assert "add_mask" in a_braid["active_layers"]
    assert "add_mask" not in a_arm["active_layers"]

    # Uploading a mask to armband does not overwrite braid's mask
    mask_buf = io.BytesIO()
    Image.new("L", (128, 128), 255).save(mask_buf, format="PNG")
    up_arm = client.post(
        f"/api/assets/{rep_id}/layers/add_mask",
        params={"task_key": "armband"},
        files={"file": ("arm_mask.png", mask_buf.getvalue(), "image/png")},
    )
    assert up_arm.status_code == 200
    assert up_arm.json()["layer"]["task_key"] == "armband"
    assert up_arm.json()["layer"]["version_no"] == 1

    # PSD download filename includes task_key
    psd_arm = client.get(f"/api/assets/{rep_id}/psd", params={"task_key": "armband"})
    assert psd_arm.status_code == 200
    assert "_armband_work.psd" in psd_arm.headers["content-disposition"]


def test_auto_prep_missing_masks_job(tmp_path: Path):
    """Verify /api/jobs/prep generates missing masks/hints and skips assets that already have all layers."""
    from inspector_ui.db import InspectorDB
    from inspector_ui.prep_runner import PrepJobManager

    # Raw folder import (no prep CSV -> zero masks registered initially)
    raw_dir = tmp_path / "raw_imgs"
    _make_solid_png(raw_dir / "side_right" / "cowboy_shot" / "img_a.png", (100, 110, 120))
    _make_solid_png(raw_dir / "side_right" / "cowboy_shot" / "img_b.png", (130, 140, 150))

    ws = tmp_path / "ws_prep"
    db = InspectorDB(ws)
    calls: list[str] = []

    def fake_prep_fn(items_df: pd.DataFrame, wholebody, output_dir: str, params: dict) -> pd.DataFrame:
        out = Path(output_dir)
        rows = []
        for r in items_df.itertuples(index=False):
            calls.append(str(r.file_name))
            em = _make_mask_png(out / f"{r.file_name}_em.png", (10, 10, 40, 40))
            eg = _make_solid_png(out / f"{r.file_name}_eg.png", (90, 90, 90))
            am = _make_mask_png(out / f"{r.file_name}_am.png", (60, 20, 100, 90))
            ag = _make_solid_png(out / f"{r.file_name}_ag.png", (200, 50, 50))
            rows.append(
                {
                    "file_name": r.file_name,
                    "status": "ok",
                    "erase_mask_path": str(em),
                    "erase_guided_path": str(eg),
                    "mask_path": str(am),
                    "guided_path": str(ag),
                }
            )
        return pd.DataFrame(rows)

    pm = PrepJobManager(db=db, wholebody_factory=lambda dev: object(), prep_fn=fake_prep_fn)
    app = create_app(workspace_dir=ws, prep_manager=pm)
    client = TestClient(app)

    imp = client.post(
        "/api/projects/import",
        json={"project_name": "maniol-elvish-revision-001", "source_dir": str(raw_dir)},
    ).json()
    proj_id = imp["project"]["id"]
    assets = client.get(f"/api/projects/{proj_id}/assets").json()["items"]
    assert len(assets) == 2

    # Tag img_a as re_erase, img_b as re_add
    client.patch(f"/api/assets/{assets[0]['id']}", json={"status": "re_erase"})
    client.patch(f"/api/assets/{assets[1]['id']}", json={"status": "re_add"})

    # Run prep job for re_erase + re_add
    jres = client.post(
        "/api/jobs/prep",
        json={"project_id": proj_id, "target_statuses": ["re_erase", "re_add"], "overwrite": False},
    )
    assert jres.status_code == 200, jres.text
    job_id = jres.json()["id"]

    for _ in range(50):
        jst = client.get(f"/api/jobs/{job_id}").json()
        if jst["status"] in ("completed", "completed_with_errors", "failed"):
            break
        time.sleep(0.05)
    assert jst["status"] == "completed", jst
    assert len(calls) == 2

    # Verify all 4 layers are registered with source=auto_prep
    a0 = client.get(f"/api/assets/{assets[0]['id']}").json()
    assert set(a0["active_layers"].keys()) == {"erase_mask", "erase_color_hint", "add_mask", "add_color_hint"}
    assert a0["active_layers"]["add_mask"]["source"] == "auto_prep"

    # Re-running without overwrite should skip both assets (no additional calls)
    jres2 = client.post(
        "/api/jobs/prep",
        json={"project_id": proj_id, "target_statuses": ["re_erase", "re_add"], "overwrite": False},
    )
    job_id2 = jres2.json()["id"]
    for _ in range(50):
        jst2 = client.get(f"/api/jobs/{job_id2}").json()
        if jst2["status"] in ("completed", "completed_with_errors", "failed"):
            break
        time.sleep(0.05)
    assert jst2["status"] == "completed"
    assert len(calls) == 2


def test_psd_top_ref_layer_and_bulk_upload(tmp_path: Path):
    """Verify top invisible orig_ref_top layer and bulk multi-PSD filename-matched upload."""
    dataset_dir = _create_sample_dataset(tmp_path / "src_bulk_psd")
    app = create_app(workspace_dir=tmp_path / "ws_bulk_psd")
    client = TestClient(app)

    imp = client.post(
        "/api/projects/import",
        json={"project_name": "maniol-elvish-revision-001", "source_dir": str(dataset_dir)},
    ).json()
    proj_id = imp["project"]["id"]
    assets = client.get(f"/api/projects/{proj_id}/assets").json()["items"]
    a1, a2 = assets[0], assets[1]

    # 1. Verify downloaded PSD has orig at bottom (visible) and orig_ref_top at top (invisible)
    dl1 = client.get(f"/api/assets/{a1['id']}/psd")
    assert dl1.status_code == 200
    psd1 = PSDImage.open(io.BytesIO(dl1.content))
    layer_names = [l.name for l in psd1]
    assert layer_names[0] == "orig"
    assert layer_names[-1] == "orig_ref_top"
    assert psd1[0].visible is True
    assert psd1[-1].visible is False
    assert np.array_equal(
        np.array(psd1[0].topil().convert("RGB")),
        np.array(psd1[-1].topil().convert("RGB")),
    )

    # 2. Edit a1's erase_mask (and even toggle orig_ref_top visible=True — must still be ignored!)
    mod_mask = np.zeros((128, 128, 4), dtype=np.uint8)
    mod_mask[5:45, 5:45] = [255, 255, 255, 255]
    layers1 = []
    for l in psd1:
        if l.name == "erase_mask":
            layers1.append(("erase_mask", Image.fromarray(mod_mask, mode="RGBA"), True))
        elif l.name == "orig_ref_top":
            layers1.append(("orig_ref_top", l.topil(), True))
        else:
            layers1.append((l.name, l.topil() or Image.new("RGBA", (128, 128), (0, 0, 0, 0)), bool(l.visible)))
    edited_psd1 = write_multilayer_psd(layers1, (128, 128))

    # Leave a2 unchanged
    dl2 = client.get(f"/api/assets/{a2['id']}/psd")
    assert dl2.status_code == 200

    # 3. Bulk upload: 1 edited + 1 unchanged + 1 unknown filename
    fname1 = f"{Path(a1['orig_file_name']).stem}_asset{a1['id']}_braid_work.psd"
    fname2 = f"{Path(a2['orig_file_name']).stem}_asset{a2['id']}_braid_work.psd"
    bulk = client.post(
        f"/api/projects/{proj_id}/psd-bulk",
        files=[
            ("files", (fname1, edited_psd1, "image/vnd.adobe.photoshop")),
            ("files", (fname2, dl2.content, "image/vnd.adobe.photoshop")),
            ("files", ("unknown_random.psd", dl2.content, "image/vnd.adobe.photoshop")),
        ],
    )
    assert bulk.status_code == 200, bulk.text
    data = bulk.json()
    assert data["total"] == 3
    assert data["updated"] == 1
    assert data["unchanged"] == 1
    assert data["errors"] == 1

    # Verify a1 now has erase_mask updated and orig_ref_top did NOT create any unwanted layer/revision
    a1_after = client.get(f"/api/assets/{a1['id']}").json()
    assert "erase_mask" in a1_after["active_layers"]
    assert a1_after["active_layers"]["erase_mask"]["source"] == "psd_upload"
    assert all(r["stage"] != "manual_edit" for r in a1_after["revisions"])

    # 4. Bulk PSD ZIP download for re_erase + re_add
    client.patch(f"/api/assets/{a1['id']}", json={"status": "re_erase"})
    client.patch(f"/api/assets/{a2['id']}", json={"status": "re_add"})
    zdl = client.get(f"/api/projects/{proj_id}/psd-bulk.zip", params={"statuses": "re_erase,re_add"})
    assert zdl.status_code == 200, zdl.text
    assert zdl.headers.get("x-psd-count") == "2"
    with zipfile.ZipFile(io.BytesIO(zdl.content), "r") as zf:
        znames = zf.namelist()
        assert len(znames) == 2
        assert fname1 in znames and fname2 in znames
        psd_check = PSDImage.open(io.BytesIO(zf.read(fname1)))
        assert psd_check[-1].name == "orig_ref_top"

    # 5. Async disk-backed bulk PSD ZIP job + streaming FileResponse download
    zjob = client.post(f"/api/projects/{proj_id}/psd-bulk-zip-job", params={"statuses": "re_erase,re_add"})
    assert zjob.status_code == 200, zjob.text
    zjob_id = zjob.json()["id"]
    for _ in range(50):
        zst = client.get(f"/api/jobs/{zjob_id}").json()
        if zst["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert zst["status"] == "completed", zst
    assert zst["progress"] == 2
    zfile = client.get(f"/api/jobs/{zjob_id}/download")
    assert zfile.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zfile.content), "r") as zf:
        assert set(zf.namelist()) == {fname1, fname2}


def test_delete_revisions_protects_orig_and_reassigns_current(tmp_path: Path):
    """Deleting selected revisions removes files & DB rows, protects orig, and safely reassigns current_rev_id."""
    dataset_dir = _create_sample_dataset(tmp_path / "src_del_rev")
    ws = tmp_path / "ws_del_rev"
    app = create_app(workspace_dir=ws)
    client = TestClient(app)

    imp = client.post(
        "/api/projects/import",
        json={"project_name": "maniol-elvish-revision-001", "source_dir": str(dataset_dir)},
    ).json()
    proj_id = imp["project"]["id"]
    rep = client.get(f"/api/projects/{proj_id}/assets", params={"repair_only": "true"}).json()["items"][0]
    aid = rep["id"]

    before = client.get(f"/api/assets/{aid}").json()
    revs = before["revisions"]
    # Expected: orig, pass1, pass2 (current)
    orig_rev = [r for r in revs if r["stage"] == "orig"][0]
    p1_rev = [r for r in revs if r["stage"] == "pass1"][0]
    p2_rev = [r for r in revs if r["stage"] == "pass2"][0]
    assert before["current_rev_id"] == p2_rev["id"]
    p2_file = ws / p2_rev["rel_path"]
    assert p2_file.is_file()

    # Attempt to delete orig + current pass2 -> orig must be skipped/protected, pass2 deleted & current falls back to pass1
    res = client.post(
        f"/api/assets/{aid}/revisions/delete",
        json={"revision_ids": [orig_rev["id"], p2_rev["id"]], "task_key": "braid"},
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["deleted_ids"] == [p2_rev["id"]]
    assert data["skipped_orig_ids"] == [orig_rev["id"]]
    assert not p2_file.exists()
    assert (ws / orig_rev["rel_path"]).is_file()
    assert data["asset"]["current_rev_id"] == p1_rev["id"]
    assert [r["id"] for r in data["asset"]["revisions"]] == [orig_rev["id"], p1_rev["id"]]







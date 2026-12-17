"""CLI entrypoint: `python -m inspector_ui` (cross-platform local / RunPod / Linux server)."""

from __future__ import annotations

import argparse
import os

import uvicorn

from .app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspector WebUI — Audit, Repair Loop & PSD Round-Trip Server")
    parser.add_argument("--host", default=os.environ.get("INSPECTOR_HOST", "127.0.0.1"), help="Bind host (use 0.0.0.0 for remote/RunPod hosting)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("INSPECTOR_PORT", "8765")), help="Port number")
    parser.add_argument("--workspace", default=os.environ.get("INSPECTOR_WORKSPACE", "./inspector_workspace"), help="Managed workspace directory")
    parser.add_argument("--comfy-url", default=os.environ.get("INSPECTOR_COMFY_URL", "http://127.0.0.1:8188"), help="Default ComfyUI API URL")
    args = parser.parse_args()

    app = create_app(workspace_dir=args.workspace, comfy_url=args.comfy_url)
    print(f"Inspector WebUI starting at http://{args.host}:{args.port} (workspace={args.workspace})")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

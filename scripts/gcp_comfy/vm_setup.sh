#!/usr/bin/env bash
# First-time setup script executed INSIDE the GCP Spot L4 VM.
# Installs ComfyUI (loopback-only :8188), systemd service, and 30-min idle auto-shutdown watchdog.
set -euo pipefail

COMFY_DIR="${HOME}/ComfyUI"
IDLE_MINUTES="${IDLE_MINUTES:-30}"
CURRENT_USER="$(whoami)"

echo "=== [1/4] Checking NVIDIA GPU ==="
nvidia-smi || { echo "ERROR: nvidia-smi not available. Wait a moment for driver install or check VM image."; exit 1; }

echo "=== [2/4] Installing / Updating ComfyUI in ${COMFY_DIR} ==="
sudo apt-get update -qq
sudo apt-get install -y -qq git python3-venv python3-pip curl

if [ ! -d "${COMFY_DIR}/.git" ]; then
  git clone https://github.com/comfyanonymous/ComfyUI.git "${COMFY_DIR}"
else
  git -C "${COMFY_DIR}" pull --ff-only || true
fi

if [ ! -d "${COMFY_DIR}/venv" ]; then
  python3 -m venv --system-site-packages "${COMFY_DIR}/venv"
fi

# Install torch with CUDA only if not already present from the Deep Learning VM image
if ! "${COMFY_DIR}/venv/bin/python" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  "${COMFY_DIR}/venv/bin/pip" install --upgrade pip
  "${COMFY_DIR}/venv/bin/pip" install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
fi
"${COMFY_DIR}/venv/bin/pip" install -r "${COMFY_DIR}/requirements.txt"

mkdir -p "${COMFY_DIR}/models/checkpoints" "${COMFY_DIR}/models/loras" "${COMFY_DIR}/models/vae"

echo "=== [3/4] Installing ComfyUI systemd service (127.0.0.1:8188) ==="
sudo tee /etc/systemd/system/comfyui.service >/dev/null <<EOF
[Unit]
Description=ComfyUI Local API Server (SSH tunnel only)
After=network-online.target

[Service]
Type=simple
User=${CURRENT_USER}
WorkingDirectory=${COMFY_DIR}
ExecStart=${COMFY_DIR}/venv/bin/python main.py --listen 127.0.0.1 --port 8188
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

echo "=== [4/4] Installing ${IDLE_MINUTES}-minute idle auto-shutdown watchdog ==="
sudo tee /usr/local/bin/comfyui-idle-watchdog.py >/dev/null <<'PYEOF'
#!/usr/bin/env python3
"""Shut down the VM automatically when ComfyUI queue is empty and GPU is idle for IDLE_MINUTES."""

import json
import os
import subprocess
import time
import urllib.request

IDLE_MINUTES = int(os.environ.get("IDLE_MINUTES", "30"))
GRACE_MINUTES = int(os.environ.get("GRACE_MINUTES", "15"))
CHECK_INTERVAL = 60
COMFY_QUEUE_URL = "http://127.0.0.1:8188/queue"


def is_comfy_busy() -> bool:
    try:
        with urllib.request.urlopen(COMFY_QUEUE_URL, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return bool(data.get("queue_running") or data.get("queue_pending"))
    except Exception:
        return False


def is_gpu_busy() -> bool:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        vals = [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
        return any(v >= 5 for v in vals)
    except Exception:
        return False


def main() -> None:
    start_ts = time.time()
    idle_seconds = 0
    print(f"Watchdog started: idle_limit={IDLE_MINUTES}m, boot_grace={GRACE_MINUTES}m", flush=True)

    while True:
        time.sleep(CHECK_INTERVAL)
        if time.time() - start_ts < GRACE_MINUTES * 60:
            continue
        if is_comfy_busy() or is_gpu_busy():
            if idle_seconds > 0:
                print("Activity detected, resetting idle counter.", flush=True)
            idle_seconds = 0
        else:
            idle_seconds += CHECK_INTERVAL
            print(f"Idle: {idle_seconds // 60}/{IDLE_MINUTES} min", flush=True)
            if idle_seconds >= IDLE_MINUTES * 60:
                print("Idle threshold reached. Powering off VM to save credits.", flush=True)
                subprocess.run(["/sbin/poweroff"], check=False)
                return


if __name__ == "__main__":
    main()
PYEOF
sudo chmod +x /usr/local/bin/comfyui-idle-watchdog.py

sudo tee /etc/systemd/system/comfyui-idle-watchdog.service >/dev/null <<EOF
[Unit]
Description=Auto-shutdown GCP Spot VM after ${IDLE_MINUTES} minutes of ComfyUI/GPU inactivity
After=comfyui.service

[Service]
Type=simple
Environment=IDLE_MINUTES=${IDLE_MINUTES}
Environment=GRACE_MINUTES=15
ExecStart=/usr/bin/python3 /usr/local/bin/comfyui-idle-watchdog.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now comfyui.service comfyui-idle-watchdog.service

echo ""
echo "✅ Setup complete!"
echo "   ComfyUI service: $(systemctl is-active comfyui.service)"
echo "   Idle watchdog:   $(systemctl is-active comfyui-idle-watchdog.service) (${IDLE_MINUTES} min)"

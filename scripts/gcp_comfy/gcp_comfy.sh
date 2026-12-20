#!/usr/bin/env bash
# Manage a GCP Spot L4 ComfyUI VM (monthly $10 credit friendly) from Linux / macOS.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GCP_PROJECT="${GCP_PROJECT:-}"
GCP_ZONE="${GCP_ZONE:-us-central1-a}"
VM_NAME="${GCP_COMFY_VM:-comfyui-spot-l4}"
LOCAL_PORT="${GCP_COMFY_PORT:-8188}"
DISK_SIZE_GB="${GCP_COMFY_DISK_GB:-50}"

PROJ_ARGS=()
if [ -n "${GCP_PROJECT}" ]; then
  PROJ_ARGS=(--project "${GCP_PROJECT}")
fi

usage() {
  cat <<EOF
Usage: $0 <command> [args...]
Commands:
  create                                      Create Spot L4 VM (g2-standard-4, pd-standard ${DISK_SIZE_GB}GB)
  setup                                       Install ComfyUI + 30-min idle auto-shutdown watchdog
  start                                       Start VM (if stopped) and open SSH tunnel to 127.0.0.1:${LOCAL_PORT}
  stop                                        Stop VM immediately
  status                                      Show VM status and disk size
  upload-model <checkpoints|loras|vae> <file> Upload a local model file via gcloud scp
  download-model <checkpoints|loras|vae> <url> [filename]  Download a model directly on the VM
  logs                                        Show recent ComfyUI & watchdog logs
EOF
}

CMD="${1:-}"
shift || true

case "${CMD}" in
  create)
    gcloud compute instances create "${VM_NAME}" \
      "${PROJ_ARGS[@]}" \
      --zone="${GCP_ZONE}" \
      --machine-type=g2-standard-4 \
      --provisioning-model=SPOT \
      --instance-termination-action=STOP \
      --maintenance-policy=TERMINATE \
      --boot-disk-type=pd-standard \
      --boot-disk-size="${DISK_SIZE_GB}GB" \
      --image-family=pytorch-latest-gpu \
      --image-project=deeplearning-platform-release \
      --metadata="install-nvidia-driver=True"
    echo "VM 作成完了。ドライバ初期化のため 1〜2 分待ってから '$0 setup' を実行してください。"
    ;;

  setup)
    gcloud compute scp "${SCRIPT_DIR}/vm_setup.sh" "${VM_NAME}:~/vm_setup.sh" "${PROJ_ARGS[@]}" --zone="${GCP_ZONE}"
    gcloud compute ssh "${VM_NAME}" "${PROJ_ARGS[@]}" --zone="${GCP_ZONE}" --command="chmod +x ~/vm_setup.sh && ~/vm_setup.sh"
    ;;

  start)
    ST="$(gcloud compute instances describe "${VM_NAME}" "${PROJ_ARGS[@]}" --zone="${GCP_ZONE}" --format='value(status)')"
    if [ "${ST}" != "RUNNING" ]; then
      echo "Starting Spot VM '${VM_NAME}' (current: ${ST})..."
      gcloud compute instances start "${VM_NAME}" "${PROJ_ARGS[@]}" --zone="${GCP_ZONE}"
      echo "Waiting 20s for SSH & ComfyUI service..."
      sleep 20
    fi
    echo "Opening SSH tunnel: http://127.0.0.1:${LOCAL_PORT} -> ${VM_NAME}:8188 (Ctrl+C to close tunnel)"
    gcloud compute ssh "${VM_NAME}" "${PROJ_ARGS[@]}" --zone="${GCP_ZONE}" -- -N -L "${LOCAL_PORT}:127.0.0.1:8188"
    ;;

  stop)
    gcloud compute instances stop "${VM_NAME}" "${PROJ_ARGS[@]}" --zone="${GCP_ZONE}"
    echo "停止完了（GPU 課金は停止しました）。"
    ;;

  status)
    gcloud compute instances describe "${VM_NAME}" "${PROJ_ARGS[@]}" --zone="${GCP_ZONE}" \
      --format='table(name,zone.basename(),machineType.basename(),scheduling.provisioningModel,status,disks[0].diskSizeGb)'
    ;;

  upload-model)
    MODEL_TYPE="${1:-}"
    LOCAL_FILE="${2:-}"
    if [[ ! "${MODEL_TYPE}" =~ ^(checkpoints|loras|vae)$ ]] || [ ! -f "${LOCAL_FILE}" ]; then
      echo "Usage: $0 upload-model <checkpoints|loras|vae> <local_file>" >&2
      exit 1
    fi
    gcloud compute scp "${LOCAL_FILE}" "${VM_NAME}:~/ComfyUI/models/${MODEL_TYPE}/" "${PROJ_ARGS[@]}" --zone="${GCP_ZONE}"
    ;;

  download-model)
    MODEL_TYPE="${1:-}"
    URL="${2:-}"
    FNAME="${3:-$(basename "${URL%%\?*}")}"
    if [[ ! "${MODEL_TYPE}" =~ ^(checkpoints|loras|vae)$ ]] || [ -z "${URL}" ]; then
      echo "Usage: $0 download-model <checkpoints|loras|vae> <url> [filename]" >&2
      exit 1
    fi
    AUTH_OPT=""
    if [ -n "${HF_TOKEN:-}" ]; then
      AUTH_OPT="-H 'Authorization: Bearer ${HF_TOKEN}'"
    fi
    gcloud compute ssh "${VM_NAME}" "${PROJ_ARGS[@]}" --zone="${GCP_ZONE}" \
      --command="mkdir -p ~/ComfyUI/models/${MODEL_TYPE} && curl -fL ${AUTH_OPT} -o ~/ComfyUI/models/${MODEL_TYPE}/${FNAME} '${URL}' && ls -lh ~/ComfyUI/models/${MODEL_TYPE}/${FNAME}"
    ;;

  logs)
    gcloud compute ssh "${VM_NAME}" "${PROJ_ARGS[@]}" --zone="${GCP_ZONE}" \
      --command="journalctl -u comfyui -u comfyui-idle-watchdog -n 40 --no-pager"
    ;;

  *)
    usage
    exit 1
    ;;
esac

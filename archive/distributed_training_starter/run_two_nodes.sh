#!/usr/bin/env bash
set -euo pipefail

cd ~/cyberattack_detection || exit 1
PY="$PWD/.venv-ddp/bin/python"
case "$(hostname -s)" in
  ip-172-31-31-153)
    NODE_RANK=0
    if /tmp/unsw-ddp-venv/bin/python3 -c 'import torch' 2>/dev/null; then
      PY=/tmp/unsw-ddp-venv/bin/python3
    fi
    ;;
  ip-172-31-27-44) NODE_RANK=1 ;;
  *) echo "Hostname lạ: $(hostname -s)" >&2; exit 1 ;;
esac
module=archive.distributed_training_starter.src.train_baseline
"$PY" -m "$module" --help >/dev/null
data=${DDP_DATA:-/tmp/unsw-ddp-official/data.npz}
test -r "$data" || { echo "Thiếu dữ liệu: $data" >&2; exit 1; }
export OMP_NUM_THREADS=${DDP_THREADS:-1}
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
launch=(--nnodes=2 --nproc-per-node=1 --node-rank="$NODE_RANK"
        --master-addr=172.31.31.153 --master-port="${DDP_PORT:-29500}")
if [[ ${DDP_SINGLE:-0} == 1 ]]; then
  launch=(--standalone --nproc-per-node=1)
fi
options=()
if [[ ${DDP_BASELINE_SPLIT:-0} != 1 ]]; then options+=(--allow-other-split); fi
if [[ ${DDP_TEST:-1} == 1 ]]; then options+=(--test); fi
exec "$PY" -m torch.distributed.run "${launch[@]}" -m "$module" \
  --device cpu --seed "${DDP_SEED:-42}" --epochs "${DDP_EPOCHS:-8}" \
  --alpha "${DDP_ALPHA:-0.50}" --global-batch-size "${DDP_BATCH:-256}" \
  --optimizer "${DDP_OPTIMIZER:-adam}" --lr "${DDP_LR:-0.001}" \
  --sync-interval "${DDP_SYNC_INTERVAL:-1}" \
  --sampling "${DDP_SAMPLING:-shuffle}" --data "$data" "${options[@]}" \
  --output "archive/distributed_training_starter/outputs/${DDP_RUN:-two_nodes_official_s42_a050}"

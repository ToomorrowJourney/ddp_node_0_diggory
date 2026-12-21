#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
starter=archive/distributed_training_starter
tag=${1:-suite01}
base_port=${DDP_BASE_PORT:-29610}
[[ "$tag" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Run tag must contain letters, digits, _ or -." >&2; exit 1; }
[[ "$base_port" =~ ^[1-9][0-9]{0,4}$ ]] && (( base_port <= 65525 )) || {
  echo "DDP_BASE_PORT must be between 1 and 65525." >&2
  exit 1
}

python="$PWD/.venv-ddp/bin/python"
case "$(hostname -s)" in
  ip-172-31-31-153)
    rank=0
    if /tmp/unsw-ddp-venv/bin/python3 -c 'import torch' 2>/dev/null; then
      python=/tmp/unsw-ddp-venv/bin/python3
    fi
    ;;
  ip-172-31-27-44) rank=1 ;;
  *) echo "Unknown host: $(hostname -s)" >&2; exit 1 ;;
esac
"$python" -m archive.distributed_training_starter.src.train_baseline --help >/dev/null
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

data42=/tmp/unsw-ddp-official
data43=/tmp/unsw-ddp-official-s43
prepare_split() {
  local seed=$1 directory=$2
  if [[ -r "$directory/data.npz" && -r "$directory/labels.json" && -r "$directory/audit.json" ]]; then
    return
  fi
  "$python" -m unsw.run prepare --seed "$seed" \
    --train-csv 'CSV Files/Training and Testing Sets/UNSW_NB15_training-set.csv' \
    --test-csv 'CSV Files/Training and Testing Sets/UNSW_NB15_testing-set.csv' \
    --output "$directory"
}
prepare_split 42 "$data42"
prepare_split 43 "$data43"

run_trial() {
  local trial=$1 port_offset=$2
  shift 2
  printf '\n[rank %s] %s\n' "$rank" "$trial"
  env DDP_RUN="cmp_${tag}_${trial}" DDP_PORT="$((base_port + port_offset))" \
    DDP_DATA="$data42/data.npz" DDP_SEED=42 DDP_EPOCHS=8 DDP_TEST=0 \
    DDP_BASELINE_SPLIT=0 DDP_ALPHA=0.25 DDP_BATCH=256 DDP_SAMPLING=shuffle \
    DDP_OPTIMIZER=adam DDP_LR=0.001 DDP_SYNC_INTERVAL=1 DDP_THREADS=1 DDP_SINGLE=0 \
    "$@" bash "$starter/run_two_nodes.sh"
}

if (( rank == 0 )); then
  run_trial r1_a025 0 DDP_SINGLE=1 DDP_THREADS=2
fi
run_trial r2_a025 1
run_trial r2_a050 2 DDP_ALPHA=0.50
run_trial r2_a075 3 DDP_ALPHA=0.75
run_trial r2_b512 4 DDP_BATCH=512
run_trial r2_stratified 5 DDP_SAMPLING=stratified
run_trial r2_split43 6 DDP_SEED=43 DDP_DATA="$data43/data.npz"
run_trial update_grad1 7 DDP_OPTIMIZER=sgd DDP_LR=0.01
run_trial update_model4 8 DDP_OPTIMIZER=sgd DDP_LR=0.01 DDP_SYNC_INTERVAL=4
run_trial update_model8 9 DDP_OPTIMIZER=sgd DDP_LR=0.01 DDP_SYNC_INTERVAL=8

if (( rank == 0 )); then
  "$python" - "$starter/outputs" "$tag" <<'PY'
import csv
import json
import statistics
import sys
from pathlib import Path

output = Path(sys.argv[1])
tag = sys.argv[2]
prefix = f"cmp_{tag}_"
trials = ("r1_a025", "r2_a025", "r2_a050", "r2_a075", "r2_b512", "r2_stratified",
          "r2_split43", "update_grad1", "update_model4", "update_model8")
summary = output / f"comparison_{tag}.csv"
with summary.open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["run", "ranks", "seed", "best_epoch", "val_accuracy", "val_macro_f1",
                     "val_rare_macro_f1", "training_wall_seconds", "median_rows_per_second"])
    for trial in trials:
        directory = output / f"{prefix}{trial}"
        result = json.loads((directory / "results.json").read_text())
        val = result["validation"]
        with (directory / "history.csv").open(newline="") as history:
            rate = statistics.median(float(row["rows_per_second"]) for row in csv.DictReader(history))
        writer.writerow([trial, result["world_size"], result["config"]["seed"], result["best_epoch"],
                         val["accuracy"], val["macro_f1"], val["rare_macro_f1"],
                         result["training_wall_seconds"], rate])
print(summary)
PY
fi

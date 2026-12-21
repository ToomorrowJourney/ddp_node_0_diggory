#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

STARTER="archive/distributed_training_starter"
MODULE="archive.distributed_training_starter.src.train_baseline"
TAG="${1:-v1}"
BASE_PORT="${DDP_BASE_PORT:-29710}"
MASTER_ADDR="${DDP_MASTER_ADDR:-172.31.31.153}"

if [[ ! "$TAG" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "Tag must contain only letters, digits, _ or -." >&2
    exit 1
fi
if [[ ! "$BASE_PORT" =~ ^[1-9][0-9]{0,4}$ ]] || (( BASE_PORT > 65500 )); then
    echo "DDP_BASE_PORT must be between 1 and 65500." >&2
    exit 1
fi

if [[ -n "${NODE_RANK:-}" ]]; then
    RANK="$NODE_RANK"
else
    case "$(hostname -s)" in
        ip-172-31-31-153) RANK=0 ;;
        ip-172-31-27-44) RANK=1 ;;
        *) echo "Unknown host $(hostname -s); set NODE_RANK=0 or 1 explicitly." >&2; exit 1 ;;
    esac
fi

PY="${DDP_PYTHON:-}"
if [[ -z "$PY" ]]; then
    if [[ -x "$REPO_ROOT/.venv-ddp/bin/python" ]]; then
        PY="$REPO_ROOT/.venv-ddp/bin/python"
    elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
        PY="$REPO_ROOT/.venv/bin/python"
    elif [[ -x /tmp/unsw-ddp-venv/bin/python3 ]]; then
        PY=/tmp/unsw-ddp-venv/bin/python3
    else
        echo "No Python venv found (.venv-ddp or .venv)." >&2
        exit 1
    fi
fi

"$PY" -m "$MODULE" --help >/dev/null

SEEDS=(42 43 44)
prepare_split() {
    local seed="$1"
    local dir="$REPO_ROOT/experiments/ddp_multiseed_s${seed}"
    if [[ -r "$dir/data.npz" && -r "$dir/labels.json" && -r "$dir/audit.json" ]]; then
        return
    fi
    echo "[rank $RANK] Preparing persistent split seed=${seed} -> $dir"
    "$PY" -m unsw.run prepare \
        --seed "$seed" \
        --limit-per-class 0 \
        --train-csv 'CSV Files/Training and Testing Sets/UNSW_NB15_training-set.csv' \
        --test-csv 'CSV Files/Training and Testing Sets/UNSW_NB15_testing-set.csv' \
        --output "$dir"
}

for seed in "${SEEDS[@]}"; do
    prepare_split "$seed"
done

run_config() {
    local cfg="$1"
    local seed="$2"
    local mode="$3"
    local threads="$4"
    local port="$5"
    local data="$REPO_ROOT/experiments/ddp_multiseed_s${seed}/data.npz"
    local out="$STARTER/outputs/multiseed_${TAG}_${cfg}_s${seed}"

    if [[ "$mode" == "single" && "$RANK" != "0" ]]; then
        return
    fi

    printf '\n[rank %s] Running %s (seed=%s, threads=%s, mode=%s, port=%s)\n' \
        "$RANK" "$cfg" "$seed" "$threads" "$mode" "$port"

    export OMP_NUM_THREADS="$threads"
    export MKL_NUM_THREADS="$threads"
    export OPENBLAS_NUM_THREADS="$threads"

    local launch=()
    if [[ "$mode" == "single" ]]; then
        launch=(--standalone --nproc-per-node=1)
    else
        launch=(--nnodes=2 --nproc-per-node=1 --node-rank="$RANK"
                --master-addr="$MASTER_ADDR" --master-port="$port")
    fi

    "$PY" -m torch.distributed.run "${launch[@]}" -m "$MODULE" \
        --device cpu \
        --data "$data" \
        --seed "$seed" \
        --epochs 8 \
        --global-batch-size 256 \
        --alpha 0.25 \
        --sampling shuffle \
        --optimizer adam \
        --lr 0.001 \
        --sync-interval 1 \
        --allow-other-split \
        --output "$out"
}

port_cursor="$BASE_PORT"
for seed in "${SEEDS[@]}"; do
    run_config r1_t1 "$seed" single 1 "$port_cursor"
    run_config r1_t2 "$seed" single 2 "$port_cursor"
    port_cursor=$((port_cursor + 1))
    run_config r2_t1 "$seed" multi 1 "$port_cursor"
    port_cursor=$((port_cursor + 1))
    run_config r2_t2 "$seed" multi 2 "$port_cursor"
done

if (( RANK == 0 )); then
    "$PY" - "$STARTER/outputs" "$TAG" <<'PY'
import csv
import json
import statistics
import sys
from pathlib import Path

outputs = Path(sys.argv[1])
tag = sys.argv[2]
seeds = [42, 43, 44]
configs = [
    ("r1_t1", 1, 1),
    ("r1_t2", 1, 2),
    ("r2_t1", 2, 1),
    ("r2_t2", 2, 2),
]

def mean_std(values):
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return 0.0, 0.0
    avg = statistics.mean(clean)
    std = statistics.stdev(clean) if len(clean) > 1 else 0.0
    return avg, std

per_seed_rows = []
by_cfg = {cfg: [] for cfg, _, _ in configs}
wall_lookup = {}

for seed in seeds:
    for cfg, ranks, threads in configs:
        run_dir = outputs / f"multiseed_{tag}_{cfg}_s{seed}"
        res = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
        val = res["validation"]
        with (run_dir / "history.csv").open(newline="", encoding="utf-8") as stream:
            rates = [float(row["rows_per_second"]) for row in csv.DictReader(stream)]
        median_rps = statistics.median(rates)
        wall_s = float(res["training_wall_seconds"])
        wall_lookup[(cfg, seed)] = wall_s
        entry = {
            "config": cfg,
            "ranks": ranks,
            "threads_per_rank": threads,
            "total_vcpus": ranks * threads,
            "seed": seed,
            "best_epoch": int(res["best_epoch"]),
            "training_wall_seconds": wall_s,
            "rows_per_second": median_rps,
            "val_accuracy": float(val["accuracy"]),
            "val_macro_f1": float(val["macro_f1"]),
            "rare_macro_f1": float(val["rare_macro_f1"]) if val["rare_macro_f1"] is not None else 0.0,
        }
        per_seed_rows.append(entry)
        by_cfg[cfg].append(entry)

for entry in per_seed_rows:
    seed = entry["seed"]
    entry["speedup_vs_r1_t1"] = wall_lookup[("r1_t1", seed)] / entry["training_wall_seconds"]
    entry["speedup_vs_r1_t2"] = wall_lookup[("r1_t2", seed)] / entry["training_wall_seconds"]

runs_csv = outputs / "multiseed_scaling_runs.csv"
with runs_csv.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(per_seed_rows[0].keys()))
    writer.writeheader()
    writer.writerows(per_seed_rows)

summary_rows = []
for cfg, ranks, threads in configs:
    items = by_cfg[cfg]
    wall_m, wall_s = mean_std([i["training_wall_seconds"] for i in items])
    sp1_m, sp1_s = mean_std([i["speedup_vs_r1_t1"] for i in items])
    sp2_m, sp2_s = mean_std([i["speedup_vs_r1_t2"] for i in items])
    rps_m, rps_s = mean_std([i["rows_per_second"] for i in items])
    acc_m, acc_s = mean_std([i["val_accuracy"] for i in items])
    mf1_m, mf1_s = mean_std([i["val_macro_f1"] for i in items])
    rf1_m, rf1_s = mean_std([i["rare_macro_f1"] for i in items])
    summary_rows.append({
        "config": cfg,
        "ranks": ranks,
        "threads_per_rank": threads,
        "total_vcpus": ranks * threads,
        "seeds": ",".join(str(s) for s in seeds),
        "training_wall_seconds_mean": round(wall_m, 4),
        "training_wall_seconds_std": round(wall_s, 4),
        "speedup_vs_r1_t1_mean": round(sp1_m, 4),
        "speedup_vs_r1_t1_std": round(sp1_s, 4),
        "speedup_vs_r1_t2_mean": round(sp2_m, 4),
        "speedup_vs_r1_t2_std": round(sp2_s, 4),
        "rows_per_second_mean": round(rps_m, 2),
        "rows_per_second_std": round(rps_s, 2),
        "val_accuracy_mean": round(acc_m, 6),
        "val_accuracy_std": round(acc_s, 6),
        "val_macro_f1_mean": round(mf1_m, 6),
        "val_macro_f1_std": round(mf1_s, 6),
        "rare_macro_f1_mean": round(rf1_m, 6),
        "rare_macro_f1_std": round(rf1_s, 6),
    })

summary_csv = outputs / "multiseed_scaling_summary.csv"
with summary_csv.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0].keys()))
    writer.writeheader()
    writer.writerows(summary_rows)

print(f"Wrote {runs_csv}")
print(f"Wrote {summary_csv}")
PY
fi

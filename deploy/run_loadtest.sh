#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODE="${1:-}"
if [[ "$MODE" != "single" && "$MODE" != "cluster" ]]; then
    echo "Usage: bash deploy/run_loadtest.sh <single|cluster>" >&2
    exit 1
fi

LOCUST_BIN="${LOCUST_BIN:-}"
if [[ -z "$LOCUST_BIN" ]]; then
    if [[ -x "$REPO_ROOT/.venv-ddp/bin/locust" ]]; then
        LOCUST_BIN="$REPO_ROOT/.venv-ddp/bin/locust"
    elif [[ -x "$REPO_ROOT/.venv/bin/locust" ]]; then
        LOCUST_BIN="$REPO_ROOT/.venv/bin/locust"
    elif command -v locust >/dev/null 2>&1; then
        LOCUST_BIN="$(command -v locust)"
    else
        echo "Locust is not installed. Run: .venv-ddp/bin/pip install locust" >&2
        exit 1
    fi
fi

export TARGET_HOST="${TARGET_HOST:-172.31.31.153}"
export WEB_PORT="${WEB_PORT:-8001}"
export INGEST_PORT="${INGEST_PORT:-8002}"
export INGEST_TOKEN_FILE="${INGEST_TOKEN_FILE:-$REPO_ROOT/archive/distributed_training_starter/outputs/web_runtime/ingest.token}"
RUN_TIME="${LOADTEST_DURATION:-60s}"
SPAWN_RATE="${LOADTEST_SPAWN_RATE:-50}"

if [[ ! -r "$INGEST_TOKEN_FILE" ]]; then
    echo "Missing ingest token file: $INGEST_TOKEN_FILE" >&2
    exit 1
fi

for USERS in 100 300 500; do
    OUT_DIR="$REPO_ROOT/deploy/loadtest_results/${MODE}_${USERS}u"
    mkdir -p "$OUT_DIR"
    echo "=== Running Locust [$MODE] users=${USERS} spawn_rate=${SPAWN_RATE} duration=${RUN_TIME} ==="
    "$LOCUST_BIN" \
        -f "$REPO_ROOT/deploy/locustfile.py" \
        --headless \
        --users "$USERS" \
        --spawn-rate "$SPAWN_RATE" \
        --run-time "$RUN_TIME" \
        --only-summary \
        --csv "$OUT_DIR/stats" \
        --host "http://${TARGET_HOST}:${WEB_PORT}"
    echo "Saved results to $OUT_DIR"
done

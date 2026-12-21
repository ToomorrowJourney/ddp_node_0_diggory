#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PY="${WEB_PYTHON:-$PWD/.venv-ddp/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY="$PWD/.venv-web/bin/python"
fi
if [[ ! -x "$PY" ]]; then
  echo 'Không có Python venv. Xem bước môi trường trong web.md.' >&2
  exit 1
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUNTIME="$PWD/archive/distributed_training_starter/outputs/web_runtime"
mkdir -p "$RUNTIME"
TOKEN_FILE="${WEB_TOKEN_FILE:-$RUNTIME/ingest.token}"
"$PY" - "$TOKEN_FILE" <<'PYTHON'
import os
from pathlib import Path
import secrets
import sys
path = Path(sys.argv[1])
path.parent.mkdir(parents=True, exist_ok=True)
try:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
except FileExistsError:
    pass
else:
    with os.fdopen(descriptor, 'w') as stream:
        stream.write(secrets.token_urlsafe(32) + '\n')
path.chmod(0o600)
PYTHON
exec "$PY" -m archive.distributed_training_starter.web_demo \
  --data "${WEB_DATA:-$PWD/experiments/web_demo_s42/data.npz}" \
  --checkpoint "${WEB_CHECKPOINT:-$PWD/archive/distributed_training_starter/outputs/cmp_suite01_r2_stratified/best.pt}" \
  --port "${WEB_PORT:-8001}" \
  --ingest-host "${WEB_INGEST_HOST:-172.31.31.153}" \
  --ingest-port "${WEB_INGEST_PORT:-8002}" \
  --token-file "$TOKEN_FILE" "$@"

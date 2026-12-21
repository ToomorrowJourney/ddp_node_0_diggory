#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-}"

if [[ "$MODE" != "single" && "$MODE" != "cluster" ]]; then
    echo "Usage: bash deploy/switch_nginx.sh <single|cluster>" >&2
    exit 1
fi

SRC="$SCRIPT_DIR/nginx.${MODE}.conf"
DST="$SCRIPT_DIR/nginx.active.conf"

if [[ ! -f "$SRC" ]]; then
    echo "Missing Nginx config: $SRC" >&2
    exit 1
fi

# Overwrite content in-place to preserve the bind-mounted inode inside nginx-lb.
cat "$SRC" > "$DST"
echo "Switched deploy/nginx.active.conf -> $MODE"

if command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' 2>/dev/null | grep -qx 'nginx-lb'; then
    docker exec nginx-lb nginx -t
    docker exec nginx-lb nginx -s reload
    echo "Reloaded container nginx-lb cleanly ($MODE mode)."
else
    echo "Note: container 'nginx-lb' is not running yet; config will apply on next start."
fi

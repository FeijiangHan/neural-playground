#!/usr/bin/env bash
# Build a local client and run a single, same-origin inference process.
set -euo pipefail
cd "$(dirname "$0")"

usage() {
    cat <<'HELP'
Usage  ./run.sh [--prepare-only] [--offline] [--refresh] [--model-only]
                [--port 18432] [--host 127.0.0.1]

  --prepare-only  Install dependencies, build the UI, prepare data and exit.
  --offline       Use installed dependencies and local assets. Never download.
  --refresh       Sync Python and Node dependencies and rebuild the client.
  --model-only    Skip setup of the signed catalog and fitted maps.
  --port PORT     Set the TCP port for both the web client and API.
  --host HOST     Bind to a different interface. No authentication is provided.
HELP
}

refresh=0
prepare_only=0
offline=${NP_OFFLINE:-${HF_HUB_OFFLINE:-0}}
port=18432
host=127.0.0.1
model_only=0
while (($#)); do
    case "$1" in
        --offline) offline=1 ;;
        --prepare-only) prepare_only=1 ;;
        --refresh) refresh=1 ;;
        --model-only) model_only=1 ;;
        --port|--host)
            if [[ -z "${2:-}" || "$2" == --* ]]; then
                echo "Missing value for $1" >&2
                exit 2
            fi
            if [[ "$1" == --port ]]; then port="$2"; else host="$2"; fi
            shift ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown option $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done
if [[ ! "$port" =~ ^[0-9]{1,5}$ ]] || ((10#$port<1 || 10#$port>65535)); then
    echo "Choose a TCP port between 1 and 65535." >&2
    exit 2
fi
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
if [[ "$offline" == 1 || "${HF_HUB_OFFLINE:-0}" == 1 ]]; then
    export NP_OFFLINE=1 HF_HUB_OFFLINE=1 UV_OFFLINE=1 npm_config_offline=true
    if ((refresh)) || [[ ! -x .venv/bin/python || ! -f web/dist/index.html ]]; then
        echo "Offline startup needs an installed environment and a built client. Run ./run.sh --prepare-only online first. Omit --refresh when offline." >&2
        exit 1
    fi
else
    command -v uv >/dev/null || { echo "Install uv first. See docs/SETUP.md." >&2; exit 1; }
    if ((refresh)) || [[ ! -x .venv/bin/python || ! -e .venv/.prepared || uv.lock -nt .venv/.prepared || pyproject.toml -nt .venv/.prepared ]]; then
        uv sync --frozen --group catalog
        touch .venv/.prepared
    fi
    (
        cd web
        if ((refresh)) || [[ ! -x node_modules/.bin/vite || ! -e node_modules/.prepared || package-lock.json -nt node_modules/.prepared || package.json -nt node_modules/.prepared ]]; then
            command -v npm >/dev/null || { echo "Install Node.js 24 with npm. See docs/SETUP.md." >&2; exit 1; }
            npm ci --include=dev --no-audit --no-fund
            touch node_modules/.prepared
        fi
        if ((refresh)) || [[ ! -f dist/index.html || node_modules/.prepared -nt dist/index.html ]] ||
            [[ -n "$(find src public index.html vite.config.ts tsconfig.json -newer dist/index.html -print -quit)" ]]; then
            npm run build
        fi
    )
fi

if ((!prepare_only)); then
    .venv/bin/python - "$host" "$port" <<'PY'
import socket
import sys
host, port = sys.argv[1], int(sys.argv[2])
try:
    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
except OSError as exc:
    raise SystemExit(f"Neural Playground could not bind {host} port {port}. {exc}. Try --port 18433 or another free port.")
PY
fi
if ((model_only)); then
    .venv/bin/python -m tools.prepare --model-only
else
    .venv/bin/python -m tools.prepare
fi
if ((prepare_only)); then exit 0; fi
if [[ "$host" != "127.0.0.1" && "$host" != "localhost" && "$host" != "::1" ]]; then
    echo "This demo has no authentication. Use only on a trusted network." >&2
fi
address="$host"
if [[ "$host" == *:* ]]; then address="[$host]"; fi
echo "Neural Playground on $(hostname -s)   http://$address:$port"
echo "Wait for the Ready indicator. The page title should say Neural Playground."
exec .venv/bin/python -m uvicorn playground.api:app --host "$host" --port "$port" --workers 1 --no-access-log

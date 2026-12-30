#!/bin/bash
# Mirrors upstream app/scripts/serve.sh minus port hunting, TLS and the rebuild: start the gallery/scene
# service on loopback, wait for /health, then run the prebuilt UI under `vite preview` (which carries the
# /v1/ + /e/ model-gateway proxy, /api/demos + /demos gallery proxy and the app-side routes).
# If either process exits, stop the other and exit non-zero so the kubelet restarts the pod.
set -euo pipefail
: "${PLAYGROUND_API_TARGET:?set PLAYGROUND_API_TARGET to the MiniCPM-o gateway, e.g. http://minicpm-o:8066}"
GALLERY_PORT=${GALLERY_PORT:-10032}
UI_PORT=${UI_PORT:-9529}
export PLAYGROUND_GALLERY_TARGET=${PLAYGROUND_GALLERY_TARGET:-http://127.0.0.1:${GALLERY_PORT}}

cd /demo/app
.venv/bin/python -m gallery.server --host 127.0.0.1 --port "$GALLERY_PORT" &
GALLERY_PID=$!
trap 'kill "$GALLERY_PID" "${WEB_PID:-}" 2>/dev/null || true' EXIT TERM INT

python3 scripts/wait-gallery.py "$GALLERY_PID" "$PLAYGROUND_GALLERY_TARGET/health" "${GALLERY_STARTUP_TIMEOUT:-60}"
echo "gallery ready on $PLAYGROUND_GALLERY_TARGET; model gateway $PLAYGROUND_API_TARGET"

cd playground
node_modules/.bin/vite preview --host 0.0.0.0 --port "$UI_PORT" --strictPort &
WEB_PID=$!
set +e
wait -n "$GALLERY_PID" "$WEB_PID"
STATUS=$?
echo "a child exited (status $STATUS); stopping" >&2
exit $(( STATUS == 0 ? 1 : STATUS ))

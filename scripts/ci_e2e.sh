#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="${BIN_DIR:-$ROOT/target/debug}"
TMP_DIR="$(mktemp -d)"
OPENAI_PORT="${OPENAI_PORT:-18080}"

cleanup() {
  if [[ -n "${BARED_PID:-}" ]]; then
    kill "$BARED_PID" 2>/dev/null || true
    wait "$BARED_PID" 2>/dev/null || true
  fi
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

echo "=== Host info ==="
uname -srm
if [[ -e /dev/kvm ]]; then
  echo "/dev/kvm present: $(ls -la /dev/kvm)"
else
  echo "/dev/kvm not present on this host"
fi

export BARED_DIR="$TMP_DIR/bared"
mkdir -p "$TMP_DIR/fixtures"
printf 'FAKE_BARE_METAL_KERNEL_v1' > "$TMP_DIR/fixtures/kernel.bin"
printf 'FAKE_MODEL_WEIGHTS_BLOB_v1_0123456789' > "$TMP_DIR/fixtures/model.gguf"

echo "=== Starting bared ==="
"$BIN_DIR/bared" \
  --data-dir "$BARED_DIR" \
  --openai-listen "127.0.0.1:${OPENAI_PORT}" \
  --default-shim "$BIN_DIR/bare-shim-mock" \
  >"$TMP_DIR/bared.log" 2>&1 &
BARED_PID=$!

# Wait for Unix socket
for _ in $(seq 1 40); do
  if [[ -S "$BARED_DIR/bared.sock" ]]; then
    break
  fi
  sleep 0.1
done
test -S "$BARED_DIR/bared.sock"

echo "=== bare info ==="
"$BIN_DIR/bare" info

echo "=== bare import ==="
"$BIN_DIR/bare" import local/e2e-test:v1 \
  --kernel "$TMP_DIR/fixtures/kernel.bin" \
  --weights "$TMP_DIR/fixtures/model.gguf" \
  --arch qwen3 --quant q4m3 --kv-q8 --ctx 4096

echo "=== bare images ==="
"$BIN_DIR/bare" images

echo "=== OpenAI /v1/models ==="
curl -fsS "http://127.0.0.1:${OPENAI_PORT}/v1/models" | grep -q "local/e2e-test:v1"

echo "=== Scale-to-zero OpenAI /v1/chat/completions (auto-boots shim) ==="
RESP="$(curl -fsS -X POST "http://127.0.0.1:${OPENAI_PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"local/e2e-test:v1","messages":[{"role":"user","content":"ping"}]}')"
echo "$RESP"
echo "$RESP" | grep -q "ok from bare-shim-mock"

echo "=== Audio /v1/audio/transcriptions (generic engine hook) ==="
printf 'RIFFfakeWAVE' > "$TMP_DIR/fixtures/clip.wav"
RESP="$(curl -fsS "http://127.0.0.1:${OPENAI_PORT}/v1/audio/transcriptions" \
  -F model=local/e2e-test:v1 -F file=@"$TMP_DIR/fixtures/clip.wav")"
echo "$RESP"
echo "$RESP" | grep -q "ok from bare-shim-mock audio"
test "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${OPENAI_PORT}/v1/audio/transcriptions" \
  -F file=@"$TMP_DIR/fixtures/clip.wav")" = 400

echo "=== bare ps ==="
PS_OUT="$("$BIN_DIR/bare" ps)"
echo "$PS_OUT"
VM_ID="$(echo "$PS_OUT" | awk 'NR==2 {print $1}')"
test -n "$VM_ID"

echo "=== bare logs $VM_ID ==="
"$BIN_DIR/bare" logs "$VM_ID" | grep -q "booted vm=$VM_ID"

echo "=== bare stop & rm ==="
"$BIN_DIR/bare" stop "$VM_ID"
"$BIN_DIR/bare" rm "$VM_ID"
"$BIN_DIR/bare" rmi local/e2e-test:v1

echo "=== E2E PASSED ==="

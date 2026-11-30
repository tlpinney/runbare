#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="${BIN_DIR:-$ROOT/target/debug}"
REPO="${1:-hf://tlpinney/bared-smoke-test}"
OPENAI_PORT="${OPENAI_PORT:-18083}"
TMP_DIR="$(mktemp -d)"

cleanup() {
  if [[ -n "${BARED_PID:-}" ]]; then
    kill "$BARED_PID" 2>/dev/null || true
    wait "$BARED_PID" 2>/dev/null || true
  fi
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

export BARED_DIR="$TMP_DIR/bared"

echo "=== Starting bared with bare-shim-kvm ==="
"$BIN_DIR/bared" \
  --data-dir "$BARED_DIR" \
  --openai-listen "127.0.0.1:${OPENAI_PORT}" \
  --default-shim "$BIN_DIR/bare-shim-kvm" \
  >"$TMP_DIR/bared.log" 2>&1 &
BARED_PID=$!

for _ in $(seq 1 40); do
  if [[ -S "$BARED_DIR/bared.sock" ]]; then
    break
  fi
  sleep 0.1
done
test -S "$BARED_DIR/bared.sock"

echo "=== Pulling private multi-arch image from Hugging Face ($REPO) ==="
"$BIN_DIR/bare" pull "$REPO"
"$BIN_DIR/bare" images

echo "=== Auto-booting HF-pulled bare-metal x86 kernel inside /dev/kvm ==="
RESP="$(curl -fsS -X POST "http://127.0.0.1:${OPENAI_PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"$REPO\",\"messages\":[{\"role\":\"user\",\"content\":\"boot\"}]}")"
echo "$RESP"
echo "$RESP" | grep -q "hello from hf-pulled bare-metal x86 KVM guest!"

PS_OUT="$("$BIN_DIR/bare" ps)"
echo "$PS_OUT"
VM_ID="$(echo "$PS_OUT" | awk 'NR==2 {print $1}')"
"$BIN_DIR/bare" logs "$VM_ID"
"$BIN_DIR/bare" stop "$VM_ID"
"$BIN_DIR/bare" rm "$VM_ID"

echo "=== LIVE HUGGING FACE -> /dev/kvm E2E PASSED ==="

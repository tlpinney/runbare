#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="${BIN_DIR:-$ROOT/target/debug}"
TMP_DIR="$(mktemp -d)"
OPENAI_PORT="${OPENAI_PORT:-18081}"

cleanup() {
  if [[ -n "${BARED_PID:-}" ]]; then
    kill "$BARED_PID" 2>/dev/null || true
    wait "$BARED_PID" 2>/dev/null || true
  fi
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

test -r /dev/kvm && test -w /dev/kvm || {
  echo "ERROR: /dev/kvm is not read/write accessible"
  ls -la /dev/kvm || true
  exit 1
}

export BARED_DIR="$TMP_DIR/bared"
mkdir -p "$TMP_DIR/fixtures"

# 15-byte pure bare-metal x86 kernel (loaded at GPA 0x1000):
#   mov si, 0x2000   ; BE 00 20  (weights GPA)
#   mov dx, 0x03f8   ; BA F8 03  (COM1 serial port)
# loop:
#   lodsb            ; AC
#   test al, al      ; 84 C0
#   jz done          ; 74 03
#   out dx, al       ; EE
#   jmp short loop   ; EB F8
# done:
#   hlt              ; F4
printf '\xbe\x00\x20\xba\xf8\x03\xac\x84\xc0\x74\x03\xee\xeb\xf8\xf4' \
  > "$TMP_DIR/fixtures/hello_x86.bin"

printf 'hello from real bare-metal x86 KVM guest via bared!' \
  > "$TMP_DIR/fixtures/weights.bin"

echo "=== Starting bared with real bare-shim-kvm ==="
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

echo "=== Importing 15-byte bare-metal x86 kernel + weights ==="
"$BIN_DIR/bare" import local/kvm-smoke:v1 \
  --kernel "$TMP_DIR/fixtures/hello_x86.bin" \
  --weights "$TMP_DIR/fixtures/weights.bin" \
  --arch x86-smoke --quant raw

echo "=== Triggering scale-to-zero live KVM execution via OpenAI proxy ==="
RESP="$(curl -fsS -X POST "http://127.0.0.1:${OPENAI_PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"local/kvm-smoke:v1","messages":[{"role":"user","content":"boot"}]}')"
echo "$RESP"
echo "$RESP" | grep -q "hello from real bare-metal x86 KVM guest via bared!"

PS_OUT="$("$BIN_DIR/bare" ps)"
echo "$PS_OUT"
VM_ID="$(echo "$PS_OUT" | awk 'NR==2 {print $1}')"
echo "=== bare logs $VM_ID ==="
"$BIN_DIR/bare" logs "$VM_ID"
"$BIN_DIR/bare" stop "$VM_ID"
"$BIN_DIR/bare" rm "$VM_ID"

echo "=== LIVE HARDWARE KVM E2E PASSED ==="

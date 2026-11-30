#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="${BIN_DIR:-$ROOT/target/debug}"
REPO="${1:-hf://tlpinney/bared-smoke-test}"
TMP_DIR="$(mktemp -d)"

cleanup() {
  for pid in "${PID_A:-}" "${PID_B:-}"; do
    if [[ -n "$pid" ]]; then
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

mkdir -p "$TMP_DIR/fixtures"
printf 'ARM64_EL1_SMOKE_KERNEL_v1' > "$TMP_DIR/fixtures/arm64_kernel.bin"
printf 'ARM64_Q4M3_SMOKE_WEIGHTS_v1' > "$TMP_DIR/fixtures/arm64_weights.bin"
printf '\xbe\x00\x20\xba\xf8\x03\xac\x84\xc0\x74\x03\xee\xeb\xf8\xf4' > "$TMP_DIR/fixtures/x86_kernel.bin"
printf 'hello from hf-pulled bare-metal x86 KVM guest!' > "$TMP_DIR/fixtures/x86_weights.bin"

echo "=== 1. Start publisher bared ==="
DIR_A="$TMP_DIR/bared_a"
"$BIN_DIR/bared" --data-dir "$DIR_A" --openai-listen "" >"$TMP_DIR/a.log" 2>&1 &
PID_A=$!
for _ in $(seq 1 40); do [[ -S "$DIR_A/bared.sock" ]] && break; sleep 0.1; done

echo "=== 2. Import darwin/arm64 and linux/amd64 images ==="
"$BIN_DIR/bare" --socket "$DIR_A/bared.sock" import local/smoke:darwin \
  --kernel "$TMP_DIR/fixtures/arm64_kernel.bin" \
  --weights "$TMP_DIR/fixtures/arm64_weights.bin" \
  --platform darwin/arm64/hvf-metal --arch qwen3 --quant q4m3

"$BIN_DIR/bare" --socket "$DIR_A/bared.sock" import local/smoke:linux \
  --kernel "$TMP_DIR/fixtures/x86_kernel.bin" \
  --weights "$TMP_DIR/fixtures/x86_weights.bin" \
  --platform linux/amd64/kvm --arch x86-smoke --quant raw

echo "=== 3. Push multi-arch index to $REPO ==="
"$BIN_DIR/bare" --socket "$DIR_A/bared.sock" push \
  local/smoke:darwin local/smoke:linux --to "$REPO"

echo "=== 4. Start fresh consumer bared (empty CAS) ==="
DIR_B="$TMP_DIR/bared_b"
"$BIN_DIR/bared" \
  --data-dir "$DIR_B" \
  --openai-listen "127.0.0.1:18082" \
  --default-shim "$BIN_DIR/bare-shim-mock" \
  >"$TMP_DIR/b.log" 2>&1 &
PID_B=$!
for _ in $(seq 1 40); do [[ -S "$DIR_B/bared.sock" ]] && break; sleep 0.1; done

echo "=== 5. Pull $REPO (auto-detects host platform) ==="
"$BIN_DIR/bare" --socket "$DIR_B/bared.sock" pull "$REPO"
"$BIN_DIR/bare" --socket "$DIR_B/bared.sock" images

echo "=== 6. Auto-boot pulled HF image via OpenAI proxy ==="
RESP="$(curl -fsS -X POST "http://127.0.0.1:18082/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"$REPO\",\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}]}")"
echo "$RESP"
echo "$RESP" | grep -q "ok from bare-shim-mock"

echo "=== 7. Pull linux/amd64 variant from same $REPO ==="
"$BIN_DIR/bare" --socket "$DIR_B/bared.sock" pull "$REPO" --platform linux/amd64
"$BIN_DIR/bare" --socket "$DIR_B/bared.sock" images

echo "=== LIVE HUGGING FACE MULTI-ARCH ROUND-TRIP PASSED ==="

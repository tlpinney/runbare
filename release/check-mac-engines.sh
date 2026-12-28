#!/bin/sh
# Chats with a real model on both macOS engines, on another Mac, before a release is published:
#   RUNBARE_TEST_HOST=my-mac release/check-mac-engines.sh path/to/runbare-darwin-arm64
#
# The directory holds the binaries to test: bare, bared, bare-shim-hvf and bare-shim-gguf.
# RUNBARE_TEST_HOST is an Apple Silicon Mac reachable by key-based ssh, with about 4 GB of free
# disk and 7 GB of free memory. Everything runs from a temporary folder there on a spare port, so
# an installed runbare is left alone. It downloads about 3 GB, then removes it.
#
# For each engine it checks that the model answers, that the right engine ran, and that the
# engine exits once idle. Any failure, including an unreachable host, exits non-zero.
set -eu

dir="${1:?usage: RUNBARE_TEST_HOST=<ssh host> release/check-mac-engines.sh <dir with binaries>}"
host="${RUNBARE_TEST_HOST:-}"
[ -n "$host" ] || { echo "set RUNBARE_TEST_HOST to an Apple Silicon Mac you can ssh to" >&2; exit 1; }
for bin in bare bared bare-shim-hvf bare-shim-gguf; do
  [ -f "$dir/$bin" ] || { echo "$dir has no $bin" >&2; exit 1; }
done

on_host() { ssh -T -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 "$host" "$@"; }

remote="$(on_host 'mktemp -d /tmp/runbare-check.XXXXXX')" || { echo "can't reach $host over ssh" >&2; exit 1; }
case "$remote" in
  /tmp/runbare-check.??????) ;;
  *) echo "unexpected temporary folder on $host: $remote" >&2; exit 1 ;;
esac
trap 'on_host "rm -rf $remote" || echo "left $remote on $host" >&2' EXIT

echo "Testing both Mac engines on $host"
scp -q -o BatchMode=yes "$dir/bare" "$dir/bared" "$dir/bare-shim-hvf" "$dir/bare-shim-gguf" "$host:$remote/"

on_host "T=$remote bash -s" <<'REMOTE'
set -u
# A small GGUF model, pinned to one revision and checksum.
gguf_url=https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q8_0.gguf
gguf_sha=ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e
sock="$T/data/bared.sock"
daemon=""
curl_pid=""
stop() {
  [ -z "$curl_pid" ] || kill "$curl_pid" 2>/dev/null
  if [ -n "$daemon" ]; then kill "$daemon" 2>/dev/null; wait "$daemon" 2>/dev/null; fi
}
trap stop EXIT
fail() {
  echo "FAILED: $*" >&2
  tail -n 15 "$T/bared.log" >&2 2>/dev/null
  tail -n 15 "$T"/data/run/*/shim.log >&2 2>/dev/null
  exit 1
}
limit() { s="$1"; shift; perl -e 'alarm shift; exec @ARGV' "$s" "$@"; }

port=18100
while lsof -nP -iTCP:$port -sTCP:LISTEN >/dev/null 2>&1; do port=$((port + 1)); done
NO_COLOR=1 "$T/bared" --data-dir "$T/data" --openai-listen "127.0.0.1:$port" --idle-timeout 5 >"$T/bared.log" 2>&1 &
daemon=$!
for _ in $(seq 50); do [ -S "$sock" ] && break; sleep 0.1; done
[ -S "$sock" ] || fail "bared didn't start"

echo "Downloading the test models"
limit 600 curl -fsSL --retry 2 -o "$T/model.gguf" "$gguf_url" &
curl_pid=$!
limit 600 "$T/bare" pull --socket "$sock" qwen3-4b >"$T/pull.log" 2>&1 || { tail -n 3 "$T/pull.log" >&2; fail "bare pull qwen3-4b"; }
wait "$curl_pid" || fail "download of the GGUF test model"
curl_pid=""
[ "$(shasum -a 256 "$T/model.gguf" | cut -d' ' -f1)" = "$gguf_sha" ] || fail "GGUF test model checksum"
"$T/bare" import --socket "$sock" local/release-check --weights "$T/model.gguf" --quant gguf --arch qwen2 >/dev/null \
  || fail "bare import"

check() { # model, engine that should run it
  answer="$(limit 120 "$T/bare" chat --socket "$sock" --no-stats --temperature 0 --max-tokens 30 "$1" \
    "What is the capital of France? Answer in one word." 2>&1)" || fail "$2: $answer"
  case "$answer" in *Paris*) ;; *) fail "$2 gave a wrong answer: $answer" ;; esac
  engine="$(pgrep -P "$daemon")" || fail "$2: no engine is running after the chat"
  ps -o comm= -p "$engine" | grep -q "/$2\$" || fail "$1 ran on $(ps -o comm= -p "$engine"), not $2"
  for _ in $(seq 40); do pgrep -P "$daemon" >/dev/null || break; sleep 1; done
  pgrep -P "$daemon" >/dev/null && fail "$2 was still running after 40 idle seconds"
  echo "ok: $2 answered, then unloaded"
}
check qwen3-4b bare-shim-hvf
check local/release-check bare-shim-gguf
REMOTE
echo "Both Mac engines passed"

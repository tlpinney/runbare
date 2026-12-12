#!/usr/bin/env sh
# runbare installer — https://runbare.dev
# Usage:
#   curl -fsSL https://runbare.dev/install.sh | sh
set -eu

REPO="${RUNBARE_REPO:-tlpinney/runbare}"
INSTALL_DIR="${RUNBARE_INSTALL_DIR:-$HOME/.local/bin}"
LIBEXEC_DIR="${RUNBARE_LIBEXEC_DIR:-$(dirname "$INSTALL_DIR")/libexec/runbare}"
VERSION="${RUNBARE_VERSION:-latest}"

OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH="$(uname -m)"

case "$OS" in
  darwin) OS="darwin" ;;
  linux)  OS="linux" ;;
  *) echo "Unsupported OS: $OS" >&2; exit 1 ;;
esac

case "$ARCH" in
  arm64|aarch64) ARCH="arm64" ;;
  x86_64|amd64)  ARCH="amd64" ;;
  *) echo "Unsupported architecture: $ARCH" >&2; exit 1 ;;
esac

TARGET="${OS}-${ARCH}"
case "$TARGET" in
  darwin-arm64|linux-amd64|linux-arm64) ;;
  *) echo "Unsupported target: $TARGET (supported: darwin-arm64, linux-amd64, linux-arm64)" >&2; exit 1 ;;
esac

if [ "$VERSION" = "latest" ]; then
  BASE_URL="https://github.com/${REPO}/releases/latest/download"
else
  BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
fi

TARBALL="runbare-${TARGET}.tar.gz"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading runbare (${TARGET}) from ${BASE_URL}/${TARBALL}..."
curl -fsSL "${BASE_URL}/${TARBALL}" -o "${TMP_DIR}/${TARBALL}"
curl -fsSL "${BASE_URL}/${TARBALL}.sha256" -o "${TMP_DIR}/${TARBALL}.sha256"

if command -v shasum >/dev/null 2>&1; then
  (cd "$TMP_DIR" && shasum -a 256 -c "${TARBALL}.sha256")
elif command -v sha256sum >/dev/null 2>&1; then
  (cd "$TMP_DIR" && sha256sum -c "${TARBALL}.sha256")
fi

tar -xzf "${TMP_DIR}/${TARBALL}" -C "$TMP_DIR"
mkdir -p "$INSTALL_DIR" "$LIBEXEC_DIR"
# Keep PATH clean: only `bare` lives in INSTALL_DIR; `bared` and shims live in LIBEXEC_DIR
rm -f "${INSTALL_DIR}/bare" "${INSTALL_DIR}/bared" "${INSTALL_DIR}/bare-shim-kvm" "${INSTALL_DIR}/bare-shim-hvf" "${INSTALL_DIR}/bare-shim-inkling2" "${INSTALL_DIR}/bare-shim-qwen4"
cp "${TMP_DIR}/runbare-${TARGET}/bare" "${INSTALL_DIR}/bare"
chmod +x "${INSTALL_DIR}/bare"
for helper in bared bare-shim-kvm bare-shim-hvf bare-shim-inkling2 bare-shim-qwen4; do
  if [ -f "${TMP_DIR}/runbare-${TARGET}/${helper}" ]; then
    rm -f "${LIBEXEC_DIR}/${helper}"
    cp "${TMP_DIR}/runbare-${TARGET}/${helper}" "${LIBEXEC_DIR}/${helper}"
    chmod +x "${LIBEXEC_DIR}/${helper}"
  fi
done

echo ""
echo "Installed runbare (${TARGET}):"
echo "  CLI:     ${INSTALL_DIR}/bare"
echo "  Runtime: ${LIBEXEC_DIR}/"
ls -1 "${LIBEXEC_DIR}/"

case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "Add ${INSTALL_DIR} to your PATH:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac

echo ""
echo "Next steps:"
echo "  bare service install"
echo "  bare pull qwen3-4b"
echo "  bare chat qwen3-4b \"Hello from bare metal!\""

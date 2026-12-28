#!/usr/bin/env bash
set -euo pipefail

# Build a Debian/Ubuntu .deb package for runbare (bare, bared, bare-shim-kvm + systemd service).
#
# Usage:
#   packaging/deb/build-deb.sh <version> <deb_arch> <bin_dir> [out_dir]
#
# Example:
#   packaging/deb/build-deb.sh 0.1.9 arm64 target/release dist

if [ "$#" -lt 3 ]; then
  echo "Usage: $0 <version> <deb_arch: amd64|arm64> <bin_dir> [out_dir]" >&2
  exit 1
fi

VERSION="$1"
ARCH="$2"
BIN_DIR="$3"
OUT_DIR="${4:-dist}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_NAME="runbare"
DEB_FILE="${OUT_DIR}/${PKG_NAME}_${VERSION}_${ARCH}.deb"

STAGE="$(mktemp -d)"
chmod 0755 "$STAGE"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p \
  "$STAGE/DEBIAN" \
  "$STAGE/usr/bin" \
  "$STAGE/usr/lib/systemd/system" \
  "$STAGE/usr/lib/runbare/shims" \
  "$STAGE/etc/default" \
  "$OUT_DIR"

# Install binaries
for bin in bare bared bare-shim-kvm; do
  if [ -f "${BIN_DIR}/${bin}" ]; then
    install -m 0755 "${BIN_DIR}/${bin}" "${STAGE}/usr/bin/${bin}"
    strip "${STAGE}/usr/bin/${bin}" 2>/dev/null || true
  elif [ "$bin" = "bare" ] || [ "$bin" = "bared" ]; then
    echo "error: required binary ${BIN_DIR}/${bin} not found" >&2
    exit 1
  fi
done

# Install systemd unit and default config
install -m 0644 "${SCRIPT_DIR}/bared.service" "${STAGE}/usr/lib/systemd/system/bared.service"
install -m 0644 "${SCRIPT_DIR}/bared.default" "${STAGE}/etc/default/bared"

# Mark /etc/default/bared as a conffile so apt upgrades preserve local settings
cat > "${STAGE}/DEBIAN/conffiles" <<'EOF'
/etc/default/bared
EOF

# Debian control metadata
INSTALLED_KB="$(du -sk "$STAGE" | awk '{print $1}')"
cat > "${STAGE}/DEBIAN/control" <<EOF
Package: ${PKG_NAME}
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: ${ARCH}
Installed-Size: ${INSTALLED_KB}
Maintainer: Travis Pinney <travis.pinney@gmail.com>
Homepage: https://runbare.dev
Depends: libc6
Description: Small, open-source model server for NVIDIA GPUs
 runbare loads a model when you call it, frees the memory when you're done,
 and works with OpenAI, Ollama, and Anthropic clients. The CUDA engine is
 built separately from source: https://github.com/tlpinney/runbare
EOF

# postinst: create dedicated bared system user (with kvm/video/render groups),
# reload systemd, and enable/restart bared when systemd is active
cat > "${STAGE}/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
if [ "$1" = "configure" ]; then
  if ! getent group bared >/dev/null 2>&1; then
    groupadd --system bared >/dev/null 2>&1 || true
  fi
  if ! id -u bared >/dev/null 2>&1; then
    useradd --system \
      --gid bared \
      --home-dir /var/lib/runbare \
      --no-create-home \
      --shell /usr/sbin/nologin \
      --comment "runbare model server" \
      bared >/dev/null 2>&1 || true
  fi
  # Where these groups exist, grant access to KVM, NVIDIA/DRM GPUs, and models
  # downloaded by Ollama's service (for `bare import --from-ollama`)
  for grp in kvm video render ollama; do
    if getent group "$grp" >/dev/null 2>&1; then
      usermod -aG "$grp" bared >/dev/null 2>&1 || true
    fi
  done

  mkdir -p /var/lib/runbare
  chown -R bared:bared /var/lib/runbare

  if [ -d /run/systemd/system ]; then
    systemctl daemon-reload >/dev/null 2>&1 || true
    if systemctl is-enabled bared.service >/dev/null 2>&1; then
      systemctl restart bared.service >/dev/null 2>&1 || true
    else
      systemctl enable --now bared.service >/dev/null 2>&1 || true
    fi
  fi
fi
exit 0
EOF
chmod 0755 "${STAGE}/DEBIAN/postinst"

# prerm: stop service on package removal
cat > "${STAGE}/DEBIAN/prerm" <<'EOF'
#!/bin/sh
set -e
if [ "$1" = "remove" ] && [ -d /run/systemd/system ]; then
  systemctl stop bared.service >/dev/null 2>&1 || true
  systemctl disable bared.service >/dev/null 2>&1 || true
fi
exit 0
EOF
chmod 0755 "${STAGE}/DEBIAN/prerm"

# postrm: reload systemd after removal
cat > "${STAGE}/DEBIAN/postrm" <<'EOF'
#!/bin/sh
set -e
if [ -d /run/systemd/system ]; then
  systemctl daemon-reload >/dev/null 2>&1 || true
fi
exit 0
EOF
chmod 0755 "${STAGE}/DEBIAN/postrm"

dpkg-deb --build --root-owner-group "$STAGE" "$DEB_FILE"
echo "Built ${DEB_FILE}"

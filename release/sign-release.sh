#!/bin/sh
# Signs, notarizes, and publishes a draft release made by .github/workflows/release.yml:
#   release/sign-release.sh v0.1.8
#
# Downloads the draft's archives and SHA256SUMS and checks every archive against it.
# For macOS (darwin-arm64), builds the open-source `bare-shim-hvf` from `engines/qwen3_hvf`
# if not already in the archive, signs all open-source binaries (`bare`, `bared`,
# `bare-shim-hvf`, `bare-shim-gguf`) with the maintainer's Developer ID, notarizes them with Apple via notarytool, repackages
# the tarball, updates SHA256SUMS + runbare-darwin-arm64.tar.gz.sha256, signs SHA256SUMS
# with the maintainer's SSH key (namespace runbare-release), verifies against both
# signing/allowed_signers and GitHub's ssh_signing_keys, uploads, and publishes the release.
#
# Before notarizing, the signed binaries must answer with a real model on both engines on another
# Mac: set RUNBARE_TEST_HOST to its ssh name (see release/check-mac-engines.sh). To publish without
# that check, set RUNBARE_SKIP_ENGINE_CHECK=1.
#
# CI never holds a signing key or Apple credentials.
set -eu

tag="${1:?usage: release/sign-release.sh vX.Y.Z[-pre]}"
repo="tlpinney/runbare"
namespace="runbare-release"
signer="tlpinney"
key="${RUNBARE_SIGNING_KEY:-$HOME/.ssh/id_ed25519}"
identity="${RUNBARE_CODESIGN_IDENTITY:-Developer ID Application: Travis Pinney (7LATDFKMRT)}"
notary_profile="${RUNBARE_NOTARY_PROFILE:-skycast-notary}"

root="$(cd "$(dirname "$0")/.." && pwd)"
tmp="$(mktemp -d)"
cleanup() {
  rm -rf "$tmp"
}
trap cleanup EXIT

if [ "${RUNBARE_SKIP_ENGINE_CHECK:-}" != 1 ] && [ -z "${RUNBARE_TEST_HOST:-}" ]; then
  echo "set RUNBARE_TEST_HOST to a Mac to test the engines on, or RUNBARE_SKIP_ENGINE_CHECK=1 to skip" >&2
  exit 1
fi

draft="$(gh release view "$tag" --repo "$repo" --json isDraft --jq .isDraft)"
[ "$draft" = true ] || { echo "$tag is not a draft release; refusing to change it" >&2; exit 1; }

gh release download "$tag" --repo "$repo" --dir "$tmp" --pattern '*.tar.gz' --pattern '*.deb' --pattern SHA256SUMS
(cd "$tmp" && shasum -a 256 -c SHA256SUMS)

upload=""
archive="$tmp/runbare-darwin-arm64.tar.gz"
if [ -e "$archive" ]; then
  [ "$(uname)" = Darwin ] || { echo "signing the macOS binaries needs a Mac" >&2; exit 1; }
  name="runbare-darwin-arm64"
  work="$tmp/macos"
  mkdir -p "$work"
  tar xzf "$archive" -C "$work"

  # Build & bundle open-source Apple Silicon engines if not already in the archive
  if [ ! -f "$work/$name/bare-shim-hvf" ] && [ -d "$root/engines/qwen3_hvf" ]; then
    echo "Building open-source bare-shim-hvf from engines/qwen3_hvf"
    make -C "$root/engines/qwen3_hvf" build/bare-shim-hvf
    cp "$root/engines/qwen3_hvf/build/bare-shim-hvf" "$work/$name/bare-shim-hvf"
    strip -x "$work/$name/bare-shim-hvf"
    chmod +x "$work/$name/bare-shim-hvf"
  fi
  if [ ! -f "$work/$name/bare-shim-gguf" ] && [ -d "$root/engines/gguf_metal" ]; then
    echo "Building open-source bare-shim-gguf from engines/gguf_metal"
    make -C "$root/engines/gguf_metal" build/bare-shim-gguf
    cp "$root/engines/gguf_metal/build/bare-shim-gguf" "$work/$name/bare-shim-gguf"
    strip -x "$work/$name/bare-shim-gguf"
    chmod +x "$work/$name/bare-shim-gguf"
  fi

  for bin_name in bare bared bare-shim-hvf bare-shim-gguf; do
    bin="$work/$name/$bin_name"
    [ -f "$bin" ] || continue
    echo "Signing $bin_name as $identity"
    if [ "$bin_name" = "bare-shim-hvf" ]; then
      codesign --force --options runtime --timestamp \
        --entitlements "$root/engines/qwen3_hvf/entitlements.plist" \
        --sign "$identity" "$bin"
    else
      codesign --force --options runtime --timestamp \
        --sign "$identity" "$bin"
    fi
    codesign --verify --strict --verbose=2 "$bin"
  done

  if [ "${RUNBARE_SKIP_ENGINE_CHECK:-}" = 1 ]; then
    echo "WARNING: publishing without testing the Mac engines (RUNBARE_SKIP_ENGINE_CHECK=1)" >&2
  else
    "$root/release/check-mac-engines.sh" "$work/$name"
  fi

  echo "Notarizing $name with keychain profile $notary_profile (this can take a couple minutes)"
  ditto -c -k --keepParent "$work/$name" "$work/notarize.zip"
  xcrun notarytool submit "$work/notarize.zip" --keychain-profile "$notary_profile" --wait \
    --output-format json > "$work/notary.json"
  status="$(sed -n 's/.*"status" *: *"\([^"]*\)".*/\1/p' "$work/notary.json")"
  if [ "$status" != Accepted ]; then
    cat "$work/notary.json" >&2
    echo "notarization $status; details: xcrun notarytool log <id> --keychain-profile $notary_profile" >&2
    exit 1
  fi
  echo "Notarized: $(sed -n 's/.*"id" *: *"\([^"]*\)".*/\1/p' "$work/notary.json")"

  rm "$archive"
  (cd "$work" && COPYFILE_DISABLE=1 tar czf "$archive" "$name")
  (cd "$tmp" && shasum -a 256 "$name.tar.gz" > "$name.tar.gz.sha256" \
    && grep -v "  $name.tar.gz\$" SHA256SUMS > SHA256SUMS.new \
    && cat "$name.tar.gz.sha256" >> SHA256SUMS.new && mv SHA256SUMS.new SHA256SUMS)
  upload="$upload $archive $tmp/$name.tar.gz.sha256"
  rm -rf "$work"
fi

(cd "$tmp" && shasum -a 256 -c SHA256SUMS)

echo "Signing SHA256SUMS for $tag with $key"
ssh-keygen -Y sign -f "$key" -n "$namespace" "$tmp/SHA256SUMS"
ssh-keygen -Y verify -f "$root/signing/allowed_signers" -I "$signer" -n "$namespace" \
  -s "$tmp/SHA256SUMS.sig" < "$tmp/SHA256SUMS"
gh api "users/$signer/ssh_signing_keys" --jq ".[].key | \"$signer namespaces=\\\"$namespace\\\" \" + ." > "$tmp/github_signers"
ssh-keygen -Y verify -f "$tmp/github_signers" -I "$signer" -n "$namespace" \
  -s "$tmp/SHA256SUMS.sig" < "$tmp/SHA256SUMS"

# shellcheck disable=SC2086
gh release upload "$tag" $upload "$tmp/SHA256SUMS" "$tmp/SHA256SUMS.sig" --repo "$repo" --clobber
gh release edit "$tag" --repo "$repo" --draft=false
echo "Published $tag: https://github.com/$repo/releases/tag/$tag"

#!/bin/sh
# Signs, notarizes, and publishes a draft release made by .github/workflows/release.yml:
#   release/sign-release.sh v0.1.8
#
# Downloads the draft's archives and SHA256SUMS and checks every archive against it.
# For macOS (darwin-arm64), bundles local Apple Silicon shims (bare-shim-hvf,
# bare-shim-inkling2) if present in $RUNBARE_SHIMS_DIR (default ~/.local/libexec/runbare),
# signs all binaries with the maintainer's Developer ID (preserving com.apple.security.hypervisor
# on bare-shim-hvf), notarizes them with Apple via notarytool, repackages the tarball,
# updates SHA256SUMS + runbare-darwin-arm64.tar.gz.sha256, signs SHA256SUMS with the
# maintainer's SSH key (namespace runbare-release), verifies against both
# signing/allowed_signers and GitHub's ssh_signing_keys, uploads, and publishes the release.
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
shims_dir="${RUNBARE_SHIMS_DIR:-$HOME/.local/libexec/runbare}"

root="$(cd "$(dirname "$0")/.." && pwd)"
tmp="$(mktemp -d)"
cleanup() {
  rm -rf "$tmp"
}
trap cleanup EXIT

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

  # Bundle Apple Silicon shims if present locally and not already in the archive
  for shim in bare-shim-hvf bare-shim-inkling2; do
    if [ ! -f "$work/$name/$shim" ] && [ -f "$shims_dir/$shim" ]; then
      echo "Bundling $shim from $shims_dir"
      cp "$shims_dir/$shim" "$work/$name/$shim"
      chmod +x "$work/$name/$shim"
    fi
  done

  for bin_name in bare bared bare-archive bare-shim-hvf bare-shim-inkling2; do
    bin="$work/$name/$bin_name"
    [ -f "$bin" ] || continue
    echo "Signing $bin_name as $identity"
    if [ "$bin_name" = "bare-shim-hvf" ]; then
      codesign --force --options runtime --timestamp \
        --entitlements "$root/release/hvf.entitlements" \
        --sign "$identity" "$bin"
    else
      codesign --force --options runtime --timestamp \
        --sign "$identity" "$bin"
    fi
    codesign --verify --strict --verbose=2 "$bin"
  done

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

linux_amd64_shims_dir="${RUNBARE_LINUX_AMD64_SHIMS_DIR:-$HOME/.local/libexec/runbare-linux-amd64}"
linux_archive="$tmp/runbare-linux-amd64.tar.gz"
if [ -e "$linux_archive" ] && [ -d "$linux_amd64_shims_dir" ]; then
  name="runbare-linux-amd64"
  work="$tmp/linux-amd64"
  mkdir -p "$work"
  tar xzf "$linux_archive" -C "$work"
  bundled=0
  for shim in bare-shim-qwen4; do
    if [ ! -f "$work/$name/$shim" ] && [ -f "$linux_amd64_shims_dir/$shim" ]; then
      echo "Bundling $shim from $linux_amd64_shims_dir into $name"
      cp "$linux_amd64_shims_dir/$shim" "$work/$name/$shim"
      chmod +x "$work/$name/$shim"
      bundled=1
    fi
  done
  if [ "$bundled" = 1 ]; then
    rm "$linux_archive"
    (cd "$work" && COPYFILE_DISABLE=1 tar czf "$linux_archive" "$name")
    (cd "$tmp" && shasum -a 256 "$name.tar.gz" > "$name.tar.gz.sha256" \
      && grep -v "  $name.tar.gz\$" SHA256SUMS > SHA256SUMS.new \
      && cat "$name.tar.gz.sha256" >> SHA256SUMS.new && mv SHA256SUMS.new SHA256SUMS)
    upload="$upload $linux_archive $tmp/$name.tar.gz.sha256"
  fi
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

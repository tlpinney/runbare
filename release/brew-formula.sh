#!/bin/sh
# Writes the Homebrew formula for a published runbare release from its signed SHA256SUMS:
#   release/brew-formula.sh v0.1.7 [path/to/homebrew-tap]
# Verifies SHA256SUMS.sig against signing/allowed_signers before updating Formula/runbare.rb.
set -eu

tag="${1:?usage: release/brew-formula.sh vX.Y.Z [tap dir]}"
version="${tag#v}"
root="$(cd "$(dirname "$0")/.." && pwd)"
tap="${2:-$root/../homebrew-tap}"
repo="tlpinney/runbare"
[ -d "$tap/Formula" ] || { echo "no Formula/ in $tap (pass the homebrew-tap checkout)" >&2; exit 1; }

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
gh release download "$tag" --repo "$repo" --dir "$tmp" --pattern SHA256SUMS --pattern SHA256SUMS.sig
ssh-keygen -Y verify -f "$root/signing/allowed_signers" -I tlpinney -n runbare-release \
  -s "$tmp/SHA256SUMS.sig" < "$tmp/SHA256SUMS"

sum() {
  s="$(grep "  runbare-$1.tar.gz\$" "$tmp/SHA256SUMS" | cut -d' ' -f1)"
  [ -n "$s" ] || { echo "SHA256SUMS has no $1 archive" >&2; exit 1; }
  printf '%s' "$s"
}
mac="$(sum darwin-arm64)"
linux_arm="$(sum linux-arm64)"
linux_x86="$(sum linux-amd64)"
base="https://github.com/$repo/releases/download/$tag"

cat > "$tap/Formula/runbare.rb" <<RUBY
class Runbare < Formula
  desc "Bare-metal LLM micro-VM runtime for Apple Silicon (Metal/HVF) and Linux (/dev/kvm)"
  homepage "https://github.com/$repo"
  version "$version"
  license any_of: ["MIT", "Apache-2.0"]

  # On macOS (Apple Silicon), all binaries are signed with the maintainer's Developer ID
  # and notarized by Apple. SHA-256s match the release's maintainer-signed SHA256SUMS.
  on_macos do
    on_arm do
      url "$base/runbare-darwin-arm64.tar.gz"
      sha256 "$mac"
    end
  end

  on_linux do
    on_arm do
      url "$base/runbare-linux-arm64.tar.gz"
      sha256 "$linux_arm"
    end
    on_intel do
      url "$base/runbare-linux-amd64.tar.gz"
      sha256 "$linux_x86"
    end
  end

  livecheck do
    url :stable
    strategy :github_latest
  end

  def install
    bin.install "bare"
    runtime_dir = libexec/"runbare"
    runtime_dir.mkpath
    %w[bared bare-shim-hvf bare-shim-inkling2 bare-shim-kvm].each do |helper|
      runtime_dir.install helper if File.exist?(helper)
    end
    generate_completions_from_executable(bin/"bare", "completions")
  end

  def caveats
    <<~EOS
      To install and start the background daemon (bared):
        bare service install
        bare pull qwen3-4b
        bare bench qwen3-4b
    EOS
  end

  test do
    assert_match "bare #{version}", shell_output("#{bin}/bare --version")
    assert_predicate libexec/"runbare/bared", :executable?
  end
end
RUBY
echo "Wrote $tap/Formula/runbare.rb for $tag; check with: brew audit --strict --formula $tap/Formula/runbare.rb"

#!/bin/sh
# Runs one Mac job of our GitHub workflows on our own Mac, for when GitHub has no Macs free:
#   release/backup-mac.sh setup admin@mac   once: create the runbare-ci account on that Mac
#   release/backup-mac.sh on [run id]       run one Mac job there, then switch back to GitHub's Macs
#   release/backup-mac.sh off               switch back by hand, if `on` was cut off
#   release/backup-mac.sh status
#
# Set RUNBARE_BACKUP_MAC to the account's ssh name, e.g. runbare-ci@mac. With a run id, `on` also
# restarts that run's failed or cancelled jobs. Turn it on once per Mac job.
#
# This repository is public, so while the Mac is connected only collaborators can open pull requests
# and every outside contributor's workflow needs approval. `on` puts both settings back when the job
# ends, after an hour, or on Ctrl-C. The Mac takes a single job in a new directory, deleted afterwards,
# and its hostname is kept out of the public logs.
#
# To remove the account: sudo sysadminctl -deleteUser runbare-ci
set -eu

repo="tlpinney/runbare"
label="backup-mac"
account="runbare-ci"
max_seconds=3600
state="${XDG_STATE_HOME:-$HOME/.local/state}/runbare/backup-mac"

die() {
  echo "$*" >&2
  exit 1
}

need_host() {
  host="${RUNBARE_BACKUP_MAC:-}"
  [ -n "$host" ] || die "set RUNBARE_BACKUP_MAC to the ssh name of the $account account on the backup Mac"
}

pr_policy() { gh api "repos/$repo" --jq .pull_request_creation_policy; }
fork_policy() { gh api "repos/$repo/actions/permissions/fork-pr-contributor-approval" --jq .approval_policy; }
set_pr_policy() { gh api -X PATCH "repos/$repo" -f pull_request_creation_policy="$1" --silent; }
set_fork_policy() {
  gh api -X PUT "repos/$repo/actions/permissions/fork-pr-contributor-approval" -f approval_policy="$1" --silent
}
runner_ids() { gh api "repos/$repo/actions/runners" --jq ".runners[] | select(.name == \"$label\") | .id"; }
mac_runner() { gh api "repos/$repo/actions/variables" --jq '.variables[] | select(.name == "MAC_RUNNER") | .value'; }

status() {
  runner="$(mac_runner)"
  echo "Mac jobs run on:       ${runner:-GitHub (macos-15)}"
  echo "Backup Mac connected:  $([ -n "$(runner_ids)" ] && echo yes || echo no)"
  echo "Who can open PRs:      $(pr_policy)"
  echo "Approval for outsiders: $(fork_policy)"
}

# Runs on the backup Mac. Reads the one-job runner config from stdin, so it never shows up in `ps`.
# shellcheck disable=SC2016
remote_job='
set -eu
umask 077
url="$1" sha="$2" max="$3"
IFS= read -r jit
job="$(mktemp -d "$HOME/job.XXXXXX")"
pidfile="$HOME/backup-mac.pid"
runner="" timer=""
cleanup() {
  trap "" HUP INT TERM
  exec 2>/dev/null
  [ -z "$timer" ] || kill -KILL -- "-$timer" 2>/dev/null || true
  if [ -n "$runner" ]; then
    kill -TERM -- "-$runner" 2>/dev/null || true
    sleep 2
    kill -KILL -- "-$runner" 2>/dev/null || true
  fi
  rm -rf "$job" "$pidfile"
}
trap cleanup EXIT
trap "exit 143" HUP INT TERM
echo $$ > "$pidfile"
cd "$job"
curl -fsSL --proto "=https" --retry 3 -o runner.tar.gz "$url"
echo "$sha  runner.tar.gz" | shasum -a 256 -c - >/dev/null
tar xzf runner.tar.gz
rm runner.tar.gz
# The runner prints the hostname in the public job log. Give it another name.
cat > hide.c <<C
#include <string.h>
#include <unistd.h>
static int name(char *buf, size_t len) { strlcpy(buf, "backup-mac", len); return 0; }
__attribute__((used, section("__DATA,__interpose")))
static struct { const void *to, *from; } hide = { (void *)name, (void *)gethostname };
C
/usr/bin/clang -dynamiclib -o hide.dylib hide.c
mkdir tmp
set -m
(sleep "$max"; kill -TERM $$) >/dev/null 2>&1 &
timer=$!
env -i HOME="$job" TMPDIR="$job/tmp" USER="$(id -un)" LOGNAME="$(id -un)" SHELL=/bin/bash LANG=en_US.UTF-8 \
  PATH=/usr/bin:/bin:/usr/sbin:/sbin ACTIONS_RUNNER_INPUT_JITCONFIG="$jit" /bin/sh -c \
  "DYLD_INSERT_LIBRARIES=\"\$HOME/hide.dylib\" exec bin/Runner.Listener run" >runner.log 2>&1 </dev/null &
runner=$!
set +m
unset jit
code=0
wait "$runner" || code=$?
grep -E "Running job|completed with result" runner.log || true
[ "$code" = 0 ] || tail -n 5 runner.log
exit "$code"
'

# Runs a script on an ssh host: remote [ssh options] host script [arguments]. The script keeps stdin.
remote() {
  tty=""
  if [ "$1" = -t ]; then
    tty=-t
    shift
  fi
  dest="$1"
  code="$(printf '%s' "$2" | base64 | tr -d '\n')"
  shift 2
  args=""
  for a in "$@"; do
    args="$args '$(printf '%s' "$a" | sed "s/'/'\\\\''/g")'"
  done
  # shellcheck disable=SC2029,SC2086
  ssh $tty "$dest" "/bin/sh -c \"\$(printf %s $code | base64 -D)\" $label$args"
}

off() {
  need_host
  current="$(mac_runner)"
  if [ -n "$current" ]; then
    gh variable delete MAC_RUNNER --repo "$repo"
  fi
  # shellcheck disable=SC2016
  remote "$host" 'f="$HOME/backup-mac.pid"; if [ -f "$f" ]; then kill -TERM "$(cat "$f")" 2>/dev/null || true; fi' ||
    echo "couldn't reach the backup Mac; disconnecting it on GitHub only" >&2
  # GitHub refuses to remove a runner that is still finishing a job, so try for a minute.
  tries=0
  while :; do
    ids="$(runner_ids)" || die "couldn't check the runners, so pull requests stay limited; run '$0 off' again"
    [ -n "$ids" ] || break
    for id in $ids; do
      gh api -X DELETE "repos/$repo/actions/runners/$id" --silent 2>/dev/null || true
    done
    tries=$((tries + 1))
    [ "$tries" -lt 12 ] || die "the backup Mac is still connected, so pull requests stay limited; run '$0 off' again"
    sleep 5
  done
  old_pr=all
  old_fork=first_time_contributors
  if [ -f "$state" ]; then
    read -r old_pr old_fork < "$state"
  fi
  set_fork_policy "$old_fork"
  set_pr_policy "$old_pr"
  rm -f "$state"
  status
}

on() {
  need_host
  run="${1:-}"
  current="$(mac_runner)$(runner_ids)"
  [ ! -f "$state" ] && [ -z "$current" ] || die "already on; run '$0 off' first"
  forks="$(gh pr list --repo "$repo" --limit 1000 --json isCrossRepository --jq 'map(select(.isCrossRepository)) | length')"
  [ "$forks" = 0 ] || die "$forks open pull request(s) from forks; close them first"
  # shellcheck disable=SC2016
  remote "$host" 'test "$(id -un)" = "$1" && test -x /usr/bin/clang' "$account" ||
    die "can't use $host; run '$0 setup' first"
  asset="$(gh api repos/actions/runner/releases/latest \
    --jq '.assets[] | select(.name | test("^actions-runner-osx-arm64-[0-9.]+\\.tar\\.gz$")) | .browser_download_url + " " + .digest')"
  url="${asset% *}"
  sha="${asset#* sha256:}"
  [ "${#sha}" = 64 ] || die "GitHub gave no checksum for the runner"

  old="$(pr_policy) $(fork_policy)"
  mkdir -p "$(dirname "$state")"
  echo "$old" > "$state"
  trap 'exit 130' HUP INT TERM
  trap 'off' EXIT
  set_fork_policy all_external_contributors
  set_pr_policy collaborators_only
  [ "$(pr_policy) $(fork_policy)" = "collaborators_only all_external_contributors" ] ||
    die "couldn't limit pull requests; not connecting the backup Mac"

  jit="$(gh api -X POST "repos/$repo/actions/runners/generate-jitconfig" -f name="$label" \
    -F runner_group_id=1 -f 'labels[]=self-hosted' -f "labels[]=$label" -f work_folder=work --jq .encoded_jit_config)"
  gh variable set MAC_RUNNER --repo "$repo" --body "$label"
  if [ -n "$run" ]; then
    gh run rerun "$run" --repo "$repo" --failed
  fi
  echo "The next Mac job runs on the backup Mac. Waiting up to $((max_seconds / 60)) minutes..."
  printf '%s\n' "$jit" | remote "$host" "$remote_job" "$url" "$sha" "$max_seconds"
}

# Runs on the backup Mac as an admin. The account gets its own group, because Mac home directories
# are readable by "staff", the group new accounts normally join.
# shellcheck disable=SC2016
remote_setup='
set -eu
account="$1" key="$2" me="$HOME"
if id "$account" >/dev/null 2>&1; then
  echo "$account already exists" >&2
  exit 1
fi
echo "Creating the $account account. sudo will ask for your password on this Mac."
sudo -v
sudo dseditgroup -o create "$account"
gid="$(dscl . -read "/Groups/$account" PrimaryGroupID | cut -d" " -f2)"
sudo sysadminctl -addUser "$account" -fullName "runbare CI" -GID "$gid" -shell /bin/bash \
  -home "/Users/$account" -password "$(openssl rand -hex 32)"
sudo dscl . -create "/Users/$account" IsHidden 1
sudo mkdir -p "/Users/$account/.ssh"
echo "restrict $key" | sudo tee "/Users/$account/.ssh/authorized_keys" >/dev/null
sudo chown -R "$account:$account" "/Users/$account"
sudo chmod -R go= "/Users/$account"
if dscl . -read /Groups/com.apple.access_ssh >/dev/null 2>&1; then
  sudo dseditgroup -o edit -a "$account" -t user com.apple.access_ssh
fi
if sudo -u "$account" ls "$me" >/dev/null 2>&1; then
  echo "WARNING: $account can read $me. Do not use it until that is fixed." >&2
  exit 1
fi
if dseditgroup -o checkmember -m "$account" admin >/dev/null 2>&1; then
  echo "WARNING: $account is an admin. Do not use it until that is fixed." >&2
  exit 1
fi
echo "Done. $account is not an admin and cannot open $me."
'

setup() {
  admin="${1:?usage: $0 setup admin@mac}"
  key="$(cat "${RUNBARE_BACKUP_MAC_KEY:-$HOME/.ssh/id_ed25519.pub}")"
  remote -t "$admin" "$remote_setup" "$account" "$key"
  echo "Now set RUNBARE_BACKUP_MAC=$account@${admin#*@}"
}

case "${1:-}" in
  setup) setup "${2:-}" ;;
  on) on "${2:-}" ;;
  off) off ;;
  status) status ;;
  *) die "usage: $0 setup admin@mac | on [run id] | off | status" ;;
esac

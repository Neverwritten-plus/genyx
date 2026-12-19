#!/usr/bin/env bash
# Point the git remote at the GENYX slug, keeping the legacy slug working.
#
# The repository was renamed from `Neverwritten-plus/honey` to
# `Neverwritten-plus/genyx`. GitHub redirects the old clone URL to the new one
# for a while, but the remote should carry the current name so that a fresh
# `git clone` prints `genyx` and not the old slug.
#
# This script is safe to run at any time:
#
#   - If the new slug exists, `origin` is set to it.
#   - If only the old slug still exists (the rename has not happened yet, or
#     the network is unavailable), `origin` is left alone and the script
#     reports what it found.
#
# It never deletes a remote, never rewrites history, and never touches tags.
#
# Usage:
#   scripts/sync_remote.sh            # check and update
#   scripts/sync_remote.sh --check    # report only, change nothing

set -euo pipefail

NEW_SLUG="Neverwritten-plus/genyx"
OLD_SLUG="Neverwritten-plus/honey"
NEW_URL="https://github.com/${NEW_SLUG}.git"
OLD_URL="https://github.com/${OLD_SLUG}.git"

CHECK_ONLY=0
if [ "${1:-}" = "--check" ]; then
  CHECK_ONLY=1
fi

cd "$(dirname "$0")/.."

# Ask GitHub which slugs answer. A missing token is not an error here: an
# unauthenticated request still distinguishes 200 from 404 for public repos.
probe() {
  local slug="$1"
  local code
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 15 \
    "https://api.github.com/repos/${slug}" || echo "000")
  printf '%s %s\n' "$slug" "$code"
}

printf 'Probing GitHub for the canonical slug...\n'
NEW_STATE=$(probe "$NEW_SLUG")
OLD_STATE=$(probe "$OLD_SLUG")
printf '  %s -> %s\n' $NEW_STATE
printf '  %s -> %s\n' $OLD_STATE

new_code=$(printf '%s' "$NEW_STATE" | awk '{print $2}')
old_code=$(printf '%s' "$OLD_STATE" | awk '{print $2}')

if [ "$new_code" = "200" ]; then
  printf 'The rename is live: %s exists.\n' "$NEW_SLUG"
  if [ "$CHECK_ONLY" = "1" ]; then
    printf 'Check only. Remote left unchanged.\n'
    exit 0
  fi
  git remote set-url origin "$NEW_URL"
  printf 'origin -> %s\n' "$NEW_URL"
  exit 0
fi

if [ "$old_code" = "200" ]; then
  printf 'The rename has not happened yet: %s still answers.\n' "$OLD_SLUG"
  printf 'Keeping the current remote. The legacy slug resolves to the same\n'
  printf 'repository, so clones and fetches keep working.\n'
  if [ "$CHECK_ONLY" = "1" ]; then
    exit 0
  fi
  exit 0
fi

printf 'Neither slug answered (network down, or the repository is private).\n' >&2
printf 'Leaving the remote untouched. The legacy URL %s still works for\n' "$OLD_URL" >&2
printf 'cloning as long as GitHub keeps the redirect.\n' >&2
exit 1

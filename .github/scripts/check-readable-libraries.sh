#!/usr/bin/env bash
# The one shared-library read check, run by recipe-images.yml on a freshly built
# image and by published-images-check.yml on every already-published image.
#
# The platform runs a workload as 10001:10001, whatever USER the Dockerfile ends
# with, so that is the user that must read every shared library: one the image
# leaves root-only (a helper linked into a mkstemp file is 0711) fails dlopen with
# EACCES only on a Spark. Directories that user cannot enter make find exit 1; only
# listed files fail. An image without find (exit 127; tessera) cannot be checked.
#
# usage: check-readable-libraries.sh IMAGE   (PODMAN overrides the default "sudo podman")
# stdout: the unreadable library paths, one per line.
# Exit 0: none; 1: some are listed; 3: not checked (no find); other: the probe failed.
set -uo pipefail
image=${1:?usage: check-readable-libraries.sh IMAGE}
read -r -a podman <<<"${PODMAN:-sudo podman}"
probe=0
errors=$(mktemp)
trap 'rm -f "$errors"' EXIT
# find's permission-denied noise is expected; anything else on stderr is shown
# when the probe itself fails.
unreadable=$("${podman[@]}" run --rm --user 10001:10001 --entrypoint find "$image" \
  / -xdev -path /root -prune -o -type f -name '*.so*' ! -readable -print 2>"$errors") || probe=$?
if [ "$probe" -eq 127 ]; then
  echo "::notice::image $image has no find: shared-library read check skipped" >&2
  exit 3
elif [ -n "$unreadable" ]; then
  printf '%s\n' "$unreadable"
  exit 1
elif [ "$probe" -gt 1 ]; then
  grep -v '^find: ' "$errors" >&2 || true
  exit "$probe"
fi

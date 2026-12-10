#!/usr/bin/env bash
# Free runner disk and point podman's storage at /var/lib/vonk (recipe-images.yml
# build jobs, published-images-check.yml). Exports WORK to later steps.
set -euo pipefail
sudo rm -rf /usr/share/dotnet /opt/ghc /usr/local/.ghcup /usr/local/lib/android \
  /opt/hostedtoolcache /usr/local/share/boost /usr/share/swift \
  /usr/local/share/powershell /usr/local/lib/node_modules /opt/microsoft \
  /opt/google /usr/lib/jvm || true
sudo docker system prune -af >/dev/null 2>&1 || true
work=/var/lib/vonk
sudo mkdir -p "$work/storage" "$work/tmp"
printf '[storage]\ndriver = "overlay"\ngraphroot = "%s/storage"\nrunroot = "/run/containers/storage"\n' "$work" \
  | sudo tee /etc/containers/storage.conf >/dev/null
echo "WORK=$work" >> "$GITHUB_ENV"

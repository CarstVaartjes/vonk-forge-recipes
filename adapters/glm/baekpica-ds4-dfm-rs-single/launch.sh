#!/usr/bin/env bash
# One weight owner and one worker, as the creator's record runs them (docs/models/glm53-uncensored.md):
# ds4_weight_server uploads the model once into a raw VMM owner, ds4-server imports it over the broker
# socket. The recipe's arguments are the worker's; the owner reads the model path from `--model`.
# The creator's systemd host guard is the platform's host memory guard here and is left out.
# Either process ending ends the other, worker first, and the launcher exits with the first one's status.
set -euo pipefail

work=/tmp/ds4-glm53
ready_seconds=${DS4_OWNER_READY_SECONDS:-3600}
model=
args=("$@")
for ((i = 0; i + 1 < ${#args[@]}; i++)); do
  [[ ${args[i]} == --model ]] && model=${args[i + 1]}
done
if [[ -z $model ]]; then
  echo "ds4-launch: the worker arguments name no --model" >&2
  exit 2
fi

# A manifest or socket of an earlier start would pass the readiness wait at once.
rm -rf "$work"
mkdir -p "$work"

/opt/vonk/bin/ds4-weight-server --base "$model" --backend vmm --scope base \
  --manifest "$work/weights.manifest" --broker-socket "$work/broker.sock" \
  --reserve-gb 24 --copy-chunk-mb 64 \
  --no-repack-iq2-aligned --no-repack-q2k-aligned --no-repack-q8-aligned &
owner=$!
worker=

stop() {
  if [[ -n $worker ]]; then
    kill -TERM "$worker" 2>/dev/null || true
    wait "$worker" 2>/dev/null || true
  fi
  kill -TERM "$owner" 2>/dev/null || true
  wait "$owner" 2>/dev/null || true
}
trap 'stop; exit 143' TERM INT

echo "ds4-launch: waiting up to ${ready_seconds}s for the weight owner (manifest and broker socket)" >&2
deadline=$((SECONDS + ready_seconds))
until [[ -e $work/weights.manifest && -S $work/broker.sock ]]; do
  if ! kill -0 "$owner" 2>/dev/null; then
    status=0
    wait "$owner" || status=$?
    echo "ds4-launch: the weight owner exited with status $status before it was ready" >&2
    exit "$((status == 0 ? 1 : status))"
  fi
  if ((SECONDS >= deadline)); then
    echo "ds4-launch: the weight owner was not ready after ${ready_seconds}s" >&2
    stop
    exit 1
  fi
  sleep 1
done

DS4_WEIGHT_RESIDENCY_BASE=eager \
  DS4_CUDA_WEIGHT_IPC_MANIFEST="$work/weights.manifest" \
  DS4_CUDA_WEIGHT_IPC_SCOPE=base \
  /opt/vonk/bin/ds4-serve "$@" &
worker=$!

status=0
wait -n "$owner" "$worker" || status=$?
echo "ds4-launch: a process ended with status $status; stopping the other" >&2
stop
exit "$status"

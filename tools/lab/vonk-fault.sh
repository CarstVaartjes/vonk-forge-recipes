#!/bin/bash
# vonk-fault: a lab-only fault injector for the sweep's fault trials (tools/sweep-recipes fault).
#
#   vonk-fault partition-links SECONDS        both fabric links of this Spark down
#   vonk-fault pause TARGET SECONDS           docker pause of one vonk workload container
#
# TARGET is a vonk-* container name or the run id the fleet shows (its ai.vonkforge.run-id
# label); the container must be managed by Vonk Forge (ai.vonkforge.managed=true). SECONDS
# is a whole number from 1 to 300. Each call schedules its own restore first, as a transient
# systemd timer that outlives this shell, ssh, the agent and the Controller, and only then
# injects; a failed injection restores at once. One fault at a time: a call is refused while
# a restore is still pending. A reboot restores everything too (nothing here persists).
#
# Not part of any package. The owner installs it by hand on a lab Spark, root-owned, with a
# sudoers line for this one path (AGENTS.md, "Owner windows: soak and fault trials"). Without
# it the sweep runs this same file with the owner's own sudo, typed in the terminal.
set -euo pipefail

readonly LINKS=(enp1s0f1np1 enP2p1s0f1np1)
readonly MAXIMUM_SECONDS=300
readonly UNIT_PREFIX=vonk-fault-restore

usage() {
    echo "usage: vonk-fault partition-links SECONDS | vonk-fault pause TARGET SECONDS" >&2
    exit 2
}

seconds_arg() {
    if ! [[ $1 =~ ^[1-9][0-9]{0,2}$ ]] || (($1 > MAXIMUM_SECONDS)); then
        echo "vonk-fault: SECONDS must be 1 to $MAXIMUM_SECONDS" >&2
        exit 2
    fi
}

kind=${1:-}
case $kind in
    partition-links)
        [[ $# -eq 2 ]] || usage
        seconds=$2
        seconds_arg "$seconds"
        ;;
    pause)
        [[ $# -eq 3 ]] || usage
        target=$2
        seconds=$3
        [[ $target =~ ^vonk-[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$ || $target =~ ^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$ ]] ||
            { echo "vonk-fault: TARGET must be a vonk-* container name or a run id" >&2; exit 2; }
        seconds_arg "$seconds"
        ;;
    *) usage ;;
esac

[[ $(id -u) -eq 0 ]] || { echo "vonk-fault: run it as root (sudo)" >&2; exit 1; }
pending=$(systemctl list-units --all --plain --no-legend "$UNIT_PREFIX-*")
if [[ -n $pending ]]; then
    echo "vonk-fault: a fault is still active (its restore is pending); try after it" >&2
    exit 1
fi

unit="$UNIT_PREFIX-$(date +%s)"
log() { logger -t vonk-fault -- "$*"; echo "$*"; }

if [[ $kind == partition-links ]]; then
    for link in "${LINKS[@]}"; do
        [[ -e /sys/class/net/$link ]] || { echo "vonk-fault: no fabric link $link here" >&2; exit 1; }
    done
    restore="ip link set ${LINKS[0]} up; ip link set ${LINKS[1]} up"
    systemd-run --quiet --collect --unit "$unit" --on-active="${seconds}s" /bin/sh -c "$restore"
    if ! { ip link set "${LINKS[0]}" down && ip link set "${LINKS[1]}" down; }; then
        /bin/sh -c "$restore"
        systemctl stop "$unit.timer" 2>/dev/null || true
        echo "vonk-fault: the links did not go down; restored" >&2
        exit 1
    fi
    log "partition-links: ${LINKS[*]} down for ${seconds}s (restore: $unit)"
else
    if [[ $target == vonk-* ]]; then
        name=$target
    else
        name=$(docker ps --filter "label=ai.vonkforge.run-id=$target" \
            --filter label=ai.vonkforge.managed=true --format '{{.Names}}' | head -n 1)
    fi
    managed=$(docker inspect --format '{{index .Config.Labels "ai.vonkforge.managed"}}' -- "$name" 2>/dev/null || true)
    [[ $name == vonk-* && $managed == true ]] ||
        { echo "vonk-fault: no running Vonk Forge container for $target" >&2; exit 1; }
    systemd-run --quiet --collect --unit "$unit" --on-active="${seconds}s" "$(command -v docker)" unpause -- "$name"
    if ! docker pause -- "$name" >/dev/null; then
        systemctl stop "$unit.timer" 2>/dev/null || true
        echo "vonk-fault: docker pause $name failed" >&2
        exit 1
    fi
    log "pause: $name paused for ${seconds}s (restore: $unit)"
fi
echo "injected_at=$(date +%s)"

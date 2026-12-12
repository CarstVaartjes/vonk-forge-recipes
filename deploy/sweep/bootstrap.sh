#!/bin/sh
# vonk-sweep supervisor (AGENTS.md "Hardware sweep: operation"). Each process runs one
# `tools/sweep-recipes serve` cycle from a source clone reset to origin/main, so sweep
# fixes, definitions and pins arrive without a redeploy. Secrets are read from files:
# none is put in argv or compose environment, and none is printed.
#
#   serve exits 75 (source behind)   -> refetch and start again now
#   serve ran >= 2 min               -> start again now
#   serve exited sooner              -> full-jitter backoff (cap 30 min)
#   3 such crashes on a new main     -> run the last commit that ran >= 15 min until
#                                       main moves
#   SIGTERM / SIGINT                 -> forwarded to serve once (detach / cancel); exit
set -u

REPO_URL=https://github.com/CarstVaartjes/vonk-forge-recipes.git
STATE=/state                     # the sweep's --state-dir (bind mount ./state)
SECRETS=/run/secrets             # compose file secrets, read-only
SRC=/cache/src                   # disposable clone: re-cloned when missing
LAST_GOOD=/cache/last-good       # a commit whose serve ran >= GOOD_SECONDS
KEY=$STATE/secrets/client.key    # gateway client key, minted after serve's first login
KEY_NAME=vonk-sweep-nas          # not the laptop sweep's key name: a create replaces by name
TOKEN=$XDG_CONFIG_HOME/vonkctl/token
FAST_SECONDS=120
GOOD_SECONDS=900
BACKOFF_CAP=1800

log() { printf 'vonk-sweep: %s\n' "$*"; }
secret() { tr -d '\r\n' <"$SECRETS/$1"; }

child=
stopping=
forward() {
    stopping=$1
    [ -z "$child" ] || kill -s "$1" "$child" 2>/dev/null
}
trap 'forward TERM' TERM
trap 'forward INT' INT

# Run "$@" as a child that a signal can reach; sets rc. A trapped signal interrupts
# `wait`, so wait again until the child has really exited.
run_child() {
    "$@" &
    child=$!
    while :; do
        wait "$child"
        rc=$?
        kill -0 "$child" 2>/dev/null || break
    done
    child=
}

attempt=0
backoff() {
    attempt=$((attempt + 1))
    cap=10
    i=0
    while [ "$i" -lt "$attempt" ] && [ "$cap" -lt "$BACKOFF_CAP" ]; do
        cap=$((cap * 2))
        i=$((i + 1))
    done
    [ "$cap" -le "$BACKOFF_CAP" ] || cap=$BACKOFF_CAP
    delay=$(awk -v cap="$cap" 'BEGIN { srand(); print int(rand() * cap) + 1 }')
    log "$1; next try in ${delay}s (attempt $attempt)"
    run_child sleep "$delay"
}

github_token() {
    if [ -s "$SECRETS/github-token" ]; then
        GH_TOKEN=$(secret github-token)
        export GH_TOKEN
    else
        log "secrets/github-token is missing: evidence publication will fail until it is placed"
    fi
}

# The publisher commits in a disposable clone; commits carry the token owner's identity.
git_identity() {
    git config --global user.email >/dev/null && return 0
    who=$(timeout 60 gh api user --jq '"\(.id)+\(.login)"') || return 1
    git config --global user.name "${who#*+}" &&
        git config --global user.email "$who@users.noreply.github.com"
}

vonkctl_installed() {
    vonkctl --version >/dev/null 2>&1 && return 0
    log "installing vonkctl from the signed dev channel"
    installer=$(mktemp) || return 1
    curl -fsSL --max-time 120 --proto '=https' --tlsv1.2 https://install.vonkforge.ai/dev/vonkctl -o "$installer" &&
        timeout 900 env -u GH_TOKEN sh "$installer"
    status=$?
    rm -f "$installer"
    return "$status"
}

# serve owns the Controller login (from the admin password file, renewed at half-life);
# VONK_CONTROL_URL names the Controller its first login goes to. VONK_CONTROL_TOKEN_FILE
# is never set: the login's own token file is the one every vonkctl command reads.
controller_url() {
    url=$(secret controller-url) || return 1
    VONK_CONTROL_URL=${url%/}
    export VONK_CONTROL_URL
}

# The gateway client key needs a CLI token, so on a fresh volume it is minted at the
# first process after serve has logged in (run refuses to start without it until then).
client_key() {
    [ -s "$KEY" ] && return 0
    if [ ! -s "$TOKEN" ]; then
        log "no gateway client key yet: waiting for serve's first Controller login"
        return 0
    fi
    rm -f "$KEY.new"
    vonkctl key create "$KEY_NAME" --yes --output "$KEY.new" >/dev/null &&
        mv "$KEY.new" "$KEY" &&
        log "minted the gateway client key $KEY_NAME"
}

bad=
fast=0
fast_head=
# Sets head (origin/main) and commit (what runs: head, or last-good while head is bad).
# A clone that cannot be read or reset (a torn write) is removed, so the next try clones
# afresh; a failed fetch keeps the source already fetched. Lock files are always stale
# here (bootstrap is the clone's only git user, one step at a time): a killed fetch or
# checkout must not leave every later one failing on its lock.
source_checkout() {
    if [ ! -d "$SRC/.git" ]; then
        rm -rf "$SRC"
        timeout 900 git clone -q "$REPO_URL" "$SRC" || return 1
    fi
    find "$SRC/.git" -name '*.lock' -type f -delete
    timeout 300 git -C "$SRC" fetch -q origin main ||
        log "git fetch failed; running the source already fetched"
    if ! head=$(git -C "$SRC" rev-parse origin/main); then
        rm -rf "$SRC"
        return 1
    fi
    if [ "$head" != "$fast_head" ]; then
        fast=0
        fast_head=$head
    fi
    commit=$head
    if [ "$head" = "$bad" ] && [ -s "$LAST_GOOD" ]; then
        commit=$(cat "$LAST_GOOD")
        log "main $head crash-loops; running last-good $commit until main moves"
    fi
    git -C "$SRC" checkout -q -f --detach "$commit" && git -C "$SRC" clean -q -ffdx && return 0
    rm -rf "$SRC"
    return 1
}

while [ -z "$stopping" ]; do
    if ! { mkdir -p "$STATE/secrets" "$STATE/public" "$(dirname "$SRC")" && chmod 0700 "$STATE/secrets"; }; then
        backoff "cannot create the state directories"
        continue
    fi
    github_token # a renewed PAT file takes effect at the next process
    gh auth setup-git --hostname github.com --force || log "gh auth setup-git failed"
    git_identity || log "cannot read the GitHub user for the commit identity"
    controller_url || log "secrets/controller-url is missing: serve's first login has no Controller"
    vonkctl_installed || log "vonkctl install failed"
    client_key || log "minting the gateway client key failed"
    if ! source_checkout; then
        backoff "source checkout failed"
        continue
    fi
    [ -z "$stopping" ] || break # a signal during the steps above
    log "serve at $commit"
    started=$(date +%s)
    run_child "$SRC/tools/sweep-recipes" serve \
        --state-dir "$STATE" \
        --client-key-file "$KEY" \
        --admin-password-file "$SECRETS/controller-admin-password" \
        --source-commit "$commit"
    elapsed=$(($(date +%s) - started))
    [ "$elapsed" -lt "$GOOD_SECONDS" ] || printf '%s\n' "$commit" >"$LAST_GOOD"
    [ -z "$stopping" ] || break
    if [ "$rc" -eq 75 ] || [ "$elapsed" -ge "$FAST_SECONDS" ]; then
        attempt=0
        fast=0
        log "serve exited $rc after ${elapsed}s; starting again"
        continue
    fi
    if [ "$rc" -ne 0 ] && [ "$commit" = "$head" ]; then
        fast=$((fast + 1))
        [ "$fast" -lt 3 ] || bad=$head
    fi
    backoff "serve exited $rc after ${elapsed}s"
done
log "stopped ($stopping)"

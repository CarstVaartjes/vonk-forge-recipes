# Sourced by recipe-images.yml steps. with_retry runs a command up to 3 times
# with backoff and jitter, for transient registry or network failures (a ghcr.io
# EOF or a dropped blob upload). A retry starts only if a repeat of the failed
# attempt still ends before RETRY_DEADLINE (epoch seconds); unset means no
# deadline. Otherwise it fails at once with the attempt's log rather than being
# killed mid-retry by the job timeout.
with_retry() {
  local attempt began took pause
  for attempt in 1 2 3; do
    began=$(date +%s)
    if "$@"; then return 0; fi
    took=$(( $(date +%s) - began ))
    pause=$(( attempt * 15 + RANDOM % 15 ))
    if [ "$attempt" -eq 3 ] || { [ -n "${RETRY_DEADLINE:-}" ] && [ $(( $(date +%s) + pause + took )) -ge "$RETRY_DEADLINE" ]; }; then
      echo "Attempt $attempt failed after ${took}s; no retry left within the job budget" >&2
      return 1
    fi
    echo "Attempt $attempt failed after ${took}s; retrying in ${pause}s" >&2
    sleep "$pause"
  done
}

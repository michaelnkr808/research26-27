#!/bin/bash
# fd16_jobwait.sh: the Mac's one blocking wait on a Nautilus Job of this check (RUN-vast-16.md sections 2 and 8).
# `kubectl wait --for=condition=complete` alone does not return when the Job fails (it sits until its timeout), so this
# runs three kubectl waits side by side and returns on the first that settles the outcome:
#   exit 0  COMPLETE   condition Complete
#   exit 1  FAILED     condition Failed (the pod's own error, backoffLimit 0, or activeDeadlineSeconds)
#   exit 2  PENDING    the Job's pod not ready within PENDING_S (stuck Pending, image pull, admission) and the Job
#                      neither complete nor failed by then
#   exit 3  TIMEOUT    neither Complete nor Failed within RUN_S
#   exit 4  bad arguments
# usage: bash fd16_jobwait.sh <job name> <RUN_S> <PENDING_S>
# The "pod ready" wait reads the Job's .status.ready (the number of its pods that are ready); its use with kubectl
# wait --for=jsonpath is RECALLED (kubectl 1.23+), on the day-of checklist. Only local process checks repeat (every
# 2 s, no API call); the cluster is read only by the three kubectl waits. Overrides for the Mac test: KUBECTL, NS.
set -uo pipefail
J=${1-}; RUN_S=${2-}; PENDING_S=${3-}
case "$RUN_S$PENDING_S" in ''|*[!0-9]*) echo "usage: fd16_jobwait.sh <job> <run s> <pending s>"; exit 4 ;; esac
[ -n "$J" ] && [ "$PENDING_S" -le "$RUN_S" ] || { echo "usage: fd16_jobwait.sh <job> <run s> <pending s <= run s>"; exit 4; }
K=${KUBECTL:-kubectl}; NS=${NS:-aria-world}
TMP=$(mktemp -d); trap 'kill $PC $PF $PR 2>/dev/null; rm -rf "$TMP"' EXIT
w() { "$K" wait "$1" --timeout="${2}s" "job/$J" -n "$NS" > "$TMP/$3.out" 2>&1; echo $? > "$TMP/$3.rc"; }
w --for=condition=complete "$RUN_S" c & PC=$!
w --for=condition=failed "$RUN_S" f & PF=$!
w "--for=jsonpath={.status.ready}=1" "$PENDING_S" r & PR=$!
rc() { [ -s "$TMP/$1.rc" ] && cat "$TMP/$1.rc"; }
T0=$(date +%s)
while true; do
  [ "$(rc c)" = 0 ] && { echo "COMPLETE: job/$J ($(( $(date +%s) - T0 )) s)"; exit 0; }
  [ "$(rc f)" = 0 ] && { echo "FAILED: job/$J ($(( $(date +%s) - T0 )) s)"; exit 1; }
  if [ -n "$(rc r)" ] && [ "$(rc r)" != 0 ]; then
    sleep 10                                   # a Job that just ended before its pod read as ready: let c or f land
    [ "$(rc c)" = 0 ] && continue; [ "$(rc f)" = 0 ] && continue
    echo "PENDING: job/$J has no ready pod after $PENDING_S s and has not ended"; exit 2
  fi
  if [ -n "$(rc c)" ] && [ -n "$(rc f)" ]; then echo "TIMEOUT: job/$J neither complete nor failed in $RUN_S s"; exit 3; fi
  sleep 2
done

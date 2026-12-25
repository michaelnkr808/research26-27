#!/bin/bash
# usage: timer.sh STOP_AT GRACE_S; stops this instance at STOP_AT, or GRACE_S after the work ended, unless the Mac holds COPYING
STOP_AT=$1; GRACE=$2; W=/workspace/mesh; O=$W/out
while :; do
  now=$(date +%s); reason=""
  [ "$now" -ge "$STOP_AT" ] && reason=stop_time
  for m in WORK_DONE RUN_FAILED SETUP_FAILED; do
    if [ -z "$reason" ] && [ -f $O/$m ] && [ ! -f $O/COPYING ] && [ "$now" -ge $(( $(stat -c %Y $O/$m) + GRACE )) ]; then reason=$m; fi
  done
  [ -n "$reason" ] && break
  sleep 30
done
echo "$(date -u +%FT%TZ) stopping: $reason" >> $W/timer.log
until $W/vastcli/bin/vastai stop instance $CONTAINER_ID --api-key $CONTAINER_API_KEY >> $W/timer.log 2>&1; do
  echo "$(date -u +%FT%TZ) stop call failed, retrying in 60 s" >> $W/timer.log; sleep 60
done

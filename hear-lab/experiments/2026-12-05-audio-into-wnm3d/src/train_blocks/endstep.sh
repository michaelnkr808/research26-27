#!/bin/bash
# usage: bash endstep.sh <TR> <stop epoch> <grace s>   (RUN-train.md section 2; stop A's 2b timer, its own file)
# Stops this instance at the stop epoch, or <grace s> after the work ends (WORK_DONE) or a block fails (SETUP_FAILED,
# RUN_FAILED, RECHECK_FAILED), unless the Mac holds COPYING (never past the stop epoch). It runs apart from the block
# scripts, so their failures cannot end it. Each stop call is retried until it succeeds.
TR=$1; STOP=$2; GRACE=$3; O=$TR/out/$(cat $TR/run_name); CID=$(cat $TR/container_id)
VASTAI=$TR/vastcli/bin/vastai
source "$(dirname "${BASH_SOURCE[0]}")/markers.sh"
[ "${TRAIN_DRY:-0}" = 1 ] && VASTAI="echo DRY vastai"
echo "armed $(date -u +%FT%TZ) stop at $STOP (epoch) instance $CID grace $GRACE s"
while :; do
  now=$(date +%s); why=""
  [ "$now" -ge "$STOP" ] && why=stop_time
  for m in $END_MARKERS; do
    if [ -z "$why" ] && [ -f $O/$m ] && [ ! -f $O/COPYING ] && [ "$now" -ge $(( $(stat -c %Y $O/$m) + GRACE )) ]; then why=$m; fi
  done
  [ -n "$why" ] && break
  sleep 30
done
echo "stopping ($why) $(date -u +%FT%TZ)"
until $VASTAI stop instance "$CID"; do
  echo "stop call failed (exit $?) $(date -u +%FT%TZ); retrying in 60 s"; sleep 60
done
echo "stop call accepted $(date -u +%FT%TZ)"

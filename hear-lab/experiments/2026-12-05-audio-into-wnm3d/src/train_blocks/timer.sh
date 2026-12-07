#!/bin/bash
# usage: bash timer.sh <run name> <created epoch> <stop hours> <grace s>   (RUN-train.md section 2; stop A's 2a and 2b)
# The first thing on the machine, before any other upload and before the token. The hard stop is <created epoch> (the
# Mac's clock when `vastai create instance` returned) plus machine.stop_hours (the owner's, from the quote; the Mac
# reads it with `stopa_measure.py value`, which refuses it while pending). This script refuses a stop that is not a
# positive number of hours, or that has already passed. Any failure: the Mac destroys the instance at once (nothing is
# uploaded to a machine without a working stop).
set -Eeuo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
RUN=${1-}; CREATED=${2-}; HOURS=${3-}; GRACE=${4-}
case "$RUN" in ''|*/*) echo "REFUSED: run name '$RUN'"; exit 2 ;; esac
case "$CREATED" in ''|*[!0-9]*) echo "REFUSED: created epoch '$CREATED' is not a number"; exit 2 ;; esac
case "$GRACE" in ''|*[!0-9]*) echo "REFUSED: grace '$GRACE' is not a number of seconds"; exit 2 ;; esac
if ! echo "$HOURS" | grep -Eq '^[0-9]+([.][0-9]+)?$' || ! awk -v h="$HOURS" 'BEGIN {exit !(h > 0)}'; then
  echo "REFUSED: machine.stop_hours '$HOURS' is not a positive number of hours (still pending?)"; exit 2
fi
STOP_AT=$(awk -v c="$CREATED" -v h="$HOURS" 'BEGIN {printf "%d", c + h * 3600}')
if [ "$STOP_AT" -le "$(date +%s)" ]; then echo "REFUSED: the stop ($STOP_AT) has already passed"; exit 2; fi
mkdir -p $TR/out/$RUN/blocks $TR/out/$RUN/env $TR/inputs
echo $RUN > $TR/run_name; echo $STOP_AT > $TR/stop_at
BLOCK=timer KIND=SETUP; source $B/common.sh
step "2 hard stop: created $CREATED + $HOURS h = $STOP_AT (epoch); grace $GRACE s"
step "2a ids, key and CLI"
[ "$(grep -c '^CONTAINER_API_KEY=' <(tr '\0' '\n' < $ENVIRON))" = 1 ]           # a count, not the key
tr '\0' '\n' < $ENVIRON | sed -n 's/^CONTAINER_ID=//p' > $TR/container_id
[ -s $TR/container_id ]
( umask 077; mkdir -p "$(dirname $VKEY)"; tr '\0' '\n' < $ENVIRON | sed -n 's/^CONTAINER_API_KEY=//p' > $VKEY )
timeout 600 apt-get update
DEBIAN_FRONTEND=noninteractive timeout 900 apt-get install -y -o DPkg::Lock::Timeout=1200 python3-venv
python3 -m venv $VCLI
timeout 600 $VCLI/bin/pip install -q vastai==1.11.0                                 # the Mac's version
ext $VCLI/bin/vastai show instance "$(cat $TR/container_id)" --raw > $O/env/instance_show.json
chk grep -q '"actual_status": *"running"' $O/env/instance_show.json
step "2b the timer"
nohup bash $B/endstep.sh $TR $STOP_AT $GRACE > $O/endstep.log 2>&1 &
sleep 2
chk grep -q '^armed' $O/endstep.log
chk pgrep -f endstep.sh
step "timer armed: stop at epoch $STOP_AT, grace $GRACE s"

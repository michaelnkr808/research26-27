#!/bin/bash
# usage: bash timer.sh <run name> <stop epoch> <grace s>   (RUN-train.md section 2; stop A's 2a and 2b)
# The first thing on the machine, before any other upload and before the token. Any failure: the Mac destroys the
# instance at once (nothing is uploaded to a machine without a working stop).
set -Eeuo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
mkdir -p $TR/out/$1/blocks $TR/out/$1/env $TR/inputs
echo $1 > $TR/run_name; echo $2 > $TR/stop_at
BLOCK=timer KIND=SETUP; source $B/common.sh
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
nohup bash $B/endstep.sh $TR $2 $3 > $O/endstep.log 2>&1 &
sleep 2
chk grep -q '^armed' $O/endstep.log
chk pgrep -f endstep.sh
step "timer armed: stop at epoch $2, grace $3 s"

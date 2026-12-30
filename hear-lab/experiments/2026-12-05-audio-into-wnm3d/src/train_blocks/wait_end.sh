#!/bin/bash
# usage: bash wait_end.sh <TR> <limit s>   exit 0: the chain has ended and its lock is gone, the marker is printed; 3: not within the limit
set -eEuo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/markers.sh"
TR=$1; LIMIT=$2; O=$TR/out/$(cat $TR/run_name); T0=$(date +%s)
until [ ! -e $TR/chain.lock ] && M=$(ended_by $O); do
  if [ $(( $(date +%s) - T0 )) -ge $LIMIT ]; then echo "not ended (marker: $(ended_by $O || echo none), lock: $([ -e $TR/chain.lock ] && echo there || echo gone)): $(tail -n 1 $O/steps.log)"; exit 3; fi
  sleep ${WAIT_POLL_S:-15}
done
echo "$M $(date -u +%FT%TZ)"

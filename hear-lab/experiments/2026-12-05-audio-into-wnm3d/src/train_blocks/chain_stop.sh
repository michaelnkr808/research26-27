#!/bin/bash
BLOCK=chain_stop KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
LOCK=$TR/chain.lock
[ -d $LOCK ] || { echo "no $LOCK: no chain is running"; exit 0; }
for f in main block; do
  read -r pid script 2> /dev/null < $LOCK/$f || continue
  if ps -o args= -p $pid | grep -qF "$script"; then step "ending $f, process $pid and all below it"; kill_tree $pid; fi
done
[ -d $LOCK ] || { step "the chain has ended and removed its lock"; exit 0; }
ls $O/*_FAILED > /dev/null 2>&1 || { touch $O/RUN_FAILED; step "the chain was killed: RUN_FAILED written"; }
python3 $S2/src/make_manifest.py $O > /dev/null
rm -f $LOCK/main $LOCK/block
rmdir $LOCK
echo "the chain is ended, its lock removed"

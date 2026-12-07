#!/bin/bash
# The whole run on the machine, in order (RUN-train.md sections 4 to 9). Started once by the Mac after section 3a:
#   nohup bash $B/main.sh > $O/blocks/main.log 2>&1 &
# Each block has its own log, trap and marker; a failed block stops the chain (its own marker says why).
BLOCK=main KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
run_block() { step "block $1"; bash $B/$1.sh > $O/blocks/$1.log 2>&1; }
for b in setup data recheck train m0 finish; do
  run_block $b || { step "block $b failed (exit $?): see blocks/$b.log and its *_FAILED marker; chain stopped"; exit 1; }
done
step "chain done"

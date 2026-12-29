#!/bin/bash
BLOCK=finish KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/head.sh"
cp $CFG $O/env/
if [ -f $O/ENDED ]; then step "OUTCOME: no reading. $(cat $O/ENDED)"; else step "OUTCOME: read. $(grep '^intact against exchanged' $DRIVE/steps.log). $(grep '^CLAIM' $DRIVE/steps.log)"; fi
touch $O/WORK_DONE; step "work done (the timer stops the machine after the grace unless the Mac holds COPYING)"

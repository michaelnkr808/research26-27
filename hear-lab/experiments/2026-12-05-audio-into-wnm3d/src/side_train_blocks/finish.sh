#!/bin/bash
BLOCK=side_finish KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/head.sh"
cp $TCFG $O/env/
cp $OVR $O/env/overrides.txt
if [ -f $O/ENDED ]; then step "OUTCOME: no training was started. $(cat $O/ENDED)"; else step "OUTCOME: trained; $(cat $O/gate.txt)"; fi
bash $TB/finish.sh

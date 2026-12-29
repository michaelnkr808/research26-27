#!/bin/bash
BLOCK=plumbing KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/head.sh"
is_loop_cfg
cd $X/src
step "PLUMBING. RULE (PLAN amendment 2026-12-29): the trained model, intact, on the plumbing check's ids; rules 1 to 3 (its own files and statistics read, steps and turns within the trained limits, at least one stop of its own) let the drive begin, a miss ends the run; rule 4, early stops, is reported and stops nothing"
cact $MF bae
real stope_analyze.py --config $CFG init-run $O/plumbing
cp $D/plumbing_ids.txt $O/plumbing/ids.txt
rc=0; loop_pass --variant T --condition intact --config $CFG --run-root $O/plumbing --ids $O/plumbing/ids.txt --repo-commit $(cat $TR/commit) $AUDIO_ARGS || rc=$?
step "the plumbing pass ended with exit $rc"
rc=0; real closedloop_plumbing.py --config $CFG --run $O/plumbing/runs/T --ids $O/plumbing/ids.txt --routes $ROUTES --early-reported --out $O/plumbing.json > $O/plumbing/plumbing.log 2>&1 || rc=$?
cdeact
grep '^RULE 4' $O/plumbing/plumbing.log | tee -a $O/steps.log || true
LINE=$(tail -n 1 $O/plumbing/plumbing.log)
case $rc in
  0) step "$LINE" ;;
  5) end_here "$LINE; no driving, the lead decides" ;;
  *) step "PLUMBING NOT READ (exit $rc): $LINE"; false ;;
esac
touch $O/PLUMBING_DONE

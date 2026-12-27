#!/bin/bash
# Section 4b to 4d (after setup, or after a download recovery): no token left, the resolved split on record, the
# uploaded inputs against the committed manifests, the tests. Re-runnable.
BLOCK=setup_check KIND=SETUP; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
rm -f $HFT
for f in $HF_TOKEN_FILES $HFT; do [ ! -e $f ] || { echo "TOKEN FILE PRESENT: $f"; false; }; done
SPL=$(val train.split); SHARE=$(val train.heldout_share); H_TR=$(val train.train_ids_sha256); H_HO=$(val train.heldout_ids_sha256)
H_OF=$(val overfit.episodes_sha256); H_ST=$(val audio.features.standardize.stats_sha256); FPE=$(val m0.frames_per_episode)
step "4b the resolved split: train.split $SPL, held-out share $SHARE; train ids $H_TR; held-out ids $H_HO; overfit ids $H_OF; S2 stats $H_ST; M0 frames per id $FPE"
step "4c the uploaded inputs (section 3b) against the committed manifests"
WAIT=$(val machine.upload_wait_min --default none); BEGAN=$(date +%s)
until [ -f $TR/UPLOAD_DONE ]; do
  if [ $WAIT != none ] && [ $(( $(date +%s) - BEGAN )) -ge $(( WAIT * 60 )) ]; then step "the upload has not arrived within $WAIT min (machine.upload_wait_min)"; false; fi
  sleep ${UPLOAD_POLL_S:-30}
done
SPLIT=$(dirname "$(val train.train_ids_file --path)")
if [ -n "${INPUT_PARTS:-}" ]; then
  awk -v parts="$INPUT_PARTS" 'BEGIN {n = split(parts, p, " "); for (i = 1; i <= n; i++) want[p[i]]} {split($3, d, "/"); if (d[1] in want) print $1 "  " $3}' $INPUTS/manifest.sha256 > $O/env/inputs-wanted.sha256
  for p in $INPUT_PARTS; do grep -q "  $p/" $O/env/inputs-wanted.sha256 || { step "$INPUTS/manifest.sha256 names no file of $p"; false; }; done
  ( cd $INPUTS && sha256sum -c --quiet $O/env/inputs-wanted.sha256 ) > $O/env/inputs-check.txt 2>&1
else
  ( cd $INPUTS && sha256sum -c --quiet manifest.sha256 ) > $O/env/inputs-check.txt 2>&1
  need_dir $KEPT
  ( cd $KEPT && awk '$3 ~ /^export\/poses\// {print $1 "  " $3}' $X/results/stopd-v1/manifest.sha256 | sha256sum -c --quiet ) > $O/env/kept-poses-check.txt 2>&1
  count_files() { ls "$1" | wc -l | tr -d ' '; }
  [ "$(cap $N_IDS count_files $STORE)" = $N_IDS ]
fi
( cd $SPLIT && sha256sum -c --quiet manifest.sha256 ) > $O/env/split-check.txt 2>&1
step "4d tests on the machine (real torch)"
cact $MF wnm_3d
( cd $X/src && python -m unittest ${SETUP_TESTS:-test_stopa test_train_model test_train_m0 test_train_run} ) > $O/env/unit-tests.txt 2>&1
cdeact
touch $O/SETUP_DONE; step "setup done"

#!/bin/bash
BLOCK=setup_check KIND=SETUP; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
rm -f $HFT
for f in $HF_TOKEN_FILES $HFT; do [ ! -e $f ] || { echo "TOKEN FILE PRESENT: $f"; false; }; done
SPL=$(val train.split); HELD=$(val train.heldout_ids_file --path); H_HO=$(val train.heldout_ids_sha256); N=$(tval targeted.n_heldout)
STEPS=$(tval targeted.steps_file --path); H_ST=$(tval targeted.steps_sha256); H_W=$(tval targeted.weights_sha256)
H_CFG=$(tval train_config_sha256); SEC=$(tval targeted.secondary)
step "4b on record: train.split $SPL; held-out ids $H_HO ($N ids); steps file $H_ST; weights $H_W; config-train.yaml $H_CFG; index mode $(tval targeted.index_mode); transforms $(tval targeted.transforms); conditions $(tval targeted.conditions); secondary $SEC"
echo "$H_CFG  $CFG" | sha256sum -c --quiet
step "4c the uploaded inputs (section 3b) against the committed manifests and config-targeted.yaml"
until [ -f $TR/UPLOAD_DONE ]; do sleep 30; done
( cd "$(dirname "$HELD")" && sha256sum -c --quiet manifest.sha256 ) > $O/env/split-check.txt 2>&1
ext store_lines $HELD $INPUTS/manifest.sha256 $O/env/store-lines.txt
[ "$(cap $N count_lines $O/env/store-lines.txt)" = $N ]
( cd $INPUTS && sha256sum -c --quiet $O/env/store-lines.txt ) > $O/env/store-check.txt 2>&1
[ "$(cap $N count_files $STORE)" = $N ]
need_dir $KEPT
( cd $KEPT && awk '$3 ~ /^export\/poses\// {print $1 "  " $3}' $X/results/stopd-v1/manifest.sha256 | sha256sum -c --quiet ) > $O/env/kept-poses-check.txt 2>&1
( cd $X/results/targeted-sets-v1 && awk '$3 == "steps.jsonl" || $3 == "m0_beside.jsonl" {print $1 "  " $3}' manifest.sha256 | sha256sum -c --quiet ) > $O/env/sets-check.txt 2>&1
echo "$H_ST  $STEPS" | sha256sum -c --quiet
echo "$(tval targeted.m0_beside_sha256)  $(tval targeted.m0_beside_file --path)" | sha256sum -c --quiet
echo "$(tval targeted.m0_losses_sha256)  $(tval targeted.m0_losses_file --path)" | sha256sum -c --quiet
echo "$(tval targeted.metadata_sha256)  $(tval targeted.metadata_file --path)" | sha256sum -c --quiet
echo "$(tval targeted.action_normalization_sha256)  $(tval targeted.action_normalization_file --path)" | sha256sum -c --quiet
( cd $X/results/train-v1 && awk '$3 == "m0/losses.jsonl" || $3 == "runs/train/experiment_cfg/metadata.json" || $3 == "runs/train/action_normalization.json" {print $1 "  " $3}' manifest.sha256 | sha256sum -c --quiet ) > $O/env/train-v1-check.txt 2>&1
step "4d tests on the machine (real torch)"
cact $MF wnm_3d
( cd $X/src && python -m unittest test_stopa test_train_m0 test_targeted.TestRead test_targeted.TestMeasureHelpers ) > $O/env/unit-tests.txt 2>&1
cdeact
touch $O/SETUP_DONE; step "setup done"

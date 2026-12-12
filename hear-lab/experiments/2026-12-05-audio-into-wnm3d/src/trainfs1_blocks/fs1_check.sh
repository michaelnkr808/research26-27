#!/bin/bash
BLOCK=fs1_check KIND=SETUP; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
is_fs1_cfg
RN=$(val run_name)
[ "$RN" = "$(cat $TR/run_name)" ] || { step "run_name $RN of $FS1_CFG_NAME is not this machine's run $(cat $TR/run_name)"; false; }
step "4e train-fs1 on record: run $RN; config-train.yaml as config-targeted.yaml's train_config_sha256 $(tval train_config_sha256); config-targeted.yaml $TCFG_SHA (as targeted-v1 ran it)"
echo "$(tval train_config_sha256)  $X/config-train.yaml" | sha256sum -c --quiet
echo "$TCFG_SHA  $TCFG" | sha256sum -c --quiet
step "4e $FS1_CFG_NAME differs from config-train.yaml only in run_name, the instruction section and machine.stop_hours"
fs1py config-diff --config $CFG --base $X/config-train.yaml --out $O/config_diff.json | tee -a $O/steps.log
fs1py overrides --config $CFG > $OVR
[ "$(count_lines $OVR)" = 2 ] || { step "the overrides file $OVR does not hold two lines"; false; }
step "4e the two Hydra overrides given to the trainer and to every measure: $(tr '\n' ' ' < $OVR)"
( cd $X/results/targeted-sets-v1 && awk '$3 == "steps.jsonl" || $3 == "m0_beside.jsonl" {print $1 "  " $3}' manifest.sha256 | sha256sum -c --quiet ) > $O/env/sets-check.txt 2>&1
echo "$(tval targeted.steps_sha256)  $(tval targeted.steps_file --path)" | sha256sum -c --quiet
echo "$(tval targeted.m0_beside_sha256)  $(tval targeted.m0_beside_file --path)" | sha256sum -c --quiet
echo "$(tval targeted.m0_losses_sha256)  $(tval targeted.m0_losses_file --path)" | sha256sum -c --quiet
( cd $X/results/train-v1 && awk '$3 == "m0/losses.jsonl" {print $1 "  " $3}' manifest.sha256 | sha256sum -c --quiet ) > $O/env/train-v1-check.txt 2>&1
step "4e tests on the machine"
cact $MF wnm_3d
( cd $X/src && python -m unittest test_train_fs1.TestInstruction test_targeted.TestRead test_targeted.TestMeasureHelpers ) > $O/env/unit-tests-fs1.txt 2>&1
cdeact
touch $O/FS1_CHECK_DONE; step "fs1 check done"

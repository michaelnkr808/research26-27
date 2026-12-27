#!/bin/bash
BLOCK=instr_post KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
is_fs1_cfg
cact $MF wnm_3d
cd $X/src
SENT=$(fs1py sentence --config $CFG)
HELD=$(val train.heldout_ids_file --path)
step "check (ii). RULE (F1, check (ii)): after training, the saved runs/train/experiment_cfg/conf.yaml has always_use_default_instruction true and default_instruction '$SENT' on all four WNM3DTransform nodes and on no other node; else RUN_FAILED (no M0, no targeted test; the weights are copied off)"
python $FS1PY saved --conf $FCONF --config $CFG --out $O/instruction_post.json | tee -a $O/steps.log
step "check (iii). RULE (F1, check (iii)): a unit test with the release's code on this machine: each transform built from the saved conf.yaml returns '$SENT' for a held-out sample whose own instruction names an object, in training and in evaluation mode, and the sample's own instruction with the switch off; else RUN_FAILED"
FS1_SAVED_CONF=$FCONF FS1_WNM3D_ROOT=$WNM FS1_DATA_ROOT=${FS1_HELD_DATA:-$DATA} FS1_HELDOUT=$HELD FS1_CONFIG=$CFG FS1_REPORT=$O/instruction_unit.json python -m unittest test_train_fs1.TestMachineInstruction > $O/env/instruction-unit.txt 2>&1
chk grep -qx OK $O/env/instruction-unit.txt
touch $O/INSTR_POST_PASSED; step "checks (ii) and (iii) PASSED"

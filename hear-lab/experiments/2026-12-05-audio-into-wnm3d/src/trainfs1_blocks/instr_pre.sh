#!/bin/bash
BLOCK=instr_pre KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
is_fs1_cfg
cact $MF wnm_3d
cd $X/src
[ "$(count_lines $OVR)" = 2 ] || { step "the overrides file $OVR does not hold two lines"; false; }
SENT=$(fs1py sentence --config $CFG)
step "check (i). RULE (PLAN amendment 2026-12-12 F1, check (i)): before training, the configuration composed from the launcher's dry run (dryrun.log, the overrides the trainer gets: $(tr '\n' ' ' < $OVR)) has always_use_default_instruction true and default_instruction '$SENT' on all four WNM3DTransform nodes and on no other node; else the run is refused"
python $FS1PY composed --wnm3d-root $WNM --dry-run-log $O/dryrun.log --config $CFG --out $O/instruction_pre.json | tee -a $O/steps.log
step "check (i), beside: the trainer's own saved configurations of the re-check runs hold the same"
for r in fit$(val train.batch) $TIMED_RUN overfit; do
  python $FS1PY saved --conf $O/runs/$r/experiment_cfg/conf.yaml --config $CFG --out $O/instruction_pre_$r.json | tee -a $O/steps.log
done
touch $O/INSTR_PRE_PASSED; step "check (i) PASSED"

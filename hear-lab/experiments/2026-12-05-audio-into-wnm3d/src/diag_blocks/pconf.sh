#!/bin/bash
BLOCK=pconf KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../trainfs1_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
is_fs1_cfg
cact $MF wnm_3d
cd $X/src
step "c1 the inputs against config-sampler-diag.yaml: the saved open-loop blocks, the step list, the action normalisation"
echo "$(dval part_a.reference_sha256)  $(dval part_a.reference_file --path)" | sha256sum -c --quiet
echo "$(dval part_a.steps_sha256)  $(dval part_a.steps_file --path)" | sha256sum -c --quiet
echo "$(dval part_a.action_normalization_sha256)  $(dval part_a.action_normalization_file --path)" | sha256sum -c --quiet
step "c2 dry run of the released launcher with the two overrides (the configuration the measurement rebuilds; train-fs1's block 6b)"
need_dir $WNM
( cd $WNM && source $TB/launch_env.sh && ext env DRY_RUN=true PER_DEVICE_BS=1 MAX_STEPS=60 OUTPUT_DIR=$O/runs/dryrun-targeted bash scripts/train/wnm_3d_stage2.sh ${HYDRA_EXTRA[@]+"${HYDRA_EXTRA[@]}"} ) > $TDRY 2>&1
chk grep -q "interiorgs_data_root=data/$DATA_NAME" $TDRY
python $FS1PY composed --wnm3d-root $WNM --dry-run-log $TDRY --config $CFG --out $O/instruction_targeted.json | tee -a $O/steps.log
touch $O/PCONF_DONE; step "part A configuration done"

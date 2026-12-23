#!/bin/bash
BLOCK=psetup KIND=SETUP; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../trainfs1_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
is_fs1_cfg
step "p1 part A uses the evaluation's WNM-3D, GN0 and environments; their commits and pins against train-fs1's (deepspeed is not pinned by Step 1's setup and not used by a forward)"
mkdir -p $GW
ext ln -sfn $MF $GMC
ext ln -sfn $WS/GN0 $GN0
[ "$(cap $WNM_COMMIT git -C $WNM rev-parse HEAD)" = $WNM_COMMIT ]
[ "$(cap $GN0_COMMIT git -C $GN0 rev-parse HEAD)" = $GN0_COMMIT ]
[ "$(cap $GNBT_COMMIT git -C $GN0/GN-Bench-Tools rev-parse HEAD)" = $GNBT_COMMIT ]
cact $MF wnm_3d
python -c "$PIN_CHECK" $(printf '%s\n' $WNM_PINS | grep -v '^deepspeed==') > $O/env/wnm-pin-check.txt
pip freeze > $O/env/wnm-pip-freeze.txt
cdeact
cact $GMC bae
python -c "$PIN_CHECK" $BAE_PINS > $O/env/bae-pin-check.txt
pip freeze > $O/env/bae-pip-freeze.txt
cdeact
step "p2 the downloads the trainer's configuration names (dl_wnm.sh) and the train_seen scenes (dl_gn0.sh), both unchanged"
rm -f $O/DL_WNM_DONE $O/DL_GN0_DONE
bash $TB/dl_wnm.sh; [ -f $O/DL_WNM_DONE ]
bash $TB/dl_gn0.sh; [ -f $O/DL_GN0_DONE ]
rm -f $HFT
for f in $HF_TOKEN_FILES $HFT; do [ ! -e $f ] || { echo "TOKEN FILE PRESENT: $f"; false; }; done
step "p3 the configs, the step list and the two overrides"
echo "$(tval train_config_sha256)  $X/config-train.yaml" | sha256sum -c --quiet
echo "$TCFG_SHA  $TCFG" | sha256sum -c --quiet
fs1py config-diff --config $CFG --base $X/config-train.yaml --out $O/config_diff.json | tee -a $O/steps.log
fs1py overrides --config $CFG > $OVR
[ "$(count_lines $OVR)" = 2 ]
cact $MF wnm_3d
( cd $X/src && python -m unittest test_sampler_diag.Arms test_sampler_diag.Reader test_targeted.TestMeasureHelpers ) > $O/env/unit-tests-diag.txt 2>&1
cdeact
touch $O/PSETUP_DONE; step "part A setup done"

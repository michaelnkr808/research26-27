#!/bin/bash
BLOCK=loopenv KIND=SETUP; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../trainfs1_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
trap 'rm -f $HFT $HFT2' EXIT
step "4e the closed loop on the training machine's WNM-3D and GN0: a link gives the bae environment its second name"
ext ln -sfn $GMC/envs/bae $MF/envs/bae
cact $MF bae
python -c "$PIN_CHECK" $BAE_PINS > $O/env/bae-pin-check.txt
cdeact
mkdir -p $LOOP
cd $LOOP
step "4f the host check's scene files (needs the token; deleted after)"
cact $MF wnm_3d
HF_TOKEN="$(cat $HFT2)" hf download spatialverse/InteriorGS --repo-type dataset --revision $INTERIORGS_REV --local-dir $LOOP/scenes-hc \
  --include 0710_841546/labels.json 0710_841546/structure.json 0710_841546/occupancy.json 0710_841546/occupancy.png
cdeact
rm -f $HFT $HFT2
for f in $HF_TOKEN_FILES $HFT $HFT2; do [ ! -e $f ] || { echo "TOKEN FILE PRESENT: $f"; false; }; done
step "4g the audio renderer (Step 2's environment and library; RUN-stope.md section 4)"
cact $MF base
conda create -n step2audio python=3.11 -y
cact $MF step2audio
pip install -r $S2/src/requirements-step2.txt
pip check
pip freeze > $O/env/step2audio-pip-freeze.txt
git clone -q https://github.com/facebookresearch/rlr-audio-propagation.git $RLR
git -C $RLR checkout -q 4fd446b4abb5c71fb7a232a083bbddd65f25fc6f
mkdir -p $LOOP/hrtf
curl -fsSL -o $HRTF https://sofacoustics.org/data/database/mit/mit_kemar_normal_pinna.sofa
cat > $O/env/loop.sha256 <<EOF
31e948eef4908d8cbb403b5f445d9d0eab59fc81b05a658538f8795984f9bfb4  $RLR/RLRAudioPropagationPkg/libs/linux/x64/libRLRAudioPropagation.so
77cc3b16f45843b1138020837d4f78aeaf0abda2427f658291b632d84afbb1f4  $RLR/RLRAudioPropagationPkg/data/mp3d_material_config.json
e7035994f5fd754058424c061380ee92b1d5ed58fccef2887a4266916616acdf  $HRTF
3522b2ebadc2893d09bcff02755bee6471029579897eec750745a711673fe9bd  $SOUND
EOF
sha256sum -c $O/env/loop.sha256 > $O/env/loop-check.txt
ext ldd $RLR/RLRAudioPropagationPkg/libs/linux/x64/libRLRAudioPropagation.so > $O/env/rlr-ldd.txt
if grep -q "not found" $O/env/rlr-ldd.txt; then step "the renderer's library misses a dependency"; false; fi
( cd $S2/src && python -m unittest test_step2lib ) > $O/env/unit-tests-step2.txt 2>&1
cdeact
step "4h the audio encoder (stop E's environment and model)"
git clone -q https://github.com/xiaomi-research/midashenglm-spatial.git $LOOP/midashenglm-spatial
git -C $LOOP/midashenglm-spatial checkout -q f314b3455e7fd94c60ad078655a39d69bcd05232
cact $MF base
conda create -n midasheng python=3.13.5 -y
cact $MF midasheng
pip install -r $LOOP/midashenglm-spatial/requirements.txt
printf 'torch==2.8.0\ntorchaudio==2.8.0\n' > $LOOP/constraints.txt
pip install -c $LOOP/constraints.txt pyyaml==6.0.3 scipy==1.16.3
pip check
pip freeze > $O/env/midasheng-pip-freeze.txt
python $BRINGUP/src/fetch.py model --dest $LOOP/model
python $BRINGUP/src/check_pins.py --model-dir $LOOP/model > $O/env/model-pins.txt 2>&1
chk grep -q "pins OK" $O/env/model-pins.txt
cdeact
touch $O/LOOPENV_DONE; step "the closed loop's environments done"

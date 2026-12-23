#!/bin/bash
set -eEuo pipefail
STOP_AT=$1
W=/workspace/evalfs1; R=$W/out/eval-fs1; RE=$W/repo/hear-lab/experiments
E=$RE/2026-12-05-audio-into-wnm3d; S1=$RE/2026-11-21-rung1-wnm3d-baseline; S2=$RE/2026-11-26-step2-audio-check
BU=$RE/2026-11-29-midasheng-spatial-bringup
mkdir -p $R/env && cd $W
trap 'echo "SETUP FAILED at line $LINENO"; rm -f /dev/shm/hft /dev/shm/hft2; python3 $S2/src/make_manifest.py $R || true; touch $W/out/SETUP_FAILED' ERR
if grep -n 'pending' $E/config-sampler-diag.yaml; then echo "REFUSED: values still pending (the owner's yes to the quote)"; false; fi
[ -s /dev/shm/hft2 ]
bash $S1/src/setup.sh record apt conda env-wnm env-bae
source /workspace/miniforge3/etc/profile.d/conda.sh
cact() { set +u; conda activate "$1"; set -u; }; cdeact() { set +u; conda deactivate; set -u; }
cact bae && python $E/src/stope_analyze.py --config $E/config-eval-fs1.yaml init-run $R && cdeact
cact wnm_3d
HF_TOKEN="$(cat /dev/shm/hft)" hf download spatialverse/InteriorGS --repo-type dataset --revision 334dfeea4e0241033b4e5de97c01bc7c9c080530 \
  --local-dir $W/scenes-hc --include 0710_841546/labels.json 0710_841546/structure.json 0710_841546/occupancy.json 0710_841546/occupancy.png
cdeact
bash $S1/src/setup.sh downloads verify token-check
cp -r /workspace/rung1/env $R/env/step1-setup
conda create -n step2audio python=3.11 -y && cact step2audio
pip install -r $S2/src/requirements-step2.txt && pip check && pip freeze > $R/env/step2audio-pip-freeze.txt
git clone -q https://github.com/facebookresearch/rlr-audio-propagation.git
git -C rlr-audio-propagation checkout -q 4fd446b4abb5c71fb7a232a083bbddd65f25fc6f
L=rlr-audio-propagation/RLRAudioPropagationPkg/libs/linux/x64/libRLRAudioPropagation.so
sha256sum $L > $R/env/rlr-library.sha256 && grep -q 31e948eef4908d8cbb403b5f445d9d0eab59fc81b05a658538f8795984f9bfb4 $R/env/rlr-library.sha256
ldd $L > $R/env/rlr-ldd.txt && ! grep -q "not found" $R/env/rlr-ldd.txt
sha256sum rlr-audio-propagation/RLRAudioPropagationPkg/data/mp3d_material_config.json > $R/env/material-config.sha256
grep -q 77cc3b16f45843b1138020837d4f78aeaf0abda2427f658291b632d84afbb1f4 $R/env/material-config.sha256
mkdir -p hrtf && curl -fsSL -o hrtf/mit_kemar_normal_pinna.sofa https://sofacoustics.org/data/database/mit/mit_kemar_normal_pinna.sofa
sha256sum hrtf/mit_kemar_normal_pinna.sofa inputs/telephone.wav > $R/env/hrtf-telephone.sha256
grep -q e7035994f5fd754058424c061380ee92b1d5ed58fccef2887a4266916616acdf $R/env/hrtf-telephone.sha256
grep -q 3522b2ebadc2893d09bcff02755bee6471029579897eec750745a711673fe9bd $R/env/hrtf-telephone.sha256
( cd $S2/src && python -m unittest test_step2lib ) > $R/env/unit-tests-step2.txt 2>&1
cdeact
git clone -q https://github.com/xiaomi-research/midashenglm-spatial.git
git -C midashenglm-spatial checkout -q f314b3455e7fd94c60ad078655a39d69bcd05232
conda create -n midasheng python=3.13.5 -y && cact midasheng
pip install -r midashenglm-spatial/requirements.txt
printf 'torch==2.8.0\ntorchaudio==2.8.0\n' > $W/constraints.txt
pip install -c $W/constraints.txt pyyaml==6.0.3 scipy==1.16.3 && pip check
pip freeze > $R/env/midasheng-pip-freeze.txt
python $BU/src/fetch.py model --dest $W/model
python $BU/src/check_pins.py --model-dir $W/model > $R/env/model-pins.txt 2>&1
tail -1 $R/env/model-pins.txt | grep -q "pins OK"
cdeact
cact bae
( cd $E/src && PYTHONDONTWRITEBYTECODE=1 python -m unittest test_stope ) > $R/env/unit-tests-stope.txt 2>&1
( cd $E/src && python stope_instruction.py config-diff --config $E/config-eval-fs1.yaml --base $E/config-eval.yaml ) > $R/env/config-diff.txt 2>&1
( cd $E/src && python stope_instruction.py training-instruction --config $E/config-eval-fs1.yaml --train-config $E/config-train-fs1.yaml ) > $R/env/training-instruction.txt 2>&1
grep -q PASSED $R/env/config-diff.txt && grep -q PASSED $R/env/training-instruction.txt
cdeact
( cd /workspace && sha256sum WNM-3D/scripts/inference/wnm_3d_server.py WNM-3D/scripts/inference/wnm_3d_server.sh \
    WNM-3D/scripts/inference/wnm_3d_common.py WNM-3D/gammanav/vln/model/wnm_3d/inference_policy.py \
    WNM-3D/gammanav/vln/model/wnm_3d/model.py WNM-3D/gammanav/vln/model/wnm_3d/action_head/wan_flow_matching_action_tf.py \
    GN0/gn0/agents/remote.py GN0/gn0/evaluation/remote.py GN0/gn0/remote/client.py \
    GN0/scripts/evaluation/eval_remote.sh ) > $R/env/upstream.sha256
python3 - $E/config-eval-fs1.yaml $R/env/upstream.sha256 <<'PY'
import sys, re
want = dict(re.findall(r"^\s{4}(\S+\.(?:py|sh)): ([0-9a-f]{64})", open(sys.argv[1]).read(), re.M))
got = {p: h for h, p in (l.split() for l in open(sys.argv[2]) if l.strip())}
bad = {p: (got.get(p), h) for p, h in want.items() if got.get(p) != h}
assert len(want) == 10 and not bad, bad
print("upstream files at the pins")
PY
TR=/workspace/tr; mkdir -p $TR/out $R/parta/blocks
ln -sfn $W/repo $TR/repo; ln -sfn $R/parta $TR/out/sampler-diag
echo sampler-diag > $TR/run_name; echo $STOP_AT > $TR/stop_at
until [ -f $W/inputs/UPLOAD_DONE ]; do sleep 30; done
mv /dev/shm/hft2 /dev/shm/hft
TRAIN_CFG_NAME=config-train-fs1.yaml bash $E/src/diag_blocks/psetup.sh > $R/parta/blocks/psetup.log 2>&1
[ -f $R/parta/PSETUP_DONE ]
for f in ~/.cache/huggingface/token ~/.cache/huggingface/stored_tokens /dev/shm/hft /dev/shm/hft2; do [ ! -e $f ] || { echo "TOKEN FILE PRESENT: $f"; false; }; done
touch $W/out/SETUP_DONE
echo "setup done $(date -u +%FT%TZ)"

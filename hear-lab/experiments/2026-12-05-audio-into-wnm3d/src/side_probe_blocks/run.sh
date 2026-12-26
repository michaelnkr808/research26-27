#!/bin/bash
# usage: run.sh COMMIT WORKERS STOP_AT; the sound of the walks and the host check, then the video check in GN0's own environment
set -eEuo pipefail
W=/workspace/mesh; NAME=side-probe-v1; R=$W/out/$NAME; X=$W/repo/hear-lab/experiments; COMMIT=$1; NW=$2
E=$X/2026-12-05-audio-into-wnm3d; S2=$X/2026-11-26-step2-audio-check; MK=$S2/src/make_manifest.py; TR=/workspace/tr
V=$W/videos
trap 'echo "RUN FAILED at line $LINENO"; rm -f /dev/shm/hft; python3 $MK $R || true; touch $W/out/RUN_FAILED' ERR
[ -f $W/out/SETUP_DONE ]
step() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/steps.log; }
step "GN0's environment in the background"
mkdir -p $TR $E/results/train-inputs-v2
ln -sfn $W/repo $TR/repo
echo $NAME > $TR/run_name; echo $3 > $TR/stop_at
cp $W/inputs/donors/* $E/results/train-inputs-v2/
DEBIAN_FRONTEND=noninteractive apt-get install -y libgl1 libglib2.0-0 > $R/env/apt.txt
nvidia-smi > $R/env/nvidia-smi.txt
( bash $E/src/train_blocks/env_gn0.sh > $R/env/env-gn0.log 2>&1 < /dev/null; rm -f /dev/shm/hft ) &
GNPID=$!
step "the sound of the walks"
(
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 REPO_COMMIT=$COMMIT
  set +u; source $W/miniconda3/etc/profile.d/conda.sh; conda activate step2audio; set -u
  cd $E/src
  python side_walks.py render --inputs $W/inputs --run $R --rlr-root $W/rlr-audio-propagation --hrtf $W/hrtf/mit_kemar_normal_pinna.sofa \
    --sound $W/inputs/telephone.wav --workers $NW
  python side_walks.py host --run $R --saved $W/inputs/saved --out $R/host.json
)
touch $W/out/SOUND_DONE; step "the sound passes the host check"
wait $GNPID || true
if [ -f $TR/out/$NAME/ENV_GN0_DONE ]; then
  step "the video check"
  rc=0
  bash $E/src/side_probe_blocks/video.sh $V > $R/video-check.log 2>&1 || rc=$?
  for f in rendered.json video_check.json; do [ -f $V/$f ] && cp $V/$f $R/; done || true
  step "the video check ended with $rc (0 passes, 5 fails, anything else did not run to its end)"
else
  step "the video check did not run: GN0's environment was not built (env/env-gn0.log)"
fi
cp $E/config-side-probe.yaml $R/env/config-side-probe.yaml.txt
step "done"
python3 $MK $R
touch $W/out/WORK_DONE

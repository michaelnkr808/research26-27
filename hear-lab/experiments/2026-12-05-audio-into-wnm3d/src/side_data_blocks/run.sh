#!/bin/bash
set -eEuo pipefail
WS=${SIDE_ROOT:-/workspace}; TOKEN=${SIDE_TOKEN:-/dev/shm/hft}
W=$WS/mesh; NAME=side-data-v1; R=$W/out/$NAME; X=$W/repo/hear-lab/experiments; IN=$W/inputs; TR=$WS/tr; O=$TR/out/$NAME
E=$X/2026-12-05-audio-into-wnm3d; MK=$X/2026-11-26-step2-audio-check/src/make_manifest.py; BL=$E/src/side_data_blocks
RUNNING=""
stop_groups() {
  local g i
  for g in $RUNNING; do
    kill -- -$g 2>/dev/null; wait $g 2>/dev/null
    for i in $(seq 30); do kill -0 -- -$g 2>/dev/null || break; sleep 1; done
    kill -KILL -- -$g 2>/dev/null
  done
}
ending() {
  local rc=$?
  set +e; trap - EXIT ERR
  rm -f $TOKEN
  [ -f $W/out/WORK_DONE ] && exit 0
  stop_groups
  if [ -d $R ]; then
    mkdir -p $R/env/blocks; cp -r $O/env/. $R/env/; cp $O/*.log $O/*_DONE $O/*_FAILED $R/env/blocks/
    python3 $MK $R
  fi 2>/dev/null
  echo "RUN FAILED with $rc"; touch $W/out/RUN_FAILED
  exit 1
}
trap ending EXIT
[ $# -eq 3 ] || { echo "usage: run.sh COMMIT WORKERS STOP_AT"; exit 2; }
export REPO_COMMIT=$1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
NW=$2; STOP=$3
[ -f $W/out/SETUP_DONE ]
step() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/steps.log; }
beside() {
  set -m
  ( trap - EXIT ERR; set +e; rc=0; bash $BL/$1.sh > $O/$1.log 2>&1 < /dev/null || rc=$?; [ $1 = video ] && rm -f $TOKEN; exit $rc ) &
  set +m
  RUNNING="$RUNNING $!"
}
mkdir -p $O/env $E/results/train-inputs-v2
[ -e $TR/repo ] || ln -s $W/repo $TR/repo
echo $NAME > $TR/run_name; echo $STOP > $TR/stop_at
cp $IN/donors/* $E/results/train-inputs-v2/; cp -r $IN/lists $R/
DEBIAN_FRONTEND=noninteractive apt-get install -y libgl1 libglib2.0-0 rsync > $R/env/apt.txt
nvidia-smi > $R/env/nvidia-smi.txt
step "the videos and the encoder's set-up, beside the sound"
beside video; VID=$!
beside encoder; ENC=$!
step "the sound of the routes"
(
  trap - EXIT
  set +u; source $W/miniconda3/etc/profile.d/conda.sh; conda activate step2audio; set -u
  cd $E/src
  python side_walks.py render --inputs $IN --run $R --rlr-root $W/rlr-audio-propagation --hrtf $W/hrtf/mit_kemar_normal_pinna.sofa --sound $IN/telephone.wav --workers $NW
  python side_walks.py host --run $R --saved $IN/saved --out $R/host.json
)
touch $W/out/SOUND_DONE; step "the sound passes the host check"
bad=0
rc=0; wait $ENC || rc=$?
step "the encoder's set-up ended with $rc"
[ $rc -eq 0 ] && [ -f $O/ENCODER_DONE ] || bad=1
rc=0; wait $VID || rc=$?
step "the videos ended with $rc"
[ $rc -eq 0 ] && [ -f $O/VIDEO_DONE ] || touch $W/out/VIDEO_FAILED
if [ $bad -eq 0 ]; then
  step "the features and the store"
  rc=0; bash $BL/features.sh $NW $STOP > $O/features.log 2>&1 < /dev/null || rc=$?
  step "the features ended with $rc"
  [ $rc -eq 0 ] && [ -f $O/FEATURES_DONE ] || bad=1
fi
[ $bad -eq 0 ] || touch $W/out/FEATURES_FAILED
cp $E/config-side-data.yaml $R/env/config-side-data.yaml.txt
du -sh $R/* $WS/gn0 $W/miniconda3 $W/encoder > $R/env/sizes.txt 2>&1 || true
if [ -f $W/out/VIDEO_FAILED ] || [ -f $W/out/FEATURES_FAILED ]; then exit 3; fi
mkdir -p $R/env/blocks; cp -r $O/env/. $R/env/; cp $O/*.log $O/*_DONE $R/env/blocks/
step "done"
python3 $MK $R
touch $W/out/WORK_DONE

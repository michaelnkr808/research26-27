#!/bin/bash
# usage: run.sh COMMIT WORKERS; the eight conditions, the cheap ones first, then the reading
set -eEuo pipefail
W=/workspace/mesh; R=$W/out/mesh-check-v1; X=$W/repo/hear-lab/experiments; COMMIT=$1; NW=$2
E=$X/2026-12-05-audio-into-wnm3d; MK=$X/2026-11-26-step2-audio-check/src/make_manifest.py
trap 'echo "RUN FAILED at line $LINENO"; python3 $MK $R || true; touch $W/out/RUN_FAILED' ERR
[ -f $W/out/SETUP_DONE ]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 REPO_COMMIT=$COMMIT
set +u; source $W/miniconda3/etc/profile.d/conda.sh; conda activate step2audio; set -u
cd $E/src
step() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/steps.log; }
for r in 500 5000; do for d in 1 2; do for m in old repaired; do
  step "$m mesh, $r rays, draw $d"
  python mesh_check.py render --inputs $W/inputs --run $R --mesh $m --rays $r --draw $d --rlr-root $W/rlr-audio-propagation \
    --hrtf $W/hrtf/mit_kemar_normal_pinna.sofa --sound $W/inputs/telephone.wav --workers $NW
done; done; done
step "reading"
python mesh_check.py read --inputs $W/inputs --run $R
cp $E/config-mesh-check.yaml $R/env/config-mesh-check.yaml.txt
step "done"
python3 $MK $R
touch $W/out/WORK_DONE

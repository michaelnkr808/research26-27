#!/bin/bash
# usage: video.sh OUT; a few walks through GN0's collector and WNM-3D's converter, then the check; ends with 0 (passes), 5 (fails) or another code
set -eEuo pipefail
W=/workspace/mesh; V=$1; X=$W/repo/hear-lab/experiments; E=$X/2026-12-05-audio-into-wnm3d; S2=$X/2026-11-26-step2-audio-check
WNM=/workspace/WNM-3D; WNM_COMMIT=7fe2d5f93a8dc4e2a5a2ec6fe174746928ecdcbb
set +u; source /workspace/gn0/miniconda3/etc/profile.d/conda.sh; conda activate bae; set -u
git clone -q https://github.com/TeleHuman/WNM-3D.git $WNM
git -C $WNM checkout -q $WNM_COMMIT
cd /workspace/gn0/GN0
python $E/src/export_walks.py render --config $E/config-side-probe.yaml --step2-config $S2/config.yaml --inputs $W/inputs --out $V
pip install -q pandas==2.3.3 numpy==2.2.6
cd $WNM
python scripts/data/convert_interiorgs_to_lerobot.py --render-root $V/videos --annotations $V/annotations.parquet --output-root $V/lerobot --num-workers 4
python $E/src/export_walks.py read --config $E/config-side-probe.yaml --inputs $W/inputs --out $V --converted $V/lerobot

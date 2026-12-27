#!/bin/bash
BLOCK=features KIND=FEATURES; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"
NW=$1; W=$WS/mesh; IN=$W/inputs; F=$W/features; R=$W/out/$(cat $TR/run_name); CONF=$X/config-side-data.yaml; EC=$W/encoder-check
step "the walks' clips from the Mac"
until [ -f $W/walk-sound/UPLOADED ]; do [ $(date +%s) -lt $STOP_AT ]; sleep 10; done
caps 1
cact $W/miniconda3 midasheng
cd $X/src
python side_data.py layout --inputs $IN --walks $W/walk-sound --routes $R --out $F
step "the encoder's check and its time"
mkdir -p $EC; cp -r $IN/encoder/. $EC/
python stopd_audio.py --config $X/config-stopd.yaml features --run $EC --draw main --what e1 --e1-model-dir $W/encoder/model --device cuda
python side_data.py encoder --inputs $IN --run $EC --out $R/encoder_check.json
python side_data.py fits --meta $EC/features/main/e1/features_meta.json --stop-at $STOP_AT --out $R/encoder_time.json
step "level and phase"
python stopd_audio.py --config $CONF features --run $F --draw main --what ref --workers $NW
step "the encoder's tokens"
python stopd_audio.py --config $CONF features --run $F --draw main --what e1 --e1-model-dir $W/encoder/model --device cuda
mkdir -p $R/features
for k in e1 ref; do cp $F/features/main/$k/features_meta.json $R/features/$k.json; done
step "the store"
python side_data.py store --inputs $IN --features $F --run $R
if [ ! -f $W/out/VIDEO_FAILED ]; then python side_data.py check --inputs $IN --run $R --out $R/data_check.json; fi
cdeact
touch $O/FEATURES_DONE; step "features done"

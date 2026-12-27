#!/bin/bash
BLOCK=video KIND=VIDEO; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"
IN=$WS/mesh/inputs; V=$WS/mesh/videos; R=$WS/mesh/out/$(cat $TR/run_name); CONF=$X/config-side-data.yaml
bash $X/src/train_blocks/env_gn0.sh > $O/env/env-gn0.log 2>&1
rm -f $HFT
git clone -q https://github.com/TeleHuman/WNM-3D.git $WNM
git -C $WNM checkout -q $WNM_COMMIT
cact $GMC bae
need_dir $GN0; mkdir -p $V; cd $GN0
step "the 628 walks through GN0's collector"
python $X/src/side_loop.py exp-config --base configs/gn_bench/interiorgs/train_seen.yaml --parquet $IN/videos/donors.parquet --out $V/walks-config.yaml
python $X/src/export_walks.py render --config $CONF --step2-config $S2/config.yaml --exp-config $V/walks-config.yaml --inputs $IN/walks --out $V/walks
step "the $N_IDS routes through GN0's collector"
python $S2/src/export_poses.py --step2-config $S2/config.yaml --order $IN/lists/routes.txt --n $N_IDS --out $V/routes
python $X/src/stopa_measure.py poses-check --ids $IN/lists/routes.txt --exported $V/routes --kept $IN/poses/poses --out $R/poses_check.json
step "WNM-3D's converter"
pip install -q pandas==2.3.3 numpy==2.2.6
mkdir -p $R/videos
cp -r $V/routes/videos/. $R/videos/
rsync -a --exclude replay $V/walks/videos/ $R/videos/
need_dir $WNM; cd $WNM
for s in train heldout development; do
  python scripts/data/convert_interiorgs_to_lerobot.py --render-root $R/videos --annotations $IN/videos/annotations-$s.parquet --output-root $R/lerobot/$s --num-workers 8 --require-all-videos > $O/env/convert-$s.log 2>&1
  python $X/src/stopa_measure.py keys-check --data-root $R/lerobot/$s --ids $IN/lists/$s.txt --out $R/keys_check_$s.json
done
rc=0
python $X/src/export_walks.py read --config $CONF --inputs $IN/walks --out $V/walks --converted $R/lerobot/train $R/lerobot/heldout $R/lerobot/development || rc=$?
cp $V/walks/video_check.json $V/walks/video_walks.jsonl $R/
[ $rc -eq 0 ]
cdeact
touch $O/VIDEO_DONE; step "video done"

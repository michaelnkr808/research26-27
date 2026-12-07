#!/bin/bash
# Section 5: the pose export with videos for the $N_IDS ids (462), the field-by-field check against stop D's kept poses, WNM-3D's
# converter, the converted ids, then the audio store's preflight. Any failure: RUN_FAILED (EXPORT_MISMATCH beside it
# when the poses differ).
BLOCK=data KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
step "5 the id count: N_IDS $N_IDS against the uploaded list and its counts.json"
cact $MF wnm_3d
python $X/src/stopa_measure.py ids-check --ids $INPUTS/available_ids.txt --counts $INPUTS/counts.json --n $N_IDS --out $O/ids_check.json
cdeact
step "5a pose export with videos of the $N_IDS ids (GN0, bae; Step 2's export_poses.py, stop D's command with our list)"
cact $GMC bae
need_dir $GN0
cd $GN0
python $S2/src/export_poses.py --step2-config $S2/config.yaml --order $INPUTS/available_ids.txt --n $N_IDS --out $EXPORT
count_files() { ls "$1" | wc -l | tr -d ' '; }
[ "$(cap $N_IDS count_files $EXPORT/poses)" = $N_IDS ] || { step "the export wrote $(count_files $EXPORT/poses) pose files, not $N_IDS"; false; }
cdeact
step "5b the exported poses against stop D's kept pose files, field by field"
cact $MF wnm_3d
cd $X/src
prc=0; python stopa_measure.py poses-check --ids $INPUTS/available_ids.txt --exported $EXPORT --kept $KEPT/export/poses --out $O/poses_check.json || prc=$?
if [ $prc -eq 5 ]; then
  step "EXPORT MISMATCH: the export does not reproduce stop D's pose files (poses_check.json); not converted"
  touch $O/EXPORT_MISMATCH; false
fi
[ $prc -eq 0 ]
step "5c WNM-3D's converter on the export's videos (route A check 2 step 5, paths only changed)"
caps "$(val train.threads)"
need_dir $WNM
cd $WNM
python scripts/data/convert_interiorgs_to_lerobot.py --render-root $EXPORT/videos --annotations $GNM_DIR/InteriorGS/InteriorGS_train_seen.parquet --output-root data/$DATA_NAME --num-workers 8 > $O/env/convert.log 2>&1
grep '^\[INFO\]\|^\[DONE\]' $O/env/convert.log | tee -a $O/steps.log || true
chk grep -q "^\[DONE\] episodes=$N_IDS " $O/env/convert.log
step "5d every id converted once, none more; then the store preflight (a bad join stops here)"
cd $X/src
python stopa_measure.py keys-check --data-root $DATA --ids $INPUTS/available_ids.txt --out $O/keys_check.json
python stopa_measure.py preflight --config $CFG --audio-dir $STORE --data-root $DATA --out $O/preflight.json
du -sh $EXPORT/videos $DATA > $O/env/data-sizes.txt 2>&1 || true
touch $O/DATA_DONE; step "data done"

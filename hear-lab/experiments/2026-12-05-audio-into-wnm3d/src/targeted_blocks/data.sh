#!/bin/bash
BLOCK=data KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
HELD=$(val train.heldout_ids_file --path); N=$(tval targeted.n_heldout)
step "5 the held-out ids: $N distinct, sha256 as config-train.yaml's train.heldout_ids_sha256"
echo "$(val train.heldout_ids_sha256)  $HELD" | sha256sum -c --quiet
[ "$(cap $N distinct_ids $HELD)" = $N ]
step "5a pose export with videos of the $N held-out ids (GN0, bae; Step 2's export_poses.py, stop D's command with the held-out list)"
cact $GMC bae
need_dir $GN0
cd $GN0
python $S2/src/export_poses.py --step2-config $S2/config.yaml --order $HELD --n $N --out $EXPORT
[ "$(cap $N count_files $EXPORT/poses)" = $N ] || { step "the export wrote $(count_files $EXPORT/poses) pose files, not $N"; false; }
cdeact
step "5b the exported poses against stop D's kept pose files, field by field"
cact $MF wnm_3d
cd $X/src
prc=0; python stopa_measure.py poses-check --ids $HELD --exported $EXPORT --kept $KEPT/export/poses --out $O/poses_check.json || prc=$?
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
chk grep -q "^\[DONE\] episodes=$N " $O/env/convert.log
step "5d every held-out id converted once, none more; then the store preflight on exactly these ids"
cd $X/src
python stopa_measure.py keys-check --data-root $DATA --ids $HELD --out $O/keys_check.json
python stopa_measure.py preflight --config $CFG --audio-dir $STORE --data-root $DATA --ids-file $HELD --out $O/preflight.json
du -sh $EXPORT/videos $DATA > $O/env/data-sizes.txt 2>&1 || true
touch $O/DATA_DONE; step "data done"

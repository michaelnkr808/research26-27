#!/bin/bash
# Section 4a, the downloads of env_gn0: the GN-Matrix parquet of GNM_SPLIT (unset: train_seen) and the InteriorGS files of the scenes of the ids, with
# their checks. Re-runnable: only missing scene files are fetched, hf download resumes; a failed call is tried again after a wait (hub, common.sh). Needs the token in tmpfs.
BLOCK=dl_gn0 KIND=SETUP; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cact $GMC bae
need_dir $GN0
cd $GN0
step "4f the $GNM_SPLIT parquet and the scenes of the ids in available_ids.txt"
chk test -s $HFT
fetch_parquet() {
  hf download TeleEmbodied/GN-Matrix InteriorGS/InteriorGS_$GNM_SPLIT.parquet --repo-type dataset --revision $GNM_REV --local-dir data/datasets/GN_Matrix || return 1
  sha256sum data/datasets/GN_Matrix/InteriorGS/InteriorGS_$GNM_SPLIT.parquet > $O/env/parquet.sha256 || return 1
  chk grep -q $PARQUET_SHA $O/env/parquet.sha256
}
hub fetch_parquet
# the id list arrived in section 3a (before setup); checked against the committed manifest before it is used
( cd $INPUTS && grep '  available_ids.txt$' manifest.sha256 | sha256sum -c --quiet )
cap "" cut -d_ -f1,2 $INPUTS/available_ids.txt | sort -u > $GW/scenes.txt
SCD=$GN0/data/scene_datasets/InteriorGS
count_missing() { local s f n=0; for s in $(cat $GW/scenes.txt); do for f in $SCENE_FILES; do [ -s $SCD/$s/$f ] || n=$((n + 1)); done; done; echo $n; }
fetch_missing() {   # one hf call per scene with a missing file, the file names right after the repo name (stop A 4c)
  local s f miss
  for s in $(cat $GW/scenes.txt); do
    miss=""; for f in $SCENE_FILES; do [ -s $SCD/$s/$f ] || miss="$miss $s/$f"; done
    [ -z "$miss" ] && continue
    HF_TOKEN="$(cat $HFT)" hf download spatialverse/InteriorGS $miss --repo-type dataset --revision $INTERIORGS_REV --local-dir $SCD || return 1
  done
  [ "$(cap 0 count_missing)" = 0 ]
}
hub fetch_missing
wc -l < $GW/scenes.txt > $O/env/n-scenes.txt
cdeact
touch $O/DL_GN0_DONE; step "dl_gn0 done"

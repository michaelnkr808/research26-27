#!/bin/bash
# Section 4, block env_gn0: GN0 and its bae environment, the train_seen parquet and the InteriorGS scenes of the
# 482 ids (stop D's setup, RUN-stopd.md section 3, "with an export"; its pins and checks). No audio environment.
BLOCK=env_gn0 KIND=SETUP; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
step "4e Miniconda (pinned), GN0, bae"
mkdir -p $GW && cd $GW
wget -q https://repo.anaconda.com/miniconda/$MINICONDA
echo "$MINICONDA_SHA  $MINICONDA" | sha256sum -c
ext bash $MINICONDA -b -p $GMC
cact $GMC base
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
cdeact
git clone -q https://github.com/TeleHuman/GN0.git $GN0
need_dir $GN0
cd $GN0 && git checkout -q $GN0_COMMIT
git submodule update --init GN-Bench-Tools
[ "$(cap $GN0_COMMIT git rev-parse HEAD)" = $GN0_COMMIT ]
[ "$(cap $GNBT_COMMIT git -C GN-Bench-Tools rev-parse HEAD)" = $GNBT_COMMIT ]
printf '%s\n' $BAE_PINS > $GW/constraints-bae.txt
cact $GMC base
conda create -n bae python=3.10 -y
cact $GMC bae
export PIP_CONSTRAINT=$GW/constraints-bae.txt
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
conda install -c "nvidia/label/cuda-12.4.0" -c nvidia -c conda-forge cuda-toolkit=12.4 -y
pip install -e ./GN-Bench-Tools
pip install -r requirements.txt
pip install -e .
pip install gsplat --index-url https://docs.gsplat.studio/whl/pt24cu124
pip install pyyaml huggingface_hub
unset PIP_CONSTRAINT
pip check > $O/env/bae-pip-check.txt 2>&1
python -c "import torch, gsplat; assert torch.__version__ == '2.4.0+cu124', torch.__version__; print(torch.__version__, torch.cuda.get_device_name(0), gsplat.__version__)" > $O/env/bae-versions.txt
pip freeze > $O/env/bae-pip-freeze.txt; conda list > $O/env/bae-conda-list.txt
git -C $GN0 rev-parse HEAD > $O/env/gn0-commit.txt; git -C $GN0/GN-Bench-Tools rev-parse HEAD > $O/env/gn-bench-tools-commit.txt
step "4f the parquet and the scenes of the $N_IDS ids"
hf download TeleEmbodied/GN-Matrix InteriorGS/InteriorGS_train_seen.parquet --repo-type dataset --revision $GNM_REV --local-dir data/datasets/GN_Matrix
sha256sum data/datasets/GN_Matrix/InteriorGS/InteriorGS_train_seen.parquet > $O/env/parquet.sha256
chk grep -q $PARQUET_SHA $O/env/parquet.sha256
# the id list arrived in section 3a (before setup); checked against the committed manifest before it is used
( cd $INPUTS && grep '  available_ids.txt$' manifest.sha256 | sha256sum -c --quiet )
cap "" cut -d_ -f1,2 $INPUTS/available_ids.txt | sort -u > $GW/scenes.txt
SCD=$GN0/data/scene_datasets/InteriorGS
fetch_missing() {   # one hf call per scene with a missing file, the file names right after the repo name (stop A 4c)
  local s f miss
  for s in $(cat $GW/scenes.txt); do
    miss=""; for f in $SCENE_FILES; do [ -s $SCD/$s/$f ] || miss="$miss $s/$f"; done
    [ -z "$miss" ] && continue
    HF_TOKEN="$(cat $HFT)" hf download spatialverse/InteriorGS $miss --repo-type dataset --revision $INTERIORGS_REV --local-dir $SCD
  done
}
count_missing() { local s f n=0; for s in $(cat $GW/scenes.txt); do for f in $SCENE_FILES; do [ -s $SCD/$s/$f ] || n=$((n + 1)); done; done; echo $n; }
fetch_missing
[ "$(cap 0 count_missing)" = 0 ] || { step "files missing after the first pass (stop D: one .ply short): one more pass"; fetch_missing; }
[ "$(cap 0 count_missing)" = 0 ]
wc -l < $GW/scenes.txt > $O/env/n-scenes.txt
cdeact
step "env_gn0 done"

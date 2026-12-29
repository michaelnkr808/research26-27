#!/bin/bash
# Section 4, block env_gn0: GN0 and its bae environment, the GN-Matrix parquet of GNM_SPLIT and the InteriorGS scenes of
# the listed ids (stop D's setup, RUN-stopd.md section 3, "with an export"; its pins and checks), the downloads in
# dl_gn0.sh. No audio environment. The install part is NOT re-runnable (Miniconda -b -p, git clone, conda create).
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
# python and openssl are held at stop D's versions (results/stopd-v1/env/bae-conda-list.txt: python 3.10.22 hd9cb797_1,
# openssl 3.6.5): on 2026-12-07 conda-forge offered openssl 4.1.1 and the solver replaced CPython by
# python-3.10.8-0_native230_graalpy to take it, which has no ssl module (train-v1, first setup: pip could not download)
cconda install -c "nvidia/label/cuda-12.4.0" -c nvidia -c conda-forge cuda-toolkit=12.4 "$BAE_CONDA_PYTHON" "$BAE_CONDA_OPENSSL" -y
python -c "import sys, ssl, platform; assert platform.python_implementation() == 'CPython', platform.python_implementation(); print(sys.version.split()[0], ssl.OPENSSL_VERSION)" > $O/env/bae-python.txt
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
cdeact
rm -f $O/DL_GN0_DONE; bash $B/dl_gn0.sh; [ -f $O/DL_GN0_DONE ]
touch $O/ENV_GN0_DONE; step "env_gn0 done"

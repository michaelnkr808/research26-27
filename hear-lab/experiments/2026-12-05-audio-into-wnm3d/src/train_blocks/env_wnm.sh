#!/bin/bash
# Section 4, block env_wnm: the WNM-3D environment (route A check 2 RUN.md step 2 with stop A's pins, RUN-stopa.md 4a),
# then its downloads (dl_wnm.sh). The install part is NOT re-runnable (Miniforge -b -p, git clone, conda create).
BLOCK=env_wnm KIND=SETUP; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
step "4a WNM-3D environment"
cd $WS
wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
ext bash Miniforge3-Linux-x86_64.sh -b -p $MF
cact $MF base
conda create -n wnm_3d python=3.11 -y
cact $MF wnm_3d
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu129
printf '%s\n' $WNM_PINS > $TR/wnm-constraints.txt
export PIP_CONSTRAINT=$TR/wnm-constraints.txt
cconda install -c "nvidia/label/cuda-12.9.0" -c nvidia -c conda-forge cuda-toolkit=12.9 -y
git clone -q https://github.com/TeleHuman/WNM-3D.git $WNM
need_dir $WNM
cd $WNM && git checkout -q $WNM_COMMIT
[ "$(cap $WNM_COMMIT git -C $WNM rev-parse HEAD)" = $WNM_COMMIT ]
python -m pip install -e .
MAX_JOBS=8 python -m pip install flash-attn --no-build-isolation
python -m pip install huggingface_hub hf_xet
python -m pip install pyarrow
pip check > $O/env/wnm-pip-check.txt 2>&1
pip freeze > $O/env/wnm-pip-freeze.txt; conda list > $O/env/wnm-conda-list.txt; nvcc --version > $O/env/nvcc.txt
git -C $WNM rev-parse HEAD > $O/env/wnm3d-head.txt
python -c "import torch, torchvision, torchaudio, deepspeed, flash_attn, peft, transformers, huggingface_hub, pyarrow; [print(m.__name__, m.__version__) for m in (torch, torchvision, torchaudio, deepspeed, flash_attn, peft, transformers, huggingface_hub, pyarrow)]; print('cuda', torch.cuda.is_available())" > $O/env/wnm-pins.txt
chk grep -q '^cuda True' $O/env/wnm-pins.txt
python -c "import sitecustomize; print(sitecustomize.__file__)" > $O/env/preexisting-sitecustomize.txt 2>&1 || true
if grep -q '^/' $O/env/preexisting-sitecustomize.txt; then step "the image has its own sitecustomize (ours would shadow it)"; false; fi
rm -f $O/DL_WNM_DONE; bash $B/dl_wnm.sh; [ -f $O/DL_WNM_DONE ]
touch $O/ENV_WNM_DONE; step "env_wnm done"

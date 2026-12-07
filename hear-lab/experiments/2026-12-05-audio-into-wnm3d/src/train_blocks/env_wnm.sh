#!/bin/bash
# Section 4, block env_wnm: the WNM-3D environment (route A check 2 RUN.md step 2 with stop A's pins, RUN-stopa.md 4a),
# its downloads (step 4: the stage 3 release, Wan and T5 files, VGGT-Omega, the train_seen parquet) and their checks.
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
conda install -c "nvidia/label/cuda-12.9.0" -c nvidia -c conda-forge cuda-toolkit=12.9 -y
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
step "4b downloads (route A check 2 step 4)"
mkdir -p $WNM/checkpoints $GNM_DIR
hf download TeleEmbodied/GN-Matrix InteriorGS/InteriorGS_train_seen.parquet --repo-type dataset --revision $GNM_REV --local-dir $GNM_DIR
hf download TeleEmbodied/WNM-3D --include "wnm_3d_stage3_release/**" --local-dir $WNM/checkpoints --revision $STAGE3_REV
hf download Wan-AI/Wan2.2-TI2V-5B models_t5_umt5-xxl-enc-bf16.pth Wan2.2_VAE.pth --revision $WAN22_REV --local-dir $WNM/checkpoints/Wan2.2-TI2V-5B
hf download Wan-AI/Wan2.1-I2V-14B-480P models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth --revision $WAN21_REV --local-dir $WNM/checkpoints/Wan2.1-I2V-14B-480P
hf download google/umt5-xxl tokenizer_config.json tokenizer.json spiece.model special_tokens_map.json config.json --revision $UMT5_REV --local-dir $WNM/checkpoints/umt5-xxl
HF_TOKEN="$(cat $HFT)" hf download facebook/VGGT-Omega vggt_omega_1b_512.pt --revision $VGGT_REV --local-dir $WNM/checkpoints
cat > $O/env/downloads.sha256 <<'EOF'
e0e0ff763ed8bb6b855782e10f1577d676bc7abce2df0e46cea5d340a05963a5  wnm_3d_stage3_release/model-00001-of-00006.safetensors
3dd6a6ed2735b920badc8b58864ac567f921b5e1ab537f9c755e35e6c65ebd8c  wnm_3d_stage3_release/model-00002-of-00006.safetensors
9d82ec1b43fcb2a8ce39fe692993c8d5944a7620f086b61257b2d79dbf69b156  wnm_3d_stage3_release/model-00003-of-00006.safetensors
936913a457e1d5bce09acc2b5044db1d34524698cc5a838282d1d196875a326c  wnm_3d_stage3_release/model-00004-of-00006.safetensors
d7dffc1c6e31c343e991d82062bfd7c27b120bed9139c832354621042933d508  wnm_3d_stage3_release/model-00005-of-00006.safetensors
4b3ca202db5df95e571095844f5073a47e761cb94ad7f5be8c237d67c32b3944  wnm_3d_stage3_release/model-00006-of-00006.safetensors
7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d  Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth
20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36  Wan2.2-TI2V-5B/Wan2.2_VAE.pth
628c9998b613391f193eb67ff68da9667d75f492911e4eb3decf23460a158c38  Wan2.1-I2V-14B-480P/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth
EOF
( cd $WNM/checkpoints && sha256sum -c $O/env/downloads.sha256 ) > $O/env/downloads-check.txt 2>&1
[ "$(cap $VGGT_BYTES stat -c %s $WNM/checkpoints/vggt_omega_1b_512.pt)" = $VGGT_BYTES ]
sha256sum $WNM/checkpoints/vggt_omega_1b_512.pt > $O/env/vggt.sha256
step "env_wnm done"

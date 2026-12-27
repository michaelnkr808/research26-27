#!/bin/bash
# Section 4a, the downloads of env_wnm (route A check 2 step 4: the train_seen parquet unless WNM_PARQUET=0, the stage 3 release, Wan and
# T5 files, VGGT-Omega) and their checks. Re-runnable: hf download resumes and skips complete files (the 429 recovery,
# RUN-train.md section 4). Needs the token in tmpfs.
BLOCK=dl_wnm KIND=SETUP; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cact $MF wnm_3d
step "4b downloads (route A check 2 step 4)"
mkdir -p $WNM/checkpoints $GNM_DIR
[ "${WNM_PARQUET:-1}" = 0 ] || hub hf download TeleEmbodied/GN-Matrix InteriorGS/InteriorGS_train_seen.parquet --repo-type dataset --revision $GNM_REV --local-dir $GNM_DIR
hub hf download TeleEmbodied/WNM-3D --include "wnm_3d_stage3_release/**" --local-dir $WNM/checkpoints --revision $STAGE3_REV
hub hf download Wan-AI/Wan2.2-TI2V-5B models_t5_umt5-xxl-enc-bf16.pth Wan2.2_VAE.pth --revision $WAN22_REV --local-dir $WNM/checkpoints/Wan2.2-TI2V-5B
hub hf download Wan-AI/Wan2.1-I2V-14B-480P models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth --revision $WAN21_REV --local-dir $WNM/checkpoints/Wan2.1-I2V-14B-480P
hub hf download google/umt5-xxl tokenizer_config.json tokenizer.json spiece.model special_tokens_map.json config.json --revision $UMT5_REV --local-dir $WNM/checkpoints/umt5-xxl
HF_TOKEN="$(cat $HFT)" hub hf download facebook/VGGT-Omega vggt_omega_1b_512.pt --revision $VGGT_REV --local-dir $WNM/checkpoints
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
touch $O/DL_WNM_DONE; step "dl_wnm done"

# Sourced by trial.sh in $WNM, after common.sh (RUN-stopa.md section 7's launch_env.sh; values from the config).
HYDRA_EXTRA=()
if [ -n "${WNM_OVERRIDES_FILE:-}" ]; then
  [ -s "$WNM_OVERRIDES_FILE" ] || { echo "overrides file '$WNM_OVERRIDES_FILE' missing or empty"; return 1; }
  while IFS= read -r l || [ -n "$l" ]; do if [ -n "$l" ]; then HYDRA_EXTRA+=("$l"); fi; done < "$WNM_OVERRIDES_FILE"
fi
export NUM_GPUS=1 SAVE_STRATEGY=no AUTO_DOWNLOAD_WEIGHTS=false DEEPSPEED_CFG=zero2
export SEED="$(val train.seed)" LEARNING_RATE="$(val train.learning_rate)"
export INTERIORGS_DATA_ROOT=data/$DATA_NAME PRETRAINED_MODEL_PATH=checkpoints/wnm_3d_stage3_release
export VGGT_OMEGA_CKPT=checkpoints/vggt_omega_1b_512.pt PYTHONUNBUFFERED=1
caps "$(val train.threads)"
export STOPA_CONFIG=$CFG STOPA_AUDIO_DIR=$STORE PYTHONPATH=$X/src/stopa_hook

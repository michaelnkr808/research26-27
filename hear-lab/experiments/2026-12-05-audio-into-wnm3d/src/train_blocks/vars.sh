# Every path and fixed value of the training run (RUN-train.md), in this one place. Sourced by common.sh and timer.sh.
# Values the owner or the lead decides live in config-train.yaml and are read with `val` (stopa_measure.py value), which
# refuses any value still "pending". Ours unless a comment names the source.

if [ "${TRAIN_DRY:-0}" = 1 ]; then
  # dry walk on the Mac (test_train_blocks.py): a scratch root instead of /workspace, the repository this file is in
  WS=${TRAIN_DRY_ROOT:?TRAIN_DRY_ROOT must name a scratch folder in dry mode}
  REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)
else
  WS=/workspace
  REPO=/workspace/tr/repo                       # section 3: git archive of one commit
fi
TR=$WS/tr                                       # the run's own folder on the machine
B=$REPO/hear-lab/experiments/2026-12-05-audio-into-wnm3d/src/train_blocks
X=$REPO/hear-lab/experiments/2026-12-05-audio-into-wnm3d
S2=$REPO/hear-lab/experiments/2026-11-26-step2-audio-check
CFG=$X/${TRAIN_CFG_NAME:-config-train.yaml}
# the dry walk may point at a temporary copy with the owner's values set (dry mode only; test_train_blocks.py)
if [ "${TRAIN_DRY:-0}" = 1 ] && [ -n "${TRAIN_DRY_CFG:-}" ]; then CFG=$TRAIN_DRY_CFG; fi
INPUTS=$X/results/${TRAIN_INPUTS_NAME:-train-inputs-v2}   # the store and the id lists, uploaded into the archive's folder (section 3)
STORE=$INPUTS/store
KEPT=$TR/inputs/stopd                           # stop D's kept pose files: $KEPT/export/poses/<id>.json (section 3)
EXPORT=$TR/export                               # this machine's pose export and videos (not copied off: InteriorGS-derived)
VCLI=$TR/vastcli                                # the vastai CLI for the timer (stop A's 2a)
HFT=/dev/shm/hft                                # the Hugging Face token, tmpfs only (section 3a), deleted after setup
HFT2=/dev/shm/hft2
ENVIRON=/proc/1/environ                         # the container's start-up environment (CONTAINER_ID, CONTAINER_API_KEY)
VKEY=$HOME/.config/vastai/vast_api_key          # mode 600; the CLI reads it by itself
HF_TOKEN_FILES="$HOME/.cache/huggingface/token $HOME/.cache/huggingface/stored_tokens"   # must not exist after setup
if [ "${TRAIN_DRY:-0}" = 1 ]; then
  HFT=$TR/dry_hft; HFT2=$TR/dry_hft2; ENVIRON=$TR/dry_environ; VKEY=$TR/dry_vast_api_key; HF_TOKEN_FILES="$TR/dry_hf_token"
fi

# --- WNM-3D (route A check 2 RUN.md steps 2, 4, 5; stop A's pins, RUN-stopa.md 4a)
MF=$WS/miniforge3
WPY=$MF/envs/wnm_3d/bin/python                  # the wnm_3d environment's python (reads the config: numpy, yaml)
WNM=$WS/WNM-3D
WNM_COMMIT=7fe2d5f93a8dc4e2a5a2ec6fe174746928ecdcbb
GNM_DIR=$TR/gn_matrix                           # the train_seen parquet for the converter
DATA_NAME=interiorgs_lerobot_train
DATA=$WNM/data/$DATA_NAME
GNM_REV=50a68253b5436f0595779cd3f91baf65228a0238
STAGE3_REV=5b8c08dd52028ef4a29e7b87966f27582032fb4f
WAN22_REV=921dbaf3f1674a56f47e83fb80a34bac8a8f203e
WAN21_REV=6b73f84e66371cdfe870c72acd6826e1d61cf279
UMT5_REV=66cb9e7e85526fe440a945569e42c72fb6cbc0ad
VGGT_REV=1041e80fc0e911235d3426b0a3d9a81075111a53
VGGT_BYTES=4576706117
WNM_PINS="torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 deepspeed==0.20.0 flash_attn==2.8.3.post2 peft==0.5.0 transformers==4.51.3 huggingface_hub==0.36.2 pyarrow==23.0.1"

# --- GN0 and its bae environment, InteriorGS (stop D's setup, RUN-stopd.md section 3, "with an export")
GW=$WS/gn0
GMC=$GW/miniconda3
GN0=$GW/GN0
MINICONDA=Miniconda3-py313_25.11.1-1-Linux-x86_64.sh
MINICONDA_SHA=e0b10e050e8928e2eb9aad2c522ee3b5d31d30048b8a9997663a8a460d538cef
GN0_COMMIT=c92778118542bf1dd7d437855d06e0d822e8361d
GNBT_COMMIT=0ce83677532591c582b0c8a2879ab431a1efff18
BAE_PINS="torch==2.4.0+cu124 torchvision==0.19.0+cu124 torchaudio==2.4.0+cu124 numpy==2.2.6 gsplat==1.5.3+pt24cu124"
BAE_CONDA_PYTHON="python=3.10.22=hd9cb797_1"      # stop D's and stop A's bae (their env/bae-conda-list.txt)
BAE_CONDA_OPENSSL="openssl=3.6.5"
PARQUET_SHA=dadaedec2255e8734fb87f8198f2eea7325c9a8353d0c06b676abfceed10259c
GNM_SPLIT=${GNM_SPLIT:-train_seen}
case $GNM_SPLIT in
  train_seen) ;;
  test_unseen) PARQUET_SHA=de4fd64a4e27ef552017eebf43aeb02992618b49c8800aa9bbc09dd30a0e1347 ;;
  *) echo "no GN-Matrix split $GNM_SPLIT"; exit 2 ;;
esac
INTERIORGS_REV=334dfeea4e0241033b4e5de97c01bc7c9c080530
SCENE_FILES="3dgs_compressed.ply labels.json structure.json occupancy.json occupancy.png"

# --- the run
N_IDS=462                                       # results/train-inputs-v2/available_ids.txt; data.sh checks it against the
                                                # uploaded list and counts.json ("available") before anything uses it
TIMED_RUN=timed                                 # the timed run (at train.batch) whose median sets the overfit steps and the guard
ZI_FP32_REL_TOL=1e-6                            # the zero-init rule's part (2): each loss's relative difference at most
                                                # this. Planning's value, fixed before any run (PLAN note "2026-12-07:
                                                # training build notes", item 8); never loosened on the machine
# the dry walk may stand another value in (dry mode only; the walk's own test checks that "pending" is refused)
if [ "${TRAIN_DRY:-0}" = 1 ] && [ -n "${TRAIN_DRY_ZI_TOL:-}" ]; then ZI_FP32_REL_TOL=$TRAIN_DRY_ZI_TOL; fi
SMI_FIELDS=timestamp,utilization.gpu,memory.used,memory.total,power.draw

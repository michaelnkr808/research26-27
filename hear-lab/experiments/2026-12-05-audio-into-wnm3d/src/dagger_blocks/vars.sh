B=$X/src/dagger_blocks
CHK=$X/config-dagger-checks.yaml
ROOMS=$X/config-dagger-rooms.yaml
A1CFG=$X/config-dagger-a1.yaml
SAMPLERS=$X/config-sampler-diag.yaml
NEWSHA=$O/env/new_weights_sha256
FS1RUN=$X/results/train-fs1/runs/train
LISTS=$X/results/dagger-inputs-v1
DEVIDS=$X/results/evalfs1-inputs/dev_set_ids.txt
LOOP=$TR/loop
BRINGUP=$REPO/hear-lab/experiments/2026-11-29-midasheng-spatial-bringup
RLR=$LOOP/rlr-audio-propagation
HRTF=$LOOP/hrtf/mit_kemar_normal_pinna.sofa
SOUND=$TR/inputs/telephone.wav
SCENES=$GN0/data/scene_datasets/InteriorGS
GNP=$GN0/data/datasets/GN_Matrix/InteriorGS/InteriorGS_train_seen.parquet
EXPCFG=$O/env/train_seen.yaml
WIN=$O/windows
HFT2=/dev/shm/hft2
if [ "$DRY" = 1 ]; then HFT2=$TR/dry_hft2; fi
PIN_CHECK='import sys; from importlib.metadata import version; p = [x.split("==") for x in sys.argv[1:]]; bad = [(n, version(n)) for n, v in p if version(n).split("+")[0] != v.split("+")[0]]; print("differ:", bad); sys.exit(bool(bad))'
cval() { local CFG=$CHK; val "$@"; }
real() { if [ "$DRY" = 1 ]; then dlog python "$@"; "${TRAIN_DRY_PY:?}" "$@"; else python "$@"; fi; }
made() { if [ "$DRY" = 1 ]; then "${TRAIN_DRY_PY:?}" "${DAGGER_DRY_FAKE:?}" "$@"; fi; }
loop_pass() {
  if [ "$DRY" = 1 ]; then dlog bash stope_run.sh "$@"; made pass "$@"; return; fi
  env GN0_ROOT=$GN0 bash stope_run.sh "$@"
}
AUDIO_ARGS="--scenes-root $SCENES --rlr-root $RLR --hrtf $HRTF --sound $SOUND --e1-model-dir $LOOP/model --gain-file $X/results/evalfs1-inputs/gain.json"
end_here() { step "$1"; echo "$1" > $O/ENDED; }
is_dagger_cfg() { [ "$(basename "$CFG")" = config-train-dagger.yaml ] || { step "the blocks read $CFG, not config-train-dagger.yaml (start the chain with dagger_blocks/main.sh)"; false; }; }

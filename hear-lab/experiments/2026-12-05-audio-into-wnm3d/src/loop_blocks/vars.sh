LOOP=$TR/loop
RLR=$LOOP/rlr-audio-propagation
HRTF=$LOOP/hrtf/mit_kemar_normal_pinna.sofa
SOUND=$TR/inputs/telephone.wav
SCENES=$GN0/data/scene_datasets/InteriorGS
PIN_CHECK='import sys; from importlib.metadata import version; p = [x.split("==") for x in sys.argv[1:]]; bad = [(n, version(n)) for n, v in p if version(n).split("+")[0] != v.split("+")[0]]; print("differ:", bad); sys.exit(bool(bad))'
AUDIO_ARGS="--scenes-root $SCENES --rlr-root $RLR --hrtf $HRTF --sound $SOUND --e1-model-dir $LOOP/model --gain-file $X/results/evalfs1-inputs/gain.json"
made() { if [ "$DRY" = 1 ]; then "${TRAIN_DRY_PY:?}" "${LOOP_DRY_FAKE:?}" "$@"; fi; }
loop_pass() {
  if [ "$DRY" = 1 ]; then dlog bash stope_run.sh "$@"; made pass "$@"; return; fi
  env GN0_ROOT=$GN0 bash stope_run.sh "$@"
}
host_check() {
  local hrc=0
  step "H host check: Step 2 episode 0710_841546_440 with the run's settings (stop D's command). RULE: the reference render's sha256, else this host is not used"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python stopd_audio.py hostcheck --run $O --poses-dir $X/results/evalfs1-inputs/poses --scenes-root $LOOP/scenes-hc \
    --rlr-root $RLR --hrtf $HRTF --sound $SOUND --workers 1 || hrc=$?
  made hostcheck || hrc=$?
  if [ $hrc -eq 4 ]; then touch $O/HOST_MISMATCH; step "HOST MISMATCH: this host does not reproduce the reference render (host_check.json)"; fi
  return $hrc
}

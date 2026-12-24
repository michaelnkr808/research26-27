#!/bin/bash
set -eEuo pipefail
W=/workspace/evalfs1; R=$W/out/eval-fs1; COMMIT=$1; WNM=/workspace/WNM-3D
RE=$W/repo/hear-lab/experiments; E=$RE/2026-12-05-audio-into-wnm3d; S2=$RE/2026-11-26-step2-audio-check
CFG=$E/config-eval-fs1.yaml; D=$E/config-sampler-diag.yaml; PA=$R/parta; STOP_AT=$(cat /workspace/tr/stop_at)
RLR=$W/rlr-audio-propagation; HRTF=$W/hrtf/mit_kemar_normal_pinna.sofa; SND=$W/inputs/telephone.wav
SCN=/workspace/GN0/data/scene_datasets/InteriorGS
export REPO_COMMIT=$COMMIT
trap 'echo "RUN FAILED at line $LINENO"; python3 $S2/src/make_manifest.py $R || true; touch $W/out/RUN_FAILED' ERR
step() { echo "$(date -u +%FT%TZ) $*" | tee -a $R/steps.log; }
fail() { step "$2"; touch $W/out/$1; python3 $S2/src/make_manifest.py $R || true; touch $W/out/RUN_FAILED; exit 1; }
source /workspace/miniforge3/etc/profile.d/conda.sh; cd $E/src
cact() { set +u; conda activate "$1"; set -u; }; cdeact() { set +u; conda deactivate; set -u; }
yv() { /workspace/miniforge3/envs/bae/bin/python -c 'import sys,yaml; d=yaml.safe_load(open(sys.argv[1]))
for k in sys.argv[2:]: d=d[k]
print(d)' $CFG "$@"; }
NR=$(yv episodes recheck_n)
AUD="--scenes-root $SCN --rlr-root $RLR --hrtf $HRTF --sound $SND --e1-model-dir $W/model --gain-file $W/inputs/gain.json"
bpass() {
  local N=$1 S=$2 rc=0
  step "$N: T intact on the recheck's $NR ids, sampler $S. RULE (PLAN amendment 2026-12-23, items 3 and 5): closedloop_plumbing.py's line is this pass's gate; no reading of M1 or M2; a fail does not stop part A"
  cact bae; python stope_analyze.py --config $CFG init-run $R/$N; cdeact
  cp $R/recheck/ids.txt $R/$N/ids.txt
  bash stope_run.sh --variant T --condition intact --sampler-config $D --sampler $S --run-root $R/$N --ids $R/$N/ids.txt --repo-commit $COMMIT --config $CFG $AUD || rc=$?
  step "$N ended with exit $rc"
  cact bae
  python closedloop_plumbing.py --config $CFG --run $R/$N/runs/T --ids $R/$N/ids.txt --out $R/$N/plumbing.json > $R/$N/plumbing.log 2>&1 || true
  cat $R/$N/runs/T/launch_*/server.log > $W/server-$N.log 2>/dev/null || true
  python sampler_arms.py check-log --config $D --arm $S --log $W/server-$N.log > $R/$N/sampler.log 2>&1 || true
  cdeact
  step "$N GATE: $(tail -n 1 $R/$N/plumbing.log); $(tail -n 1 $R/$N/sampler.log)"
}
ablock() {
  local n=$1 rc=0; shift
  TRAIN_CFG_NAME=config-train-fs1.yaml bash "$@" > $PA/blocks/$n.log 2>&1 || rc=$?
  step "part A $n ended with exit $rc"
  return $rc
}
A=ok
if [ "${2:-}" != arms ]; then
cact step2audio
step "H host check: Step 2 episode 0710_841546_440 with the run's settings (stop D's command)"
rc=0; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python stopd_audio.py hostcheck --run $R --poses-dir $W/inputs/poses --scenes-root $W/scenes-hc \
  --rlr-root $RLR --hrtf $HRTF --sound $SND --workers 1 || rc=$?
[ $rc -eq 4 ] && fail HOST_MISMATCH "HOST MISMATCH: this host does not reproduce the reference render; not used (host_check.json)"
[ $rc -eq 0 ]
step "S the scene check of the 279 development ids; the run needs all 279 to build Step 2's mesh"
python stope_audio_service.py --config $CFG check-scenes --ids $W/inputs/candidates.txt --scenes-root $SCN --rlr-root $RLR --out $R/scenes_checked.json
cdeact; cact bae
python stope_analyze.py --config $CFG pick --checked $R/scenes_checked.json --out $R/ids.txt
python stope_analyze.py --config $CFG check-config --ids $R/ids.txt --candidates $W/inputs/dev_set_ids.txt
python stope_analyze.py --config $CFG init-run $R/recheck
head -n $NR $R/ids.txt > $R/recheck/ids.txt
cdeact
step "RECHECK. RULE (R-E (a), amendment 2026-12-07; stop E's rules 1 and 2, amendment 2026-12-06): R and Z0 on the first $NR picked ids, Z0 with both audio streams; the run goes on only if Z0 finished all with 0 audio problems and Z0 equals R on every episode and field ('pass'); R2 runs only to tell 'void' from 'fail'; else RECHECK_FAILED and neither part runs"
bash stope_run.sh --variant R --run-root $R/recheck --ids $R/recheck/ids.txt --repo-commit $COMMIT --config $CFG
bash stope_run.sh --variant Z0 --run-root $R/recheck --ids $R/recheck/ids.txt --repo-commit $COMMIT --config $CFG $AUD
cact bae
python stope_analyze.py --config $CFG report --run $R/recheck | tee $R/recheck/report-1.log
REP=$R/recheck/report-1.log
if grep -q "^\[proposed rule\] R2 needed" $REP; then
  cdeact
  bash stope_run.sh --variant R2 --run-root $R/recheck --ids $R/recheck/ids.txt --repo-commit $COMMIT --config $CFG
  cact bae
  python stope_analyze.py --config $CFG report --run $R/recheck | tee $R/recheck/report-2.log
  REP=$R/recheck/report-2.log
fi
cdeact
grep -q "^\[Z0\] finished $NR of $NR; queries [0-9]*, audio problems 0$" $REP || fail RECHECK_FAILED "RECHECK FAILED: Z0's plumbing (see $REP)"
grep -q "^\[proposed rule\] pass:" $REP || fail RECHECK_FAILED "RECHECK FAILED: $(grep '^\[proposed rule\]' $REP)"
step "RECHECK PASSED"
WS=$(yv server trained_weights sha256); WF=$E/$(yv server trained_weights file)
t0=$(date +%s); until [ -f $W/inputs/WEIGHTS_DONE ]; do [ $(( $(date +%s) - t0 )) -lt 3600 ] || fail RUN_FAILED "the weights did not arrive within 60 min"; sleep 30; done
echo "$WS  $WF" | sha256sum -c --quiet
step "weights $WF sha256 $WS"
step "PLUMBING (section 11): the release folder's conf.yaml and config.json against train-fs1's. RULE: exit 0 goes on; 9 (they differ) is CHECKPOINT_DIFFERS; any other exit is CHECKPOINT_COMPARE_FAILED; both stop the run before part B and part A"
cact bae
rc=0; python stope_ckpt.py compare --config $CFG --model-path $WNM/checkpoints/wnm_3d_stage3_release --out $R/env/checkpoint_compare.json || rc=$?
cdeact
[ $rc -eq 9 ] && fail CHECKPOINT_DIFFERS "CHECKPOINT DIFFERS: the release folder builds differently from train-fs1's files ($R/env/checkpoint_compare.json)"
[ $rc -eq 0 ] || fail CHECKPOINT_COMPARE_FAILED "the checkpoint comparison exited $rc"
bpass B1 S2
bpass B2 S1
step "PART A. RULE (PLAN amendment 2026-12-23, items 2 and 4): S0 must reproduce train-fs1's saved blocks, else no other sampler is run or read; then S1 and S2 against S0; sampler_read.py's last line names the sampler or none"
ablock data $E/src/targeted_blocks/data.sh || A=stopped
if [ $A = ok ]; then ablock pconf $E/src/diag_blocks/pconf.sh || A=stopped; fi
if [ $A = ok ]; then ablock S0 $E/src/diag_blocks/pactions.sh S0 || A=stopped; fi
else
  for f in $PA/S0_DONE $R/B1/plumbing.json $R/B2/plumbing.json; do [ -f $f ]; done
  F=$PA/failed-$(date -u +%H%M%S); mkdir $F
  for f in $PA/actions/S[12] $PA/actions/S[12].log $PA/S[12].nvidia-smi.csv $PA/guard_S[12].txt $PA/S[12]_* $PA/RUN_FAILED $PA/parta.json $PA/parta.log $R/partb.json $R/partb.log; do [ ! -e $f ] || mv $f $F/; done
  for n in S1 S2; do [ ! -e $PA/blocks/$n.log ] || mv $PA/blocks/$n.log $F/block-$n.log; done
  rm -f $W/out/WORK_DONE $W/out/RUN_FAILED
  step "PART A AGAIN from S1 at $COMMIT, on the kept S0; the stopped arms are in $F"
fi
REF=$E/results/train-fs1/actions/actions.jsonl; STEPS=$E/results/targeted-sets-v1/steps.jsonl
rc=0; cact bae; python sampler_read.py a0 --config $D --runs $PA/actions --reference $REF --out $PA/a0.json > $PA/a0.log 2>&1 || rc=$?; cdeact
step "part A: $(tail -n 1 $PA/a0.log)"
if [ $rc -eq 0 ]; then
  ablock S1 $E/src/diag_blocks/pactions.sh S1 || true
  ablock S2 $E/src/diag_blocks/pactions.sh S2 || true
fi
cact bae; python sampler_read.py parta --config $D --runs $PA/actions --reference $REF --steps $STEPS --out $PA/parta.json > $PA/parta.log 2>&1 || true; cdeact
step "part A: $(tail -n 1 $PA/parta.log)"
PASSES="--run B1=$R/B1/runs/T --run B2=$R/B2/runs/T"
if [ "$(tail -n 1 $PA/parta.log)" = "SAMPLER S0" ]; then
  rc=0; cact bae; python stopa_measure.py budget --config $D --step closed_loop_pass --stop-at $STOP_AT > $PA/guard_B3.txt 2>&1 || rc=$?; cdeact
  step "B3 guard: $(tail -n 1 $PA/guard_B3.txt)"
  if [ $rc -eq 0 ]; then bpass B3 S0; PASSES="$PASSES --run B3=$R/B3/runs/T"; fi
fi
cact bae; python sampler_read.py partb $PASSES --out $R/partb.json | tee $R/partb.log; cdeact
cp $CFG $R/env/config-eval-fs1.yaml.txt; cp $D $R/env/config-sampler-diag.yaml.txt
step "done (the manifest is written next, after this last steps.log line)"
python3 $S2/src/make_manifest.py $R
touch $W/out/WORK_DONE

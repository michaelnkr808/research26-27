#!/bin/bash
# Render this experiment's Job templates (experiments/2026-11-30-action-first-frame-mask; RUN.md). Runs on the Mac (bash 3.2)
# or Linux; reads only the templates and, with --commit, git objects; writes one file into jobs/rendered/. Never contacts the
# cluster. Derived from ../../2026-11-15-pretrained-start-pairings/jobs/render.sh (train and clean kinds only), with:
# configs none, dinov3, c-radiov4, and the pair dinov3+c-radiov4 (experiments/2026-12-04-first-frame-mask-pair) only; training seed 0 only; runs on stacking-encoders-runs (/mnt/runs/runs) in afm-<cfgk>-s0;
# the evaluation seed (41, 42, 43) a required argument of clean; stage 2's per-config values (caps, memory, checkpoint
# interval, clean rates from stage 1's and stage 2's smokes).
#
#   render.sh train <config> [--micro-batch 8|4] [--commit C]
#   render.sh clean <config> <evalseed> --model-sha SHA [--parallel P (1-4)] [--envs N] [--try T] [--commit C]
#   render.sh lp    <config> --model-sha SHA [--parallel P (1-16)] [--envs N] [--try T] [--commit C]   (PLAN Amendments 2026-12-03:
#     16 shards of the 30,090 LIBERO-Plus rollouts, evaluation seeds 41, 42, 43 inside one Job)
#   common: [--out-dir DIR]
set -euo pipefail

die() { echo "render.sh: $*" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)

[ $# -ge 2 ] || die "usage: render.sh train|clean|lp <config> [evalseed] [options] (see the header)"
KIND=$1; CONFIG=$2; shift 2
SEED=0; EVAL_SEED=""
case $KIND in
  train) ;;
  clean) [ $# -ge 1 ] || die "clean needs an evaluation seed (41, 42 or 43)"; EVAL_SEED=$1; shift
         case $EVAL_SEED in 41|42|43) ;; *) die "evaluation seed '$EVAL_SEED' must be 41, 42 or 43 (PLAN Evaluation)" ;; esac ;;
  lp) ;;
  *) die "kind must be train, clean or lp, not '$KIND'" ;;
esac
case $CONFIG in
  none|dinov3|c-radiov4|dinov3+c-radiov4) ;;   # the pair: experiments/2026-12-04-first-frame-mask-pair (its PLAN "Design")
  *) die "config '$CONFIG' is not one of none dinov3 c-radiov4 dinov3+c-radiov4 (PLAN Configurations)" ;;
esac
CFGK=$(echo "$CONFIG" | tr '+' '-')   # Kubernetes names allow no +

MB=8; RUNS_PVC=stacking-encoders-runs; COMMIT=""; MODEL_SHA=""; ENVS=4; TRY=1; PARALLEL=4; OUTDIR="$HERE/rendered"
while [ $# -gt 0 ]; do
  case $1 in
    --micro-batch) MB=$2; shift 2 ;;
    --commit) COMMIT=$2; shift 2 ;;
    --model-sha) MODEL_SHA=$2; shift 2 ;;
    --envs) ENVS=$2; shift 2 ;;
    --try) TRY=$2; shift 2 ;;
    --parallel) PARALLEL=$2; shift 2 ;;
    --out-dir) OUTDIR=$2; shift 2 ;;
    *) die "unknown option '$1'" ;;
  esac
done
num() { [[ "$2" =~ ^[0-9]+$ ]] && [ "$2" -ge 1 ] || die "$1 must be a positive integer, not '$2'"; }
num --envs "$ENVS"; num --try "$TRY"; num --parallel "$PARALLEL"
[ "$MB" = 8 ] || [ "$MB" = 4 ] || die "--micro-batch must be 8 or 4 (stage 2 micro-batch rule)"
[ -z "$COMMIT" ] || [[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || die "--commit must be a 40-hex commit"
[ -z "$MODEL_SHA" ] || [[ "$MODEL_SHA" =~ ^[0-9a-f]{64}$ ]] || die "--model-sha must be a sha256"
ceil() { echo $(( ($1 + $2 - 1) / $2 * $2 )); }

RUN_ROOT=/mnt/runs/runs
RUN_DIR=$RUN_ROOT/afm-$CFGK-s$SEED          # never stage 2's pairings-<cfgk>-s0 or stage 1's baseline-none-s0

SED=()
add() { SED+=(-e "s|$1|$2|g"); }
add __CFG__ "$CONFIG"; add __CFGK__ "$CFGK"; add __SEED__ "$SEED"; add __RUNS_PVC__ "$RUNS_PVC"; add __ENVS__ "$ENVS"
add __RUN_DIR__ "$RUN_DIR"; add __TRY__ "$TRY"

case $KIND in
  train)
    # stage 2's per-config values (../../2026-11-15-pretrained-start-pairings/jobs/render.sh; none as stage 1)
    case $CONFIG in
      none)             CAP_H=62; MEMR=32Gi; MEML=38Gi; CK_S=700; CK_L=500 ;;
      dinov3|c-radiov4) CAP_H=63; MEMR=40Gi; MEML=48Gi; CK_S=700; CK_L=500 ;;
      dinov3+c-radiov4) CAP_H=65; MEMR=64Gi; MEML=76Gi; CK_S=600; CK_L=500 ;;   # the stage 2 pair's (its rendered job-train-dinov3-c-radiov4-s0.yaml; PR #74 memory)
    esac
    CAP=$(( CAP_H * 3600 )); POD=$(ceil $(( CAP + 4680 )) 3600); JOBD=$(( (CAP_H + 34) * 3600 ))
    add __MICRO_BATCH__ "$MB"; add __CKPT_L40S__ "$CK_S"; add __CKPT_L40__ "$CK_L"; add __TRAIN_TIMEOUT_S__ "$CAP"
    add __POD_DEADLINE_S__ "$POD"; add __JOB_DEADLINE_S__ "$JOBD"; add __MEM_REQ__ "$MEMR"; add __MEM_LIM__ "$MEML"
    add __RUN_ROOT__ "$RUN_ROOT"
    TPL=job-train.template.yaml; NAME=job-train-$CFGK-s$SEED.yaml
    SUMMARY="train $CONFIG seed $SEED --action-mask first_frame: micro-batch $MB, ckpt-every L40S $CK_S / L40 $CK_L, cap ${CAP_H} h, pod ${POD} s, Job ${JOBD} s, memory $MEMR / $MEML, out $RUN_DIR"
    ;;
  clean)
    [ -n "$MODEL_SHA" ] || die "clean needs --model-sha (the training pod's === MODEL line)"
    # timing-only clean episodes per pod-hour from the smokes: none stage 1 (215), dinov3 145, c-radiov4 143 (stage 2 renders)
    case $CONFIG in none) CLEAN_RATE=215 ;; dinov3) CLEAN_RATE=145 ;; c-radiov4) CLEAN_RATE=143 ;; dinov3+c-radiov4) CLEAN_RATE=160 ;; esac   # pair: stage 2's render
    CAP=$(ceil $(( (3600000 + CLEAN_RATE - 1) / CLEAN_RATE )) 100)
    [ "$PARALLEL" -le 4 ] || die "--parallel $PARALLEL exceeds the 4 clean shards"
    WAVES=$(( (4 + PARALLEL - 1) / PARALLEL )); [ "$WAVES" -ge 2 ] || WAVES=2
    POD=$(ceil $(( 1800 + CAP + 120 )) 600); JOBD=$(ceil $(( 72000 + (WAVES + 2) * POD )) 3600)
    add __ROLLOUT_CAP_S__ "$CAP"; add __POD_DEADLINE_S__ "$POD"; add __JOB_DEADLINE_S__ "$JOBD"; add __PARALLEL__ "$PARALLEL"
    add __MODEL_SHA__ "$MODEL_SHA"; add __EVAL_SEED__ "$EVAL_SEED"
    TPL=job-clean-eval.template.yaml; NAME=job-clean-$CFGK-s$SEED-e$EVAL_SEED.yaml
    SUMMARY="clean $CONFIG seed $SEED evaluation seed $EVAL_SEED: 4 shards, parallel $PARALLEL, rate $CLEAN_RATE/h, cap $CAP s, pod $POD s, Job $JOBD s, envs $ENVS, try $TRY, checkpoint $RUN_DIR"
    ;;
  lp)
    [ -n "$MODEL_SHA" ] || die "lp needs --model-sha (the training pod's === MODEL line)"
    # stage 2's protocol and arithmetic (../../2026-11-15-pretrained-start-pairings/jobs/render.sh lp): 16 shards of the 30,090
    # rollouts; the LIBERO-Plus rate per config is the one stage 2 rendered its LIBERO-Plus Jobs with (its jobs/rendered/job-lp-*-s0.yaml
    # first lines: none 166, dinov3 140, c-radiov4 135 timing-only episodes per pod-hour); it sets the caps only
    NSHARDS=16
    case $CONFIG in none) LP_RATE=166 ;; dinov3) LP_RATE=140 ;; c-radiov4) LP_RATE=135 ;; dinov3+c-radiov4) LP_RATE=124 ;; esac   # pair: stage 2's render
    [ "$PARALLEL" -le "$NSHARDS" ] || die "--parallel $PARALLEL exceeds the $NSHARDS shards"
    PER=$(( (30090 + NSHARDS - 1) / NSHARDS ))
    CAP=$(ceil $(( (2 * PER * 3600 + LP_RATE - 1) / LP_RATE )) 100)
    POD=$(ceil $(( 1800 + CAP + 120 )) 600)
    WAVES=$(( (NSHARDS + PARALLEL - 1) / PARALLEL ))
    JOBD=$(ceil $(( 72000 + (WAVES + 2) * POD )) 3600)
    add __ROLLOUT_CAP_S__ "$CAP"; add __POD_DEADLINE_S__ "$POD"; add __JOB_DEADLINE_S__ "$JOBD"
    add __NSHARDS__ "$NSHARDS"; add __PARALLEL__ "$PARALLEL"; add __MODEL_SHA__ "$MODEL_SHA"
    TPL=job-lp-eval.template.yaml; NAME=job-lp-$CFGK-s$SEED.yaml
    SUMMARY="lp $CONFIG seed $SEED: $NSHARDS shards of <= $PER rollouts (evaluation seeds 41, 42, 43), parallel $PARALLEL, rate $LP_RATE/h, cap $CAP s, pod $POD s, Job $JOBD s, envs $ENVS, try $TRY, checkpoint $RUN_DIR"
    ;;
esac

mkdir -p "$OUTDIR"; OUT=$OUTDIR/$NAME; TMP=$OUT.tmp
{
  echo "# RENDERED by jobs/render.sh from jobs/$TPL: $SUMMARY"
  sed "${SED[@]}" "$HERE/$TPL"
} > "$TMP"
# Hugging Face token: not mounted for config none (stage 1 mounted no secret)
if [ "$CONFIG" = none ]; then grep -v '@HFTOKEN' "$TMP" > "$TMP.2"; mv "$TMP.2" "$TMP"; fi
if [ -n "$COMMIT" ]; then
  git -C "$REPO" cat-file -e "$COMMIT^{commit}" || die "commit $COMMIT not found"
  sed "s/{name: SRC_GIT_COMMIT, value: FILL_AT_SUBMIT}/{name: SRC_GIT_COMMIT, value: $COMMIT}/" "$TMP" > "$TMP.2"; mv "$TMP.2" "$TMP"
  for f in $(grep -v '^ *#' "$TMP" | grep -o 'FILL_SHA_[A-Za-z0-9_.]*' | sed 's/^FILL_SHA_//' | sort -u); do
    h=$(git -C "$REPO" show "$COMMIT:world-model-stacking-encoders/src/$f" | shasum -a 256 | cut -c1-64)
    sed "s/FILL_SHA_$f /$h /" "$TMP" > "$TMP.2"; mv "$TMP.2" "$TMP"
  done
  [ "$(grep -c "value: $COMMIT}" "$TMP")" = 1 ] || die "commit not rendered exactly once"
  [ "$(grep -v '^ *#' "$TMP" | grep -c -E 'FILL_SHA_|FILL_AT_SUBMIT' || true)" = 0 ] || die "a FILL_SHA_ or FILL_AT_SUBMIT placeholder is left"
fi
LEFT=$(grep -v '^ *#' "$TMP" | grep -o '__[A-Z0-9_]*__' | sort -u | tr '\n' ' ' || true)
[ -z "$LEFT" ] || die "placeholders left in $OUT: $LEFT"
mv "$TMP" "$OUT"
echo "wrote $OUT"
echo "  $SUMMARY"
echo "  remaining FILL_ placeholders: $(grep -v '^ *#' "$OUT" | grep -o 'FILL_[A-Z_]*[A-Za-z0-9_.]*' | sort -u | tr '\n' ' ' || true)"

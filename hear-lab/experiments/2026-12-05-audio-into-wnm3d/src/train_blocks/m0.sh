#!/bin/bash
# Section 8: M0 on the final weights. stopa_measure.py losses --weights on the held-out ids, m0.frames_per_episode kept
# frames per id evenly spaced, one noise draw (the same noise and timestep for every condition of a sample), the
# conditions of m0.conditions; then train_m0.py (the S3-14 gate on intact minus swapped).
BLOCK=m0 KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cact $MF wnm_3d
cd $X/src
W="--config $CFG --wnm3d-root $WNM --dry-run-log $O/dryrun.log --audio-dir $STORE"
SHARE=$(val train.heldout_share)
case "$SHARE" in
  0.1|0.10) FPE=$(val m0.frames_per_episode.h10) ;;
  0.2|0.20) FPE=$(val m0.frames_per_episode.h20) ;;
  *) step "train.heldout_share $SHARE has no m0.frames_per_episode"; false ;;
esac
CONDS=$(val m0.conditions); PICK=$(val m0.pick); MS=$(val m0.max_scan)
HELD=$(val train.heldout_ids_file --path)
[ "$(val m0.noise_draws)" = 1 ] || { step "m0.noise_draws other than 1 is not built (losses draws one noise per sample)"; false; }
step "8 M0: held-out losses with the final weights ($FPE frames per id, $PICK, conditions $CONDS)"
python stopa_measure.py losses $W --weights $O/runs/train/model.safetensors --episodes $HELD --per-episode $FPE --pick $PICK --max-scan $MS --conditions $CONDS --out $O/m0
step "8 M0 read-out. RULE (S3-14): the 95 % scene-bootstrap interval of intact minus swapped (action loss) contains 0: null at this size, closed-loop evaluation is not asked for; else the interval says which way. Intact minus off read the same way; A5's two conditions reported only"
python train_m0.py --losses $O/m0/losses.jsonl --config $CFG --out $O/m0/m0.json | tee -a $O/steps.log
touch $O/M0_DONE; step "M0 done"

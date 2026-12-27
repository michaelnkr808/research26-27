run_block() {
  local mk; mk=$(done_marker $1); rm -f $O/$mk
  step "block $1"
  bash $(script_of $1) > $O/blocks/$1.log 2>&1 || return $?
  [ -f $O/$mk ] || { step "block $1 ended without $mk"; return 99; }
}
chain_failed() { [ -f $O/SETUP_FAILED ] || [ -f $O/RUN_FAILED ] || [ -f $O/RECHECK_FAILED ]; }
run_chain() {
  local start=$1 go=0 b rc
  case " $BLOCKS " in *" $start "*) ;; *) step "unknown start block '$start' (one of: $BLOCKS)"; exit 2 ;; esac
  if ls $O/*_FAILED >/dev/null 2>&1; then
    step "a *_FAILED marker exists ($(ls $O/*_FAILED | xargs -n1 basename | tr '\n' ' ')): read it, remove it, then start again"; exit 2
  fi
  if [ -f $O/ENDED ]; then step "this run has ended ($(cat $O/ENDED)); it is not started again"; exit 2; fi
  for b in $BLOCKS; do
    [ "$b" = "$start" ] && go=1
    [ $go = 1 ] || continue
    if [ -f $O/ENDED ] && [ $b != finish ]; then continue; fi
    run_block $b || {
      rc=$?
      [ -z "${HFT2:-}" ] || rm -f $HFT2
      chain_failed || { touch $O/RUN_FAILED; step "block $b exited $rc without a marker: RUN_FAILED written"; }
      step "block $b failed (exit $rc): see blocks/$b.log and the *_FAILED marker; chain stopped"; exit 1
    }
  done
  step "chain done"
}

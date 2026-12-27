LOCK=$TR/chain.lock TB_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir $LOCK || { echo "$LOCK is there: a chain is running, and this one is not started. If no main.sh runs any more, end what it left with $TB_DIR/chain_stop.sh"; exit 2; }
echo "$$ main.sh" > $LOCK/main
CHAIN_DONE=0 BEGUN=0
end_chain() {
  local rc=$?
  trap - EXIT ERR
  set +e
  [ $CHAIN_DONE = 1 ] || rm -f $HFT ${HFT2:-}
  kill_tree $BGPIDS
  if [ $BEGUN = 1 ] && [ $CHAIN_DONE = 0 ] && ! chain_failed; then touch $O/RUN_FAILED; step "the chain was ended from outside: RUN_FAILED written"; fi
  python3 $S2/src/make_manifest.py $O > /dev/null
  rm -f $LOCK/main $LOCK/block
  rmdir $LOCK
  exit $rc
}
trap end_chain EXIT
run_block() {
  local mk; mk=$(done_marker $1); rm -f $O/$mk
  step "block $1"
  local script rc=0; script=$(script_of $1)
  bash $script > $O/blocks/$1.log 2>&1 &
  BGPIDS=$!; BEGUN=1
  echo "$! $script" > $LOCK/block
  wait $! || rc=$?
  BGPIDS=""
  [ $rc = 0 ] || return $rc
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
      chain_failed || { touch $O/RUN_FAILED; step "block $b exited $rc without a marker: RUN_FAILED written"; }
      step "block $b failed (exit $rc): see blocks/$b.log and the *_FAILED marker; chain stopped"; exit 1
    }
  done
  step "chain done"
  CHAIN_DONE=1
}

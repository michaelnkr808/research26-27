nothing_pending() {
  local rc=0
  grep -nE "[:-] *[\"']?pending[\"']? *(#.*)?\$" "$@" >> $O/steps.log || rc=$?
  [ $rc = 1 ] || { step "a value above is still pending, or a config cannot be read: not started"; return 1; }
}

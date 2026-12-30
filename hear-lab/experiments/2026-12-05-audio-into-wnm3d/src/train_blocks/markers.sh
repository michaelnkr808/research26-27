END_MARKERS="WORK_DONE RUN_FAILED SETUP_FAILED RECHECK_FAILED"
ended_by() {
  local m
  for m in $END_MARKERS; do if [ -e "$1/$m" ]; then echo $m; return 0; fi; done
  return 1
}

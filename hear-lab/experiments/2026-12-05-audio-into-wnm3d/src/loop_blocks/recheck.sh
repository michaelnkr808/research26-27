recheck_pass() {
  local pass=$1 py=$2 root=$3 cfg=$4 n=$5 commit=$6 rep; shift 6
  RECHECK_SAYS=""
  $pass --variant R --run-root $root --ids $root/ids.txt --repo-commit $commit --config $cfg
  $pass --variant Z0 --run-root $root --ids $root/ids.txt --repo-commit $commit --config $cfg "$@"
  rep=$root/report-1.log
  $py stope_analyze.py --config $cfg report --run $root | tee $rep
  if grep -q "^\[proposed rule\] R2 needed" $rep; then
    $pass --variant R2 --run-root $root --ids $root/ids.txt --repo-commit $commit --config $cfg
    rep=$root/report-2.log
    $py stope_analyze.py --config $cfg report --run $root | tee $rep
  fi
  if ! grep -q "^\[Z0\] finished $n of $n; queries [0-9]*, audio problems 0$" $rep; then RECHECK_SAYS="Z0's plumbing (see $rep)"
  elif ! grep -q "^\[proposed rule\] pass:" $rep; then RECHECK_SAYS="$(grep '^\[proposed rule\]' $rep)"; fi
}

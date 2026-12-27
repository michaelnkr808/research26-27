encoder_env() {
  local root=$1 dest=$2 bringup=$REPO/hear-lab/experiments/2026-11-29-midasheng-spatial-bringup
  git clone -q https://github.com/xiaomi-research/midashenglm-spatial.git $dest/midashenglm-spatial
  git -C $dest/midashenglm-spatial checkout -q f314b3455e7fd94c60ad078655a39d69bcd05232
  cact $root base
  conda create -n midasheng python=3.13.5 -y
  cact $root midasheng
  pip install -r $dest/midashenglm-spatial/requirements.txt
  printf 'torch==2.8.0\ntorchaudio==2.8.0\n' > $dest/constraints.txt
  pip install -c $dest/constraints.txt pyyaml==6.0.3 scipy==1.16.3
  pip check
  pip freeze > $O/env/midasheng-pip-freeze.txt
  hub python $bringup/src/fetch.py model --dest $dest/model
  python $bringup/src/check_pins.py --model-dir $dest/model > $O/env/model-pins.txt 2>&1
  chk grep -q "pins OK" $O/env/model-pins.txt
  cdeact
}

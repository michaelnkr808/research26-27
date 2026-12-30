source $X/src/loop_blocks/vars.sh
source $X/src/loop_blocks/recheck.sh
source $X/src/train_blocks/pending.sh
B=$X/src/side_loop_blocks
D=$INPUTS
ROUTES=$GN0/data/datasets/GN_Matrix/InteriorGS/InteriorGS_test_unseen.parquet
DRIVE=$O/drive
STARTS=$O/starts
is_loop_cfg() { [ "$(basename "$CFG")" = config-eval-side.yaml ] && [ "$(basename "$INPUTS")" = side-test-inputs-v1 ] || { step "the blocks read $CFG and $INPUTS, not config-eval-side.yaml and side-test-inputs-v1"; false; }; }

export TRAIN_CFG_NAME=config-train-side.yaml FS1_CFG_NAME=config-train-side.yaml TRAIN_INPUTS_NAME=side-data-v1
export SETUP_ENVS=env_wnm WNM_PARQUET=0 INPUT_PARTS="store lerobot lists"
export SETUP_TESTS="test_stopa test_train_model test_train_m0 test_train_run test_train_fs1.TestInstruction test_targeted.TestRead test_targeted.TestMeasureHelpers test_side_train.Draw test_side_train.Loader test_side_train.Hook test_side_train.Inputs"
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source $SRC/train_blocks/common.sh; source $SRC/targeted_blocks/vars.sh; source $SRC/trainfs1_blocks/vars.sh; source $SRC/side_train_blocks/vars.sh
export WNM_OVERRIDES_FILE=$OVR FS1_HELD_DATA=$INPUTS/lerobot/heldout

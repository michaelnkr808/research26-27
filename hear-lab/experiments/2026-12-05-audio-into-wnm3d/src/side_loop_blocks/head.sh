#!/bin/bash
export TRAIN_CFG_NAME=config-eval-side.yaml TRAIN_INPUTS_NAME=side-loop-inputs-v1 GNM_SPLIT=test_unseen
export SETUP_ENVS="env_wnm env_gn0" WNM_PARQUET=0
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source $SRC/train_blocks/common.sh; source $SRC/targeted_blocks/vars.sh; source $SRC/trainfs1_blocks/vars.sh; source $SRC/side_loop_blocks/vars.sh

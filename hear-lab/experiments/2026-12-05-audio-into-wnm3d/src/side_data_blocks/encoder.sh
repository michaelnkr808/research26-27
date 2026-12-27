#!/bin/bash
BLOCK=encoder KIND=ENCODER; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/encoder_env.sh"
mkdir -p $WS/mesh/encoder
step "the audio encoder's environment and model"
encoder_env $WS/mesh/miniconda3 $WS/mesh/encoder
touch $O/ENCODER_DONE; step "encoder done"

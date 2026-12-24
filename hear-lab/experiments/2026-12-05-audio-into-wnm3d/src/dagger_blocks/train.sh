#!/bin/bash
BLOCK=dagger_train KIND=RUN; source "$(dirname "${BASH_SOURCE[0]}")/../train_blocks/common.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../targeted_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/../trainfs1_blocks/vars.sh"; source "$(dirname "${BASH_SOURCE[0]}")/vars.sh"
is_dagger_cfg
grep -q '"result": "COLLECTION PASS"' $O/collection.json || { step "the collection's check did not pass: no training"; false; }
export STOPA_WINDOWS_DIR=$WIN DATALOADER_PERSISTENT_WORKERS=false
step "the training reads train-fs1's starts and the collected windows, equal chance per start, and draws afresh in every pass (the release's persistent workers off: with them the second pass repeats the first)"
bash $TB/train.sh
made trained --out $O/runs/train --fs1 $FS1RUN --collection $O/collection.json

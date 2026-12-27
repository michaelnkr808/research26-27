B=$X/src/side_train_blocks
TCFG=$X/config-side-gate.yaml
is_side_cfg() { [ "$(basename "$CFG")" = config-train-side.yaml ] && [ "$(basename "$INPUTS")" = side-data-v1 ] || { step "the blocks read $CFG and $INPUTS, not config-train-side.yaml and side-data-v1"; false; }; }

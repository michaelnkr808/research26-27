source $X/src/loop_blocks/vars.sh
B=$X/src/dagger_blocks
CHK=$X/config-dagger-checks.yaml
ROOMS=$X/config-dagger-rooms.yaml
A1CFG=$X/config-dagger-a1.yaml
SAMPLERS=$X/config-sampler-diag.yaml
NEWSHA=$O/env/new_weights_sha256
FS1RUN=$X/results/train-fs1/runs/train
LISTS=$X/results/dagger-inputs-v1
DEVIDS=$X/results/evalfs1-inputs/dev_set_ids.txt
GNP=$GN0/data/datasets/GN_Matrix/InteriorGS/InteriorGS_train_seen.parquet
EXPCFG=$O/env/train_seen.yaml
WIN=$O/windows
cval() { local CFG=$CHK; val "$@"; }
is_dagger_cfg() { [ "$(basename "$CFG")" = config-train-dagger.yaml ] || { step "the blocks read $CFG, not config-train-dagger.yaml (start the chain with dagger_blocks/main.sh)"; false; }; }

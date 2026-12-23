DB=$X/src/diag_blocks
DCFG=$X/config-sampler-diag.yaml
if [ "${TRAIN_DRY:-0}" = 1 ] && [ -n "${DIAG_DRY_CFG:-}" ]; then DCFG=$DIAG_DRY_CFG; fi
dval() { local CFG=$DCFG; val "$@"; }
export WNM_OVERRIDES_FILE=$OVR
DRUN=$X/results/train-fs1/runs/train
DWTS=$DRUN/model.safetensors
DMETA=$DRUN/experiment_cfg/metadata.json
DACT=$O/actions
PIN_CHECK='import sys; from importlib.metadata import version; p = [x.split("==") for x in sys.argv[1:]]; bad = [(n, version(n)) for n, v in p if version(n).split("+")[0] != v.split("+")[0]]; print("differ:", bad); sys.exit(bool(bad))'

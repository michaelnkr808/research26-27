#!/usr/bin/env bash
# Stop E: one server launch and one client pass over the run's episode ids, for one variant (config-stope.yaml
# "variants"). Every server and client setting is Step 1's (../../2026-11-21-rung1-wnm3d-baseline: build_commands.py
# with Step 1's config.yaml, unchanged); the differences are the hooks on PYTHONPATH and, for Z0 and Z, the two audio
# services. Modelled on Step 1's run_eval.sh (its checks, banner lines, end record).
#
#   bash stope_run.sh --variant R|Z0|Z|T|R2 --run-root DIR --ids FILE --repo-commit SHA [--config FILE]
#                     [--scenes-root S --rlr-root R --hrtf H --sound W --e1-model-dir M --gain-file G]   (Z0, Z, T)
#                     [--condition intact|swapped|off|one_channel] [--subset-of FILE]
#                     [--sampler-config FILE --sampler S0|S1|S2]                                      (T)
#                     [--exp-config FILE] [--dagger-root DIR --cap-min N]                             (T)
#                     [--walk-cap]                                                                    (T, with --exp-config)
#
# --config: default config-stope.yaml (stop E, unchanged); config-eval.yaml for the training build's closed loop
# (the second audio stream; T = the trained model, CODE.md "Training build: closed loop with the second stream").
# The same file goes to the check, both audio services, the server hook and the client hook.
# --sampler (PLAN amendment 2026-12-23): the server runs with that sampler of --sampler-config instead of Step 1's; only
# the four sampler values of Step 1's server settings change (sampler_arms.py), kept as launch_*/step1-config.yaml.
# --exp-config (PLAN amendment 2026-12-24): the client reads that GN-Bench file instead of Step 1's test_unseen.yaml
# (dagger_windows.py exp-config: train_seen's routes in the order of --ids). --dagger-root: GN0's DAgger collection is on,
# its windows go to DIR (which must not exist), and the client ends after --cap-min minutes (dagger_client.py).
# --walk-cap (PLAN amendments 2026-12-25 and 2026-12-26): an episode ends after 2 m or its 8th query (walk_cap.py). With --subset-of
# the episodes keep the order positions of the whole list, so that a resumed one hears the same sound.
#
# Writes DIR/runs/<variant>/ (gn0/, rung1_episodes.jsonl, launch_*/{server,client,render,encoder}.log, run_meta.jsonl,
# and for Z0 and Z the stope_* jsonl files). Refuses a variant folder that already exists (no resume: a stopped pass
# is rerun under a new run root, so each pass is one server load).
#
# Environment overrides: WNM3D_ROOT, GN0_ROOT, CONDA_SH (Step 1's defaults).

set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$(cd "$SRC_DIR/.." && pwd)"
S1_DIR="$(cd "$EXP_DIR/../2026-11-21-rung1-wnm3d-baseline" && pwd)"
S1_CONFIG="$S1_DIR/config.yaml"
CONFIG="$EXP_DIR/config-stope.yaml"     # --config overrides
WNM3D_ROOT="${WNM3D_ROOT:-/workspace/WNM-3D}"
GN0_ROOT="${GN0_ROOT:-/workspace/GN0}"
CONDA_SH="${CONDA_SH:-/workspace/miniforge3/etc/profile.d/conda.sh}"
PY="$(dirname "$CONDA_SH")/../../envs/bae/bin/python"

die() { echo "ERROR: $*" >&2; exit 1; }

VARIANT=""; RUN_ROOT=""; IDS=""; REPO_COMMIT=""
SCENES=""; RLR=""; HRTF=""; SOUND=""; E1DIR=""; GAIN=""; CONDITION_ARG=""; SUBSET=""; ARM=""; ARM_CONFIG=""
EXP_CONFIG=""; DAGGER_ROOT=""; CAP_MIN=""; WALK_CAP=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --variant) VARIANT="$2"; shift 2 ;;
        --run-root) RUN_ROOT="$2"; shift 2 ;;
        --ids) IDS="$2"; shift 2 ;;
        --repo-commit) REPO_COMMIT="$2"; shift 2 ;;
        --scenes-root) SCENES="$2"; shift 2 ;;
        --rlr-root) RLR="$2"; shift 2 ;;
        --hrtf) HRTF="$2"; shift 2 ;;
        --sound) SOUND="$2"; shift 2 ;;
        --e1-model-dir) E1DIR="$2"; shift 2 ;;
        --gain-file) GAIN="$2"; shift 2 ;;
        --config) CONFIG="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; shift 2 ;;
        --condition) CONDITION_ARG="$2"; shift 2 ;;
        --subset-of) SUBSET="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; shift 2 ;;
        --sampler) ARM="$2"; shift 2 ;;
        --sampler-config) ARM_CONFIG="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; shift 2 ;;
        --exp-config) EXP_CONFIG="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; shift 2 ;;
        --dagger-root) DAGGER_ROOT="$2"; shift 2 ;;
        --cap-min) CAP_MIN="$2"; shift 2 ;;
        --walk-cap) WALK_CAP=1; shift ;;
        *) die "unknown argument: $1" ;;
    esac
done
case "$VARIANT" in R|R2) AUDIO=0 ;; Z0|Z|T) AUDIO=1 ;; *) die "--variant must be R, Z0, Z, T or R2" ;; esac
[[ -f "$CONFIG" ]] || die "config $CONFIG not found"
[[ -n "$RUN_ROOT" && -f "$IDS" && -n "$REPO_COMMIT" ]] || die "--run-root, --ids (a file) and --repo-commit are required"
if [[ "$AUDIO" == 1 ]]; then
    for v in SCENES RLR HRTF SOUND E1DIR GAIN; do [[ -n "${!v}" ]] || die "$v is required for $VARIANT"; done
fi
if [[ -n "$CONDITION_ARG" ]]; then
    [[ "$AUDIO" == 1 ]] || die "--condition is for the audio variants (Z0, Z, T)"
    case "$CONDITION_ARG" in intact|swapped|off|one_channel) ;; *) die "--condition must be intact, swapped, off or one_channel" ;; esac
fi
[[ -z "$SUBSET" || -f "$SUBSET" ]] || die "--subset-of $SUBSET is not a file"
if [[ -n "$ARM$ARM_CONFIG" ]]; then
    [[ -n "$ARM" && -f "$ARM_CONFIG" ]] || die "--sampler and --sampler-config (a file) go together"
    [[ "$VARIANT" == T ]] || die "--sampler is for T"
    case "$ARM" in S0|S1|S2) ;; *) die "--sampler must be S0, S1 or S2" ;; esac
fi
if [[ -n "$EXP_CONFIG" ]]; then
    [[ "$VARIANT" == T && -f "$EXP_CONFIG" ]] || die "--exp-config is a file, for T"
fi
if [[ -n "$DAGGER_ROOT$CAP_MIN" ]]; then
    [[ "$VARIANT" == T && "${CONDITION_ARG:-intact}" == intact && -n "$EXP_CONFIG" ]] || die "--dagger-root is for T with intact audio and --exp-config"
    [[ "$DAGGER_ROOT" == /* && ! -e "$DAGGER_ROOT" ]] || die "--dagger-root must be an absolute path that does not exist"
    [[ "$CAP_MIN" =~ ^[1-9][0-9]*$ ]] || die "--dagger-root needs --cap-min, whole minutes"
fi
if [[ -n "$WALK_CAP" ]]; then
    [[ "$VARIANT" == T && -n "$EXP_CONFIG" && -z "$DAGGER_ROOT" ]] || die "--walk-cap is for T with --exp-config, without --dagger-root"
fi
[[ "$(uname -s)" == "Linux" ]] || die "run mode needs the rented Linux machine"

# The stop E config: confirmed, nothing pending, Step 1's config at its committed sha256, the ids file as picked.
if [[ -z "$SUBSET" ]]; then
    "$PY" "$SRC_DIR/stope_analyze.py" --config "$CONFIG" check-config --ids "$IDS" || die "config-stope.yaml refused (see above)"
else
    "$PY" "$SRC_DIR/stope_analyze.py" --config "$CONFIG" check-config --ids "$IDS" --subset-of "$SUBSET" || die "the config refused this subset (see above)"
fi

read_nul_array() {   # as Step 1's run_eval.sh (bash 3.2 compatible)
    local __name="$1"; shift
    local __tmp __item __rc
    __tmp="$(mktemp)"
    set +e; "$@" > "$__tmp"; __rc=$?; set -e
    [[ $__rc -eq 0 ]] || { rm -f "$__tmp"; die "build_commands.py failed (exit $__rc): $*"; }
    eval "$__name=()"
    while IFS= read -r -d '' __item; do eval "$__name+=(\"\$__item\")"; done < "$__tmp"
    rm -f "$__tmp"
}

VDIR="$RUN_ROOT/runs/$VARIANT"
[[ -e "$VDIR" ]] && die "$VDIR exists; each pass is one server load, run under a new --run-root instead"
RESULT_DIR="$VDIR/gn0"
BUILD_CONFIG="$S1_CONFIG"
if [[ -n "$ARM" ]]; then
    BUILD_CONFIG="$(mktemp)"
    "$PY" "$SRC_DIR/sampler_arms.py" step1-config --config "$ARM_CONFIG" --arm "$ARM" --base "$S1_CONFIG" --out "$BUILD_CONFIG" \
        || die "sampler $ARM could not be put into Step 1's settings"
fi
if [[ -n "$EXP_CONFIG" ]]; then
    NEXT_CONFIG="$(mktemp)"
    "$PY" "$SRC_DIR/dagger_windows.py" step1-config --base "$BUILD_CONFIG" --exp-config "$EXP_CONFIG" --out "$NEXT_CONFIG" \
        || die "$EXP_CONFIG could not be put into Step 1's settings"
    BUILD_CONFIG="$NEXT_CONFIG"
fi
BUILD=("$PY" "$S1_DIR/src/build_commands.py" --config "$BUILD_CONFIG")
read_nul_array SERVER_CMD "${BUILD[@]}" --emit server
read_nul_array SERVER_ENV "${BUILD[@]}" --emit server-env
read_nul_array SERVER_BANNER "${BUILD[@]}" --emit server-banner
read_nul_array CLIENT_CMD "${BUILD[@]}" --emit client --result-dir "$RESULT_DIR"
read_nul_array CLIENT_BANNER "${BUILD[@]}" --emit client-banner
if [[ -n "$DAGGER_ROOT" ]]; then
    CLIENT_CMD+=(--dagger --dagger-output-root "$DAGGER_ROOT")
    for i in "${!CLIENT_BANNER[@]}"; do [[ "${CLIENT_BANNER[$i]}" == "DAgger: false" ]] && CLIENT_BANNER[$i]="DAgger: true"; done
    CLIENT_BANNER+=("DAgger output root: $DAGGER_ROOT" "DAgger future actions: 32" "DAgger history sampling: uniform"
                    "DAgger history end: current" "DAgger stop radius: 1.5")
fi
yq() { "$PY" -c 'import sys,yaml; d=yaml.safe_load(open(sys.argv[1]))
for k in sys.argv[2:]: d=d[k]
print(d)' "$@"; }
HEALTH_URL="$(yq "$S1_CONFIG" server health_url)"
READY_TIMEOUT="$(yq "$S1_CONFIG" server ready_timeout_s)"
HOOK_WAIT="$(yq "$S1_CONFIG" client hook_wait_s)"
RPORT="$(yq "$CONFIG" services render_port)"
EPORT="$(yq "$CONFIG" services encoder_port)"
CONDITION="${CONDITION_ARG:-$(yq "$CONFIG" variants condition)}"
SHOST="$(yq "$S1_CONFIG" server host)"
SPORT="$(yq "$S1_CONFIG" server base_port)"

if curl -sf -o /dev/null "$HEALTH_URL"; then die "something already answers at $HEALTH_URL"; fi
if env -u PYTHONPATH "$PY" -c 'import sitecustomize' 2>/dev/null; then die "the bae environment already has a sitecustomize module"; fi

LAUNCH_ID="$(date -u +%Y%m%dT%H%M%SZ)"
LAUNCH_DIR="$VDIR/launch_$LAUNCH_ID"
mkdir -p "$LAUNCH_DIR" "$RESULT_DIR"
cp "$IDS" "$VDIR/episode_ids.txt"
log() { echo "[stope $VARIANT $(date -u +%FT%TZ)] $*" | tee -a "$LAUNCH_DIR/stope_run.log"; }
printf '{"kind": "launch", "variant": "%s", "launch_id": "%s", "repo_commit": "%s", "audio": %s}\n' \
    "$VARIANT" "$LAUNCH_ID" "$REPO_COMMIT" "$AUDIO" >> "$VDIR/run_meta.jsonl"
printf '%s\n' "${SERVER_CMD[@]}" > "$LAUNCH_DIR/server_argv.txt"
printf '%s\n' "${CLIENT_CMD[@]}" > "$LAUNCH_DIR/client_argv.txt"
sha256sum "$S1_CONFIG" "$CONFIG" "$IDS" > "$LAUNCH_DIR/configs.sha256"
if [[ -n "$ARM$EXP_CONFIG" ]]; then
    mv "$BUILD_CONFIG" "$LAUNCH_DIR/step1-config.yaml"
    sha256sum ${ARM_CONFIG:+"$ARM_CONFIG"} ${EXP_CONFIG:+"$EXP_CONFIG"} "$LAUNCH_DIR/step1-config.yaml" >> "$LAUNCH_DIR/configs.sha256"
fi
[[ -z "$ARM" ]] || log "sampler $ARM of $ARM_CONFIG"
[[ -z "$EXP_CONFIG" ]] || log "GN-Bench settings $EXP_CONFIG"
[[ -z "$WALK_CAP" ]] || log "episodes end after 2 m or their 8th query"
[[ -z "$DAGGER_ROOT" ]] || log "DAgger collection into $DAGGER_ROOT, at most $CAP_MIN min"
(cd "$EXP_DIR" && find src -type f \( -name '*.py' -o -name '*.sh' \) ! -path '*/__pycache__/*' | sort | xargs sha256sum) > "$LAUNCH_DIR/src.sha256"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$LAUNCH_DIR/gpu.csv"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw --format=csv -l 5 \
    > "$LAUNCH_DIR/nvidia-smi.csv" 2>&1 &
SMI_PID=$!

SERVER_PID=""; CLIENT_PID=""; RENDER_PID=""; ENCODER_PID=""
KEY="/dev/shm/stope-key-$LAUNCH_ID"
descendants() {   # the pid and all its descendants, by parent pid (bash 3.2 compatible; tested in test_stope.py)
    local all="$1" new="$1" kids p
    while [[ -n "$new" ]]; do
        kids=""
        for p in $new; do kids="$kids $(ps -eo pid=,ppid= | awk -v p="$p" '$2 == p {print $1}')"; done
        new="$(echo $kids)"
        [[ -n "$new" ]] && all="$all $new"
    done
    echo $all
}
cleanup() {
    local rc=$?
    trap - EXIT INT TERM
    # Each started process with its whole tree, collected before any signal: in stope-v1 a TERM to the server's bash
    # wrapper alone left torchrun and the server worker (own process group) running and holding port 8000 and the GPU
    # after the pass (PLAN amendment "2026-12-06: stop E run departures", departure 6).
    local tree="" alive="" p i
    for p in "$CLIENT_PID" "$SERVER_PID" "$RENDER_PID" "$ENCODER_PID"; do [[ -n "$p" ]] && tree="$tree $(descendants "$p")"; done
    tree="$(echo $tree)"
    [[ -n "$tree" ]] && kill -TERM $tree 2>/dev/null || true
    for i in $(seq 1 30); do     # before any wait, so a process that ignores TERM cannot hold the cleanup up
        alive=""; for p in $tree; do kill -0 "$p" 2>/dev/null && alive="$alive $p"; done
        [[ -z "$alive" ]] && break
        sleep 1
    done
    if [[ -n "$alive" ]]; then echo "[stope $VARIANT] still alive after TERM and 30 s, KILL:$alive"; kill -KILL $alive 2>/dev/null || true; fi
    for p in "$CLIENT_PID" "$SERVER_PID" "$RENDER_PID" "$ENCODER_PID"; do [[ -n "$p" ]] && wait "$p" 2>/dev/null || true; done
    kill "$SMI_PID" 2>/dev/null || true
    rm -f "$KEY"
    echo "[stope $VARIANT] launch $LAUNCH_ID ended with exit $rc" | tee -a "$LAUNCH_DIR/stope_run.log"
    exit "$rc"
}
trap cleanup EXIT INT TERM

check_banner() {
    local logfile="$1"; shift
    local line
    for line in "$@"; do grep -Fqx -- "$line" "$logfile" || die "expected line not found in $logfile: '$line'"; done
}

# ---- audio services (Z0, Z): render (step2audio) and encoder (midasheng), one key in tmpfs, 127.0.0.1 only
if [[ "$AUDIO" == 1 ]]; then
    python3 -c "import sys; sys.path.insert(0, sys.argv[1]); import stope_ipc; stope_ipc.write_authkey(sys.argv[2])" "$SRC_DIR" "$KEY"
    log "starting the render service on 127.0.0.1:$RPORT"
    (
        set +u; source "$CONDA_SH"; conda activate step2audio; set -u
        cd "$SRC_DIR"
        export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
        exec python stope_audio_service.py --config "$CONFIG" serve --port "$RPORT" --authkey-file "$KEY" --scenes-root "$SCENES" \
            --rlr-root "$RLR" --hrtf "$HRTF" --sound "$SOUND" --log "$VDIR/stope_render_frames.jsonl" \
            --ready-file "$LAUNCH_DIR/render.ready"
    ) > "$LAUNCH_DIR/render.log" 2>&1 &
    RENDER_PID=$!
    log "starting the encoder service on 127.0.0.1:$EPORT"
    (
        set +u; source "$CONDA_SH"; conda activate midasheng; set -u
        cd "$SRC_DIR"
        export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
        exec python stope_audio_service.py --config "$CONFIG" serve-encoder --port "$EPORT" --authkey-file "$KEY" \
            --e1-model-dir "$E1DIR" --gain-file "$GAIN" --device cuda --ready-file "$LAUNCH_DIR/encoder.ready"
    ) > "$LAUNCH_DIR/encoder.log" 2>&1 &
    ENCODER_PID=$!
    t0=$(date +%s)
    until [[ -s "$LAUNCH_DIR/render.ready" && -s "$LAUNCH_DIR/encoder.ready" ]]; do
        kill -0 "$RENDER_PID" 2>/dev/null || die "render service exited; see $LAUNCH_DIR/render.log"
        kill -0 "$ENCODER_PID" 2>/dev/null || die "encoder service exited; see $LAUNCH_DIR/encoder.log"
        (( $(date +%s) - t0 < 900 )) || die "audio services not ready after 900 s"
        sleep 5
    done
    log "audio services ready after $(( $(date +%s) - t0 )) s"
fi

# ---- server
SENV=("${SERVER_ENV[@]}")
if [[ "$AUDIO" == 1 ]]; then
    SENV+=("PYTHONPATH=$SRC_DIR/stope_server_hook" "STOPE_CONFIG=$CONFIG" "STOPE_VARIANT=$VARIANT" "STOPE_RUN_DIR=$VDIR")
fi
log "starting server: ${SERVER_CMD[*]} (hooks: $AUDIO)"
(
    set +u; source "$CONDA_SH"; conda activate wnm_3d; set -u
    cd "$WNM3D_ROOT"
    exec env -u STOPE_HOOKED_PID "${SENV[@]}" "${SERVER_CMD[@]}"
) > "$LAUNCH_DIR/server.log" 2>&1 &
SERVER_PID=$!
t0=$(date +%s)
until curl -sf -o /dev/null "$HEALTH_URL"; do
    kill -0 "$SERVER_PID" 2>/dev/null || die "server exited before it was ready; see $LAUNCH_DIR/server.log"
    (( $(date +%s) - t0 < READY_TIMEOUT )) || die "server not ready after $READY_TIMEOUT s"
    sleep 10
done
log "server ready after $(( $(date +%s) - t0 )) s"
check_banner "$LAUNCH_DIR/server.log" "${SERVER_BANNER[@]}"
if [[ "$AUDIO" == 1 ]]; then
    grep -q "\[stope server\] installed" "$LAUNCH_DIR/server.log" || die "the server hook did not install stop A's change"
    [[ -s "$VDIR/stope_server_install.json" ]] || die "no stope_server_install.json"
elif grep -q "\[stope server\]" "$LAUNCH_DIR/server.log"; then
    die "a stope hook line in a released-model server log"
fi
if [[ "$AUDIO" == 1 ]]; then
    log "condition $CONDITION; check (v) before the first episode"
    "$PY" "$SRC_DIR/stope_probe.py" --config "$CONFIG" --variant "$VARIANT" --run-dir "$VDIR" --host "$SHOST" \
        --port "$SPORT" --out "$VDIR/instruction_probe.json" 2>&1 | tee -a "$LAUNCH_DIR/stope_run.log" \
        || die "check (v) refused: no episode is run (see $VDIR/instruction_probe.json)"
fi

# ---- client
CENV=("RUNG1_EPISODE_IDS=$VDIR/episode_ids.txt" "RUNG1_EVENTS=$VDIR/rung1_episodes.jsonl"
      "RUNG1_HOOK_STATUS=$LAUNCH_DIR/hook_status.json" "RUNG1_LAUNCH_ID=$LAUNCH_ID")
if [[ "$AUDIO" == 1 ]]; then
    CENV+=("PYTHONPATH=$SRC_DIR/stope_client_hook" "STOPE_CONFIG=$CONFIG" "STOPE_RUN_DIR=$VDIR" "STOPE_AUTHKEY=$KEY"
           "STOPE_RENDER_PORT=$RPORT" "STOPE_ENCODER_PORT=$EPORT" "STOPE_CONDITION=$CONDITION")
else
    CENV+=("PYTHONPATH=$S1_DIR/src/rung1_hook")
fi
[[ -z "$DAGGER_ROOT" ]] || CENV+=("DAGGER_ROOT=$DAGGER_ROOT" "DAGGER_CAP_MIN=$CAP_MIN")
if [[ -n "$WALK_CAP" ]]; then
    CENV+=("WALK_CAP=1")
    [[ -z "$SUBSET" ]] || CENV+=("STOPE_ORDER_IDS=$SUBSET")
fi
log "starting client: ${CLIENT_CMD[*]}"
(
    set +u; source "$CONDA_SH"; conda activate bae; set -u
    cd "$GN0_ROOT"
    exec env "${CENV[@]}" "${CLIENT_CMD[@]}"
) > "$LAUNCH_DIR/client.log" 2>&1 &
CLIENT_PID=$!
t0=$(date +%s)
until [[ -s "$LAUNCH_DIR/hook_status.json" ]]; do
    if ! kill -0 "$CLIENT_PID" 2>/dev/null; then
        wait "$CLIENT_PID" || true; CLIENT_PID=""
        die "client exited before the episode filter attached; see $LAUNCH_DIR/client.log"
    fi
    (( $(date +%s) - t0 < HOOK_WAIT )) || die "episode filter did not attach within $HOOK_WAIT s"
    sleep 5
done
log "episode filter attached: $(cat "$LAUNCH_DIR/hook_status.json")"
check_banner "$LAUNCH_DIR/client.log" "${CLIENT_BANNER[@]}"

set +e; wait "$CLIENT_PID"; CLIENT_RC=$?; set -e
CLIENT_PID=""
log "client exited with $CLIENT_RC"
if [[ "$AUDIO" == 1 ]]; then
    python3 "$SRC_DIR/stope_ipc.py" shutdown "$KEY" "$RPORT" "$EPORT" || true
fi
"$PY" "$SRC_DIR/stope_analyze.py" end-record --variant-dir "$VDIR" --launch-id "$LAUNCH_ID" --client-exit "$CLIENT_RC" \
    | tee -a "$VDIR/run_meta.jsonl"
exit "$CLIENT_RC"

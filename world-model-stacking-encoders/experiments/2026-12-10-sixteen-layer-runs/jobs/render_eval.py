"""Render the evaluation Jobs of the sixteen-layer runs (PLAN "Evaluations", option E1 and its amendment of 2026-12-25; RUN-eval.md). Runs on the Mac, reads
templates and git objects, writes one file. It never contacts the cluster and submits nothing: every Job needs the owner's go.

  render_eval.py script                          write the three pod scripts, derived from the templates
  render_eval.py bridge <cell>                   an 8-layer checkpoint, one clean pass at evaluation seed 41
  render_eval.py smoke  <cell> --model-sha SHA   a 16-layer checkpoint, timing-only: 40 clean and 28 LIBERO-Plus episodes
  render_eval.py clean  <cell> <seed> --model-sha SHA --rate R    one clean pass (2,000 rollouts, 4 shards)
  render_eval.py lp     <cell> --model-sha SHA --rate R           the three LIBERO-Plus passes (30,090 rollouts, 16 shards)
  common: --card l40|a100 --script-commit S [--envs N] [--parallel P] [--try T] [--out-dir DIR]
cells: none-j, dinov3-j, none-f, dinov3-f (j the joint mask, f the first-frame mask). --rate is the smoke's timing-only episodes
per pod-hour; it sets the time caps only. --card l40 is a 48 GB L40 or L40S, --card a100 an 80 GB A100: the bridge and every
16-layer Job use the same one (PLAN, amendment of 2026-12-25), and the A100 Jobs have their own names and folders. Records
of different --envs go to different folders, so a Job never takes up records made with another number of environments. Without --script-commit the file is for the tests and cannot be submitted.

Each Job is derived from the 8-layer evaluation's own template by exact replacements, each asserted, so the protocol (episodes,
seeds, order, environments, CUDA graph, fp32 weights with bf16 autocast) stays that of every 8-layer evaluation. What differs:
the card, --expect-layers, the folders and names, the code's way into the pod (a pinned git checkout, no ConfigMap
and no script in the Job object), a finished shard that ends before the restore, clean shards that no longer end each other.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = Path(subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "--show-toplevel"], text=True).strip())
DIR = "world-model-stacking-encoders"
sys.path.insert(0, str(REPO / DIR / "compute"))
import code_from_git as G  # noqa: E402

EVAL_COMMIT = "6cd1ad341621962cb086755d82dcd8321f19e4f8"
MASK_JOBS = EXP.parent / "2026-11-30-action-first-frame-mask/jobs"
TEMPLATES = {"clean": MASK_JOBS / "job-clean-eval.template.yaml", "lp": MASK_JOBS / "job-lp-eval.template.yaml",
             "smoke": EXP.parent / "2026-11-15-pretrained-start-pairings/jobs/job-smoke.template.yaml"}
SCRIPTS = {"clean": "eval_clean_pod.sh", "lp": "eval_lp_pod.sh", "smoke": "eval_smoke_pod.sh"}
JOBS_REL = f"{DIR}/experiments/2026-12-10-sixteen-layer-runs/jobs"
EVAL_KEYS = ["rollout.py", "lp_eval.py", "proxy_wam.py", "t5_cache.py", "diagnostics.py", "extract_fastwam.py",
             "extract_features.py", "fastwam_data.py", "setup_env.sh", "setup_sim.sh", "env_bundle.sh"]
SUBSET = f"{DIR}/experiments/2026-10-27-proxy-calibration/results/full-benchmark/full-subset.json"
CELLS = {"none-j": ("none", "all"), "dinov3-j": ("dinov3", "all"),
         "none-f": ("none", "first_frame"), "dinov3-f": ("dinov3", "first_frame")}
RUN8 = {"none-j": ("/mnt/proxy/runs/baseline-none-s0", "b25e63e61d6297d523eb75f9e334f179e5faac58c06aaa81da92d4ca3fcdc732"),
        "dinov3-j": ("/mnt/runs/runs/pairings-dinov3-s0",
                     "81356eb8c77e99cd5fb8bfe6264e3df57c849a5b28f0627a58e66d988d4d59fa"),
        "none-f": ("/mnt/runs/runs/afm-none-s0", "921a640297d3661c5577492f91d7f4b0d7bcf9fd6e326819932a7686bcb3824a"),
        "dinov3-f": ("/mnt/runs/runs/afm-dinov3-s0", "dc682eb3b36fdb0c6e73da05c6a3975d06af7006c7ed067596ac7af60c3f0474")}
RATE8 = {"none": 215, "dinov3": 145}
CARDS = {"l40": ("l16", "nvidia.com/gpu", "NVIDIA-L40, NVIDIA-L40S"),
         "a100": ("l16-a100", "nvidia.com/a100", "NVIDIA-A100-SXM4-80GB, NVIDIA-A100-80GB-PCIe")}
MEMORY = {8: ("28Gi", "33Gi"), 16: ("36Gi", "43Gi")}
QUEUE_S = 604800
TTL_S = 604800
SMOKE_POD_S = 13200
I10 = " " * 10
ARGS_HEAD = "        args:\n        - |\n"


class RenderError(SystemExit):
    pass


def die(msg):
    raise RenderError(f"render_eval.py: {msg}")


def rep(text, old, new, count=1):
    n = text.count(old)
    if n != count:
        die(f"expected {count} match(es), found {n}: {old[:90]!r}")
    return text.replace(old, new)


def cut(text, first, last):
    """(text without the lines from the one starting with first to the one starting with last, those lines)."""
    lines = text.splitlines(keepends=True)
    a = [i for i, l in enumerate(lines) if l.strip().startswith(first)]
    if len(a) != 1:
        die(f"expected one line {first!r}, found {len(a)}")
    b = next((i for i in range(a[0], len(lines)) if lines[i].strip().startswith(last)), None)
    if b is None:
        die(f"no line {last!r} after {first!r}")
    return "".join(lines[:a[0]] + lines[b + 1:]), "".join(lines[a[0]:b + 1])


GUARD_F = (I10 + "grep -q '\"action_mask\": *\"first_frame\"' $RUN/config.json || { echo \"ABORT: $RUN/config.json does not carry "
           "action_mask first_frame (not a checkpoint of this experiment)\"; fail 13; }\n"
           + I10 + 'echo "checkpoint config.json carries action_mask first_frame"\n')
GUARD = (I10 + "HAS=all; if [ -f $RUN/config.json ] && grep -q '\"action_mask\": *\"first_frame\"' $RUN/config.json; then "
         "HAS=first_frame; fi\n"
         + I10 + '[ "$HAS" = "$ACTION_MASK" ] || { echo "ABORT: $RUN/config.json carries action mask $HAS, this Job is for '
                 '$ACTION_MASK"; fail 13; }\n'
         + I10 + 'echo "checkpoint config.json: action mask $HAS$([ -f $RUN/config.json ] || echo " (no config.json there: read as all; '
                 'the records carry the mask stored in model.pt)")"\n')
CELL_CHECK = (I10 + 'case "$KIND:$LAYERS" in bridge:8|smoke:16|clean:16|lp:16) ;; *) echo "ABORT: KIND $KIND with LAYERS $LAYERS"; '
                    'fail 10 ;; esac\n')
SMI_OLD = (I10 + 'nvidia-smi || { echo "ABORT: nvidia-smi failed (a faulty GPU node; retryable)"; exit 1; }\n')
SMI_NEW = SMI_OLD + (I10 + 'CARD=$(nvidia-smi --query-gpu=name --format=csv,noheader); echo "CARD $CARD"\n'
                     + I10 + 'case "$FAMILY:$CARD" in l16:*L40*|l16-a100:*A100*80GB*) ;; *) echo "ABORT: $CARD is not the card of the $FAMILY '
                       'Jobs"; fail 15 ;; esac\n')
ANON_ON = (I10 + '( m=0; while sleep 5; do a=$(awk "/^anon /{print \\$2}" /sys/fs/cgroup/memory.stat) || a=0; '
                 'if [ "${a:-0}" -gt "$m" ]; then m=$a; echo $m > /work/anon-max; fi; done ) > /dev/null 2>&1 &\n'
           + I10 + 'MEM=$!\n')
ANON_OFF = (I10 + '  [ -n "$MEM" ] && kill $MEM 2>/dev/null\n'
            + I10 + '  echo "[cgroup] anon max $(cat /work/anon-max 2>/dev/null || echo n/a) bytes (5 s samples)"\n')
PIN_OK = I10 + 'echo "model.pt sha256 equals the pinned value"\n'
COMPLETE = (I10 + "EXP=500\n"
            + I10 + "NKEYS=0\n"
            + I10 + "if [ -f $OUT ]; then\n"
            + I10 + "  NKEYS=$(python3 -c 'import json, sys; print(len({(r[\"benchmark\"], r[\"suite\"], int(r[\"episode_id\"]), "
                    "int(r[\"eval_seed\"])) for r in (json.loads(x) for x in open(sys.argv[1]) if x.strip())}))' $OUT 2>/dev/null "
                    "|| echo 0)\n"
            + I10 + "fi\n"
            + I10 + 'if [ -f $OUT ] && [ ! -f $OUT.errors.jsonl ] && [ "$NKEYS" -ge "$EXP" ]; then\n'
            + I10 + '  echo "COMPLETE: $OUT already holds $NKEYS unique job keys of $EXP; nothing to run (a resubmit after another '
                    'shard failed)"; exit 0\n'
            + I10 + "fi\n")


def body(text):
    """The template without its leading comment header."""
    return text[text.index("apiVersion:"):]


def derive(kind):
    """(manifest with placeholders and its code from git, pod script)."""
    t = body(TEMPLATES[kind].read_text())
    lp = kind == "lp"
    old = "pairings-smoke" if kind == "smoke" else f"afm-{kind}"
    exp = "stacking-pairings" if kind == "smoke" else "stacking-afm"
    seed = "-e__EVAL_SEED__" if kind == "clean" else ""
    t = rep(t, f"name: stacking-encoders-{old}-__CFGK__-s__SEED__{seed}\n",
            f"name: stacking-encoders-__FAMILY__-__KIND__-__CELL__-s0{seed}\n")
    label = "smoke" if kind == "smoke" else f"{kind}-eval"
    t = rep(t, f"{{experiment: {exp}, kind: {label}, config: __CFGK__,",
            '{experiment: stacking-l16-eval, kind: __KIND__, config: __CFGK__, cell: __CELL__,', 2)
    t = rep(t, "values: [NVIDIA-L4]", "values: [__PRODUCTS__]")
    t = rep(t, "nvidia.com/gpu: \"1\"", "__GPU__: \"1\"", 2)
    t = rep(t, "  ttlSecondsAfterFinished: 86400\n", f"  ttlSecondsAfterFinished: {TTL_S}\n")
    t = rep(t, "requests: {cpu: \"4\", memory: 28Gi,", "requests: {cpu: \"4\", memory: __MEM_REQ__,")
    t = rep(t, "limits:   {cpu: \"4800m\", memory: 33Gi,", "limits:   {cpu: \"4800m\", memory: __MEM_LIM__,")
    t = rep(t, "        resources:                    # the smoke's values (it ran this model on an L4); limits <= 1.2x requests; header\n",
            "        resources:\n")
    if kind == "clean":
        t = rep(t, "  maxFailedIndexes: 0\n", "  maxFailedIndexes: 4\n")
        t = rep(t, "  parallelism: __PARALLEL__   # 4 when 4 L4 fit under the 8-GPU cap; fewer during wave 2 (RUN-stage2-waves.md)\n",
                "  parallelism: __PARALLEL__\n")
    if kind == "smoke":
        t = rep(t, "  activeDeadlineSeconds: 79200\n", f"  activeDeadlineSeconds: {QUEUE_S + 3 * SMOKE_POD_S}\n")
        t = rep(t, "TAG=pairings-smoke-$CFGK-s$SEED-try$SMOKE_TRY", "TAG=$FAMILY-smoke-$CELL-envs$ENVS-try$SMOKE_TRY")
        t = rep(t, "ROLL=$R/rollouts/pairings-smoke/$CFGK-s$SEED\n", "ROLL=$R/rollouts/$FAMILY/$KIND/$CELL/envs$ENVS\n")
        t = rep(t, 'echo "=== STAGE 2 TIMING-ONLY SMOKE on L4: config $CONFIG seed $SEED; ',
                'echo "=== SIXTEEN-LAYER RUNS, TIMING-ONLY SMOKE: cell $CELL, $LAYERS layers; ')
        t = rep(t, "--timing-only $GRAPH --monitor-s 600", "--timing-only $GRAPH --expect-layers $LAYERS --monitor-s 600")
    else:
        t = rep(t, f"TAG=afm-{kind}-$CFGK-s$SEED-", "TAG=$FAMILY-$KIND-$CELL-envs$ENVS-")
        t = rep(t, "ROLL=$R/rollouts/afm/$CFGK-s$SEED\n", "ROLL=$R/rollouts/$FAMILY/$KIND/$CELL/envs$ENVS\n")
        what = "LIBERO-PLUS" if lp else "CLEAN-LIBERO"
        t = rep(t, f'echo "=== ACTION FIRST-FRAME MASK {what} EVALUATION (test-set use): config $CONFIG seed $SEED, ',
                f'echo "=== SIXTEEN-LAYER RUNS, {what} EVALUATION, $KIND (test-set use): cell $CELL, $LAYERS layers, ')
        t = rep(t, "$GRAPH --monitor-s 600", "$GRAPH --expect-layers $LAYERS --monitor-s 600")
        t = rep(t, GUARD_F, GUARD)
        t = rep(t, "# the training Job's out folder, afm-<cfg>-s0 (render.sh)", "# render_eval.py")
    if kind == "smoke":
        t = rep(t, "# the training Job's out folder (none seed 0: stage 1's baseline-none-s0)", "# render_eval.py")
        t = rep(t, I10 + "ls -la $RUN/model.pt\n", I10 + "ls -la $RUN/model.pt\n" + GUARD)
        t = rep(t, I10 + 'SMI=""; DECLARED=0\n', I10 + 'SMI=""; MEM=""; DECLARED=0\n')
        t = rep(t, I10 + "SMI=$!\n", I10 + "SMI=$!\n" + ANON_ON)
        peak = I10 + '  echo "[cgroup] memory.peak '
        t = rep(t, peak, ANON_OFF + peak)
    t = rep(t, SMI_OLD, SMI_NEW)
    if kind != "smoke":
        t = rep(t, "   # names the records files; a new value starts over (render.sh --try)\n", "   # names the records files\n")
        t = re.sub(r"(ROLLOUT_CAP_S__\"\}) +#[^\n]*\n", r"\1\n", t)
    t, _ = cut(t, 'echo "/src = ConfigMap ', ') || { echo "ABORT: a /src key differs')
    key = I10 + 'echo "env bundle key: '
    t = rep(t, key, CELL_CHECK + I10 + 'echo "/src: files of commit $SRC_GIT_COMMIT and the pod script of commit '
            '$SCRIPT_GIT_COMMIT, checked against CODE_SHA256 $CODE_SHA256 before this script started:"\n'
            + I10 + "( export LC_ALL=C; cd /src && sha256sum * )\n" + key)
    start = t.index(I10 + "EXP=$(( (30090 - SHARD") if lp else None
    if lp:
        end = t.index(SMI_OLD)
        done, t = t[start:end], t[:start] + t[end:]
    else:
        done = COMPLETE
    if kind != "smoke":
        t = rep(t, PIN_OK, PIN_OK + done)
    if lp:
        t, _ = cut(t, "gunzip -c /subset/full-subset.json.gz", "gunzip")
        t = rep(t, '  /work/full-subset.json" | sha256sum -c -', '  /src/full-subset.json" | sha256sum -c -')
        t = rep(t, "--subset /work/full-subset.json", "--subset /src/full-subset.json")
        t = rep(t, "        - {name: subset, mountPath: /subset, readOnly: true}\n", "")
        t, _ = cut(t, "- name: subset", "configMap: {name: stacking-encoders-pairings-lp-subset}")
    t = rep(t, "        - {name: SRC_GIT_COMMIT, value: FILL_AT_SUBMIT}\n",
            f'        - {{name: SRC_GIT_COMMIT, value: "{EVAL_COMMIT}"}}\n'
            '        - {name: SCRIPT_GIT_COMMIT, value: "FILL_SCRIPT_COMMIT"}\n'
            '        - {name: CODE_SHA256, value: "FILL_CODE_SHA256"}\n'
            '        - {name: FAMILY, value: "__FAMILY__"}\n        - {name: KIND, value: "__KIND__"}\n        - {name: CELL, value: "__CELL__"}\n'
            '        - {name: LAYERS, value: "__LAYERS__"}\n        - {name: ACTION_MASK, value: "__ACTION_MASK__"}\n')
    t = rep(t, "        - {name: src, mountPath: /src, readOnly: true}\n", G.MOUNT)
    t, _ = cut(t, "- name: src", "configMap: {name: ")
    t = rep(t, "      volumes:\n", "      volumes:\n" + G.VOLUME)
    at = t.index(ARGS_HEAD, t.index("      - name: main\n")) + len(ARGS_HEAD)
    end = t.index("        env:\n", at)
    block = t[at:end].splitlines(keepends=True)
    if not all(l.startswith(I10) or not l.strip() for l in block):
        die("the main container's args are not one indented script")
    script = "".join(l[len(I10):] if l.strip() else "\n" for l in block)
    if re.search(r"__[A-Z0-9_]+__|FILL_|@HFTOKEN|@RUNSVOL", script):
        die("a placeholder is inside the pod script")
    t = t[:at] + G.call(SCRIPTS[kind]) + t[end:]
    for bad in ("afm", "pairings", "configMap", "NVIDIA-L4]", "28Gi", "33Gi"):
        if bad in t or (bad in ("afm", "pairings", "configMap", "/subset/") and bad in script):
            die(f"{bad!r} is left in the {kind} Job")
    return t, script


def sources(kind, script_commit):
    paths = [f"{DIR}/src/{k}" for k in EVAL_KEYS] + ([SUBSET] if kind == "lp" else [])
    return [("SRC_GIT_COMMIT", EVAL_COMMIT, paths), ("SCRIPT_GIT_COMMIT", script_commit, [f"{JOBS_REL}/{SCRIPTS[kind]}"])]


def with_code(t, script, kind, script_commit):
    """The code checkout: the commits, the hash over the files, the init container."""
    if script_commit is None:
        return t
    src = sources(kind, script_commit)
    try:
        files = G.read_files(src)
    except G.CodeError as e:
        die(str(e))
    if files[SCRIPTS[kind]] != script.encode():
        die(f"{SCRIPTS[kind]} at {script_commit} is not the script derived from the template: run render_eval.py script and "
            "commit it")
    t = rep(t, "FILL_SCRIPT_COMMIT", script_commit)
    t = rep(t, "FILL_CODE_SHA256", G.code_sha256(files))
    return rep(t, "      containers:\n      - name: main\n", G.init_container(src) + "      containers:\n      - name: main\n")


def ceil(a, b):
    return (a + b - 1) // b * b


def times(episodes, rate, shards, parallel):
    """(rollout cap, pod deadline, Job deadline) in s: the cap is twice the timing-only time of a shard, as at 8 layers."""
    cap = ceil((2 * episodes * 3600 + rate - 1) // rate, 100)
    pod = ceil(1800 + cap + 120, 600)
    return cap, pod, ceil(QUEUE_S + ((shards + parallel - 1) // parallel + 2) * pod, 3600)


def render(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("kind", choices=("script", "bridge", "smoke", "clean", "lp"))
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--model-sha")
    ap.add_argument("--rate", type=int)
    ap.add_argument("--script-commit")
    ap.add_argument("--card", choices=tuple(CARDS))
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--parallel", type=int)
    ap.add_argument("--try", dest="try_", type=int, default=1)
    ap.add_argument("--out-dir", default=str(HERE / "rendered"))
    a = ap.parse_args(argv)
    if a.kind == "script":
        for kind, name in SCRIPTS.items():
            (HERE / name).write_text(derive(kind)[1])
            print(f"wrote {HERE / name}")
        return 0
    if len(a.rest) != (2 if a.kind == "clean" else 1) or a.rest[0] not in CELLS:
        die(f"{a.kind} needs a cell of {', '.join(CELLS)}" + (" and an evaluation seed" if a.kind == "clean" else ""))
    if a.card is None:
        die("--card l40 or --card a100: the bridge and every 16-layer Job use the same card (PLAN, amendment of 2026-12-25)")
    family, gpu, products = CARDS[a.card]
    cell = a.rest[0]
    config, mask = CELLS[cell]
    if a.envs < 1 or a.try_ < 1:
        die("--envs and --try must be positive")
    layers = 8 if a.kind == "bridge" else 16
    if a.kind == "bridge":
        if a.model_sha or a.rate:
            die("bridge takes no --model-sha and no --rate: the 8-layer checkpoints and their rates are fixed here")
        (run_dir, sha), rate, seed = RUN8[cell], RATE8[config], "41"
    else:
        if not re.fullmatch("[0-9a-f]{64}", a.model_sha or "") or a.model_sha in {s for _, s in RUN8.values()}:
            die("--model-sha must be the sha256 on the 16-layer training log's === MODEL line")
        if (a.kind == "smoke") != (a.rate is None) or (a.rate is not None and a.rate < 1):
            die("--rate (episodes per pod-hour from the smoke) goes with clean and lp only")
        run_dir, sha, rate = f"/mnt/runs/runs/l16-{cell}-s0", a.model_sha, a.rate
        seed = a.rest[1] if a.kind == "clean" else ""
        if a.kind == "clean" and seed not in ("41", "42", "43"):
            die(f"evaluation seed {seed!r} is not 41, 42 or 43")
    template = "clean" if a.kind == "bridge" else a.kind
    shards = {"clean": 4, "lp": 16, "smoke": 1}[template]
    par = a.parallel or {"clean": 2, "lp": 4, "smoke": 1}[template]
    if not 1 <= par <= shards:
        die(f"--parallel must be 1..{shards}")
    subs = {"__FAMILY__": family, "__GPU__": gpu, "__PRODUCTS__": products, "__KIND__": a.kind, "__CELL__": cell, "__CFGK__": config, "__CFG__": config, "__SEED__": 0, "__LAYERS__": layers,
            "__ACTION_MASK__": mask, "__EVAL_SEED__": seed, "__MODEL_SHA__": sha, "__RUN_DIR__": run_dir, "__TRY__": a.try_,
            "__ENVS__": a.envs, "__RUNS_PVC__": "stacking-encoders-runs", "__MEM_REQ__": MEMORY[layers][0],
            "__MEM_LIM__": MEMORY[layers][1], "__CLEAN_SMOKE__": 1, "__LP_TIMING__": 1, "__PARALLEL__": par,
            "__NSHARDS__": shards}
    what = f"{a.kind} {cell} on {a.card}, {layers} layers, try {a.try_}, envs {a.envs}, {run_dir} ({sha[:12]})"
    if template != "smoke":
        cap, pod, job = times(500 if template == "clean" else 1881, rate, shards, par)
        subs.update({"__ROLLOUT_CAP_S__": cap, "__POD_DEADLINE_S__": pod, "__JOB_DEADLINE_S__": job})
        what += (f", {'evaluation seed ' + seed if seed else 'evaluation seeds 41, 42, 43'}, {shards} shards, parallel {par}, "
                 f"rate {rate}/h, cap {cap} s, pod {pod} s, Job {job} s")
    t, script = derive(template)
    if config == "none":
        t = "".join(l for l in t.splitlines(keepends=True) if "@HFTOKEN" not in l)
    for k, v in subs.items():
        t = t.replace(k, str(v))
    left = sorted(set(re.findall(r"__[A-Z0-9_]+__", t)))
    if left:
        die(f"placeholders left: {left}")
    t = with_code(t, script, template, a.script_commit)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"job-{'a100-' if a.card == 'a100' else ''}{a.kind}-{cell}-s0{'-e' + seed if seed else ''}.yaml"
    p.write_text(f"# RENDERED by jobs/render_eval.py: {what}\n# Submitted only on the owner's go for this Job (RUN-eval.md).\n" + t)
    print(f"wrote {p}\n  {what}\n  remaining FILL_ placeholders: {' '.join(sorted(set(re.findall('FILL_[A-Z0-9_]+', t)))) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(render())

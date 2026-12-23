"""Render the four training Jobs of experiments/2026-12-10-sixteen-layer-runs (PLAN.md "Runs"; RUN.md). Runs on the
Mac; reads only the action first-frame mask experiment's training template and, with --commit, git objects; writes one
file into jobs/rendered/ (or, with "script", jobs/train_pod.sh). Never contacts the cluster and submits nothing (every Job needs the user's go in the experiment
window, PLAN "Order and stop points" step 6).

The manifest is DERIVED from ../../2026-11-30-action-first-frame-mask/jobs/job-train.template.yaml (the 8-layer training
Job that ran) by exact string replacements (REPLACEMENTS), each asserted to match the stated number of times below the
template's comment header, so a template that changed underneath fails the render instead of rendering something else.

  render.py train <config> <mask> [--commit C] [--out-dir DIR] [--priority quota|opportunistic]
  render.py derive          derive the manifest and report (no file)
  render.py script          write jobs/train_pod.sh, the pod's script, derived from the same template
The rendered Job carries no code (NRP policy: Kubernetes objects are not storage): its init container checks the files in
CODE_FILES out of the public repository at --commit into /src, and the main container compares one sha256 over all of
them with CODE_SHA256 (exit 19, FailJob) before it runs /src/train_pod.sh. --commit is refused unless that commit's
train_pod.sh is the script derived here.
runs: (none, J), (dinov3, J), (none, F), (dinov3, F), training seed 0; anything else is refused. Every value and its
source: RUN.md "Values and where they come from".
"""

import argparse
import hashlib
import math
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = Path(subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "--show-toplevel"], text=True).strip())
DIR = "world-model-stacking-encoders"
SRC = f"{DIR}/src"
TEMPLATE = EXP.parent / "2026-11-30-action-first-frame-mask" / "jobs" / "job-train.template.yaml"

RUNS = (("none", "J"), ("dinov3", "J"), ("none", "F"), ("dinov3", "F"))
SEED = 0
MASKS = {"J": ("all", "j"), "F": ("first_frame", "f")}
KEEP = "0-15"
MICRO_BATCH = 4
GLOBAL_BATCH = 128
STEPS = 21696
GPU_RESOURCE = "nvidia.com/a100"
GPU_PRODUCTS = ("NVIDIA-A100-SXM4-80GB", "NVIDIA-A100-80GB-PCIe")
TTL_S = 604800
STEP_S = {"none": 8.142, "dinov3": 8.250}
WRITE_S = {"none": 64.0, "dinov3": 55.1}
CKPT_TARGET_S = 2700
MEMORY = {"none": ("40Gi", "48Gi"), "dinov3": ("48Gi", "56Gi")}
FIT_STEPS = 5
QUEUE_S = 604800
RESUMES_S = 14 * 3600
NEED_GIB = {"fresh": 100, "resume": 60}
RUN_ROOT = "/mnt/runs/runs"
RUNS_PVC = "stacking-encoders-runs"
CODE_REPO = "https://github.com/michaelnkr808/research26-27.git"
CODE_IMAGE = "alpine/git:2.45.2"
POD_SCRIPT = "train_pod.sh"
POD_SCRIPT_PATH = f"{DIR}/experiments/2026-12-10-sixteen-layer-runs/jobs/{POD_SCRIPT}"
KEYS = ["pretrained_train.py", "pretrained_sizing.py", "two_card_split.py", "action_expert_init.py", "proxy_wam.py",
        "diagnostics.py", "t5_cache.py", "setup_env.sh", "fit_watch.py"]
CODE_FILES = [f"{SRC}/{k}" for k in KEYS] + [POD_SCRIPT_PATH]
WAN_SHARD2 = ("diffusion_pytorch_model-00002-of-00003.safetensors",
              "09ec5ef720d8396f6cfa51fbdcbdb2327e37722afd6e89fd38f1e7e5e782c283")


class RenderError(SystemExit):
    pass


def die(msg):
    raise RenderError(f"render.py: {msg}")


def cfgk(c):
    return c.replace("+", "-")


def ceil_to(a, b):
    return (a + b - 1) // b * b


def ckpt_every(s_step):
    """The baseline rule: the multiple of 100 optimizer steps closest to 45 minutes at the measured step time."""
    return int(math.floor(CKPT_TARGET_S / s_step / 100 + 0.5)) * 100


def n_writes(total, every):
    """Checkpoint writes in a full run: after steps s + 1 < total that are multiples of every (pretrained_train.n_writes)."""
    return (total - 1) // every


def timing(config):
    """(ckpt_every, writes, projection_s, cap_h, train_timeout_s, pod_deadline_s, job_deadline_s) by the 8-layer
    template's TIME ARITHMETIC: cap = twice the projection rounded up to the hour; pod = cap + 4,680 s rounded up to the
    hour; Job = cap + 7 days of queue (QUEUE_S, in place of the template's 20 h) + 14 h for three resumes."""
    ck = ckpt_every(STEP_S[config])
    w = n_writes(STEPS, ck)
    proj = STEPS * STEP_S[config] + w * WRITE_S[config]
    cap_h = math.ceil(2 * proj / 3600)
    cap = cap_h * 3600
    return ck, w, proj, cap_h, cap, ceil_to(cap + 4680, 3600), cap + QUEUE_S + RESUMES_S


def job_name(config, mask):
    return f"stacking-encoders-l16-train-{cfgk(config)}-{MASKS[mask][1]}-s{SEED}"


def out_dir(config, mask):
    return f"{RUN_ROOT}/l16-{cfgk(config)}-{MASKS[mask][1]}-s{SEED}"


def file_name(config, mask, priority="quota"):
    suffix = "" if priority == "quota" else f"-{priority}"
    return f"job-train-{cfgk(config)}-{MASKS[mask][1]}-s{SEED}{suffix}.yaml"


def body_of(text):
    lines = text.splitlines(keepends=True)
    i = 0
    while i < len(lines) and lines[i].startswith("#"):
        i += 1
    return "".join(lines[:i]), "".join(lines[i:])


def rep(text, old, new, count=1):
    """Replace old by new below the leading comment header (kept as the template wrote it); exactly count matches there,
    else the render stops."""
    head, body = body_of(text)
    n = body.count(old)
    if n != count:
        die(f"expected {count} match(es), found {n}: {old[:90]!r}")
    return head + body.replace(old, new)


PRIORITIES = ("quota", "opportunistic")
POD_PRIORITY_OLD = "      restartPolicy: Never\n"
POD_PRIORITY_NEW = POD_PRIORITY_OLD + "      priorityClassName: opportunistic\n"

I10 = " " * 10

CARD_OLD = (I10 + 'case "$CARD" in\n'
            + I10 + "  *L40S*) CKPT_EVERY=$CKPT_L40S ;;\n"
            + I10 + "  *L40*)  CKPT_EVERY=$CKPT_L40 ;;\n"
            + I10 + "  *) echo \"ABORT: card '$CARD' is not an L40 or L40S, no checkpoint interval is set for it\"; fail 15 ;;\n"
            + I10 + "esac\n"
            + I10 + 'echo "CARD $CARD -> --ckpt-every $CKPT_EVERY (stage 1 rule: nearest 100 steps to 45 min of step time; '
                    'per-config values in RUN-stage2-train.md)"\n')
CARD_NEW = (I10 + 'case "$CARD" in\n'
            + I10 + "  *A100*80GB*) CKPT_EVERY=$CKPT_A100 ;;\n"
            + I10 + "  *) echo \"ABORT: card '$CARD' is not an A100 80GB: no checkpoint interval is set for it and micro-batch "
                    "4 was measured on an 80 GB A100 only\"; fail 15 ;;\n"
            + I10 + "esac\n"
            + I10 + 'echo "CARD $CARD -> --ckpt-every $CKPT_EVERY (baseline rule: the multiple of 100 steps closest to 45 min '
                    'at the measured A100 step time; RUN.md)"\n')

CONSISTENT = (I10 + '[[ "$KEEP" = 0-15 && "$MICRO_BATCH" = 4 && ( "$ACTION_MASK $MK" = "all j" || "$ACTION_MASK $MK" = '
              '"first_frame f" ) ]] || { echo "ABORT: KEEP \'$KEEP\' / MICRO_BATCH \'$MICRO_BATCH\' / ACTION_MASK '
              '\'$ACTION_MASK\' / MK \'$MK\' not rendered consistently (16 layers, micro-batch 4, mask all/j or '
              'first_frame/f)"; fail 10; }\n')

LAUNCH_OLD = (I10 + "T1=$SECONDS; rc=0\n"
              + I10 + "timeout --kill-after=60 $TRAIN_TIMEOUT_S python /src/pretrained_train.py $COMMON --ckpt-every "
                      "$CKPT_EVERY --out $OUT || rc=$?\n")
LAUNCH_NEW = r"""          FIT_TOTAL=$(python -c 'import torch; print(torch.cuda.get_device_properties(0).total_memory)') || { echo "ABORT: torch could not read the card's total memory (a faulty GPU node; retryable)"; exit 1; }
          echo "FIT: $CARD torch total $FIT_TOTAL B; the first $FIT_STEPS optimizer steps of this pod must peak at or under 0.9 x it at micro-batch $MICRO_BATCH (PLAN difference 2 and step 6; /src/fit_watch.py), else exit 22"
          rm -f /work/fit-stop /work/fit-verdict
          T1=$SECONDS; rc=0
          timeout --kill-after=60 $TRAIN_TIMEOUT_S python /src/pretrained_train.py $COMMON --ckpt-every $CKPT_EVERY --out $OUT &
          TP=$!
          python /src/fit_watch.py --pid $TP --log $LOG --total $FIT_TOTAL --fraction 0.9 --count $FIT_STEPS --stop-file /work/fit-stop --verdict-file /work/fit-verdict 2>&1 &
          FW=$!
          wait $TP || rc=$?
          wait $FW || true
          if [ -f /work/fit-stop ]; then echo "ABORT: FIT: peak reserved over 0.9 x the card's torch total at micro-batch $MICRO_BATCH ($(cat /work/fit-stop)); micro-batch 4 is common to the four runs (PLAN difference 2): a stop for the user, not a change"; fail 22; fi
          grep -q -E '^FIT: (pass|STOP):' /work/fit-verdict 2>/dev/null || echo "FIT: NO VERDICT, tell the planning lead before reading anything from this run"
"""

OOM_OLD = ("echo \"ABORT: CUDA out of memory at micro-batch $MICRO_BATCH (PLAN micro-batch rule: re-render with 4, "
           "RUN-stage2-train.md; a retry would repeat it)\"; fail 20;")
OOM_NEW = ("echo \"ABORT: CUDA out of memory at micro-batch $MICRO_BATCH on $CARD (PLAN difference 2: micro-batch 4 for "
           "all four runs; not fitting is a stop for the user, not a change; a retry would repeat it)\"; fail 20;")

ENV_OLD = ('        - {name: MICRO_BATCH, value: "__MICRO_BATCH__"}       # PLAN rule: 8, or 4 if 8 does not fit (header)\n'
           '        - {name: CKPT_L40S, value: "__CKPT_L40S__"}           # header, CHECKPOINT INTERVAL\n'
           '        - {name: CKPT_L40, value: "__CKPT_L40__"}\n')
ENV_NEW = (f'        - {{name: MICRO_BATCH, value: "{MICRO_BATCH}"}}\n'
           f'        - {{name: KEEP, value: "{KEEP}"}}\n'
           '        - {name: ACTION_MASK, value: "__ACTION_MASK__"}\n'
           '        - {name: MK, value: "__MK__"}\n'
           '        - {name: CKPT_A100, value: "__CKPT_A100__"}\n'
           f'        - {{name: FIT_STEPS, value: "{FIT_STEPS}"}}\n')

TERM_TRAP = "          trap 'echo \"[signal] SIGTERM: the pod is being deleted or preempted; stopping the trainer; exit 143\"; kill -TERM ${TP:-} ${FW:-} 2>/dev/null || true; exit 143' TERM\n"

WAN1 = "          720b06c4ade5e87c1246bba8ac95b664c638749cd9b102cf84d823bb44c026a1  diffusion_pytorch_model-00001-of-00003.safetensors\n"

HASH_OLD = (I10 + 'echo "/src = ConfigMap stacking-encoders-afm-train-src; checking its 7 keys against the hashes rendered into '
                  'this manifest (RUN-stage2-train.md step 4):"\n'
            + I10 + "( cd /src && sha256sum -c - <<'EOF'\n"
            + "".join(f"{I10}FILL_SHA_{k}  {k}\n" for k in KEYS if k not in ("two_card_split.py", "fit_watch.py"))
            + I10 + "EOF\n"
            + I10 + ') || { echo "ABORT: a /src key differs from the hash rendered at submit (the ConfigMap changed after the '
                    'render, or the render did not run)"; fail 19; }\n')
HASH_NEW = (I10 + 'echo "/src = commit $SRC_GIT_COMMIT of the public repository, checked against CODE_SHA256 $CODE_SHA256 before '
                  'this script started (RUN.md); its files:"\n'
            + I10 + "( export LC_ALL=C; cd /src && sha256sum * )\n")

INIT = f"""      initContainers:
      - name: code
        image: {CODE_IMAGE}
        command: ["sh", "-ec"]
        args:
        - |
          rm -rf /code/repo /code/src; mkdir /code/src; git init -q /code/repo; cd /code/repo
          git remote add origin $CODE_REPO
          for i in 1 2 3 4 5; do
            git fetch -q --depth 1 --filter=blob:none origin $SRC_GIT_COMMIT && git checkout -q FETCH_HEAD -- $CODE_FILES && break
            echo "code checkout attempt $i failed"; sleep 20
          done
          [ "$(git rev-parse FETCH_HEAD)" = "$SRC_GIT_COMMIT" ]
          cp $CODE_FILES /code/src/
          echo "code: commit $SRC_GIT_COMMIT checked out"
        env:
        - {{name: SRC_GIT_COMMIT, value: FILL_AT_SUBMIT}}
        - {{name: CODE_REPO, value: "{CODE_REPO}"}}
        - {{name: GIT_HTTP_LOW_SPEED_LIMIT, value: "1000"}}
        - {{name: GIT_HTTP_LOW_SPEED_TIME, value: "60"}}
        - {{name: CODE_FILES, value: "{' '.join(CODE_FILES)}"}}
        resources:
          requests: {{cpu: 500m, memory: 512Mi, ephemeral-storage: 1Gi}}
          limits:   {{cpu: 500m, memory: 512Mi, ephemeral-storage: 1Gi}}
        volumeMounts:
        - {{name: code, mountPath: /code}}
"""

ARGS_HEAD = "        args:\n        - |\n"
CALL = """          [ "$(export LC_ALL=C; cd /src && sha256sum * | sha256sum | cut -c1-64)" = "$CODE_SHA256" ] || { cd /src && sha256sum *; echo "ABORT: /src is not the code this Job was rendered from (CODE_SHA256 $CODE_SHA256)"; exit 19; }
          exec bash /src/train_pod.sh
"""

REPLACEMENTS = [
    ("  name: stacking-encoders-afm-train-__CFGK__-s__SEED__\n",
     "  name: stacking-encoders-l16-train-__CFGK__-__MK__-s__SEED__\n", 1),
    ('{experiment: stacking-afm, kind: train, config: __CFGK__, seed: "__SEED__"}',
     '{experiment: stacking-l16, kind: train, config: __CFGK__, mask: __MK__, seed: "__SEED__"}', 2),
    ("  ttlSecondsAfterFinished: 86400\n", f"  ttlSecondsAfterFinished: {TTL_S}\n", 1),
    ("values: [2, 10, 13, 14, 15, 18, 19, 20, 21]", "values: [2, 10, 13, 14, 15, 18, 19, 20, 21, 22]", 1),
    ("case $rc in 2|10|13|14|15|18|19|20|21)", "case $rc in 2|10|13|14|15|18|19|20|21|22)", 1),
    ("                values: [NVIDIA-L40, NVIDIA-L40S]\n",
     "                values: [" + ", ".join(GPU_PRODUCTS) + "]\n", 1),
    ("TAG=afm-$CFGK-s$SEED;", "TAG=l16-$CFGK-$MK-s$SEED;", 1),
    ('echo "=== ACTION FIRST-FRAME MASK TRAINING (--action-mask first_frame): config $CONFIG seed $SEED, 21,696 steps, '
     'out $OUT; full log on the PVC: $LOG"',
     'echo "=== SIXTEEN-LAYER TRAINING (Wan blocks $KEEP, --action-mask $ACTION_MASK): config $CONFIG seed $SEED, '
     '21,696 steps, micro-batch $MICRO_BATCH, out $OUT; full log on the PVC: $LOG"', 1),
    ("MICRO_BATCH=$MICRO_BATCH TRAIN_TIMEOUT_S=$TRAIN_TIMEOUT_S CKPT_L40S=$CKPT_L40S CKPT_L40=$CKPT_L40 RUN_ROOT=$RUN_ROOT\"",
     "MICRO_BATCH=$MICRO_BATCH KEEP=$KEEP ACTION_MASK=$ACTION_MASK MK=$MK FIT_STEPS=$FIT_STEPS "
     "TRAIN_TIMEOUT_S=$TRAIN_TIMEOUT_S CKPT_A100=$CKPT_A100 RUN_ROOT=$RUN_ROOT\"", 1),
    ("not a 40-hex commit (not filled at submit?)\"; fail 10; }\n",
     "not a 40-hex commit (not filled at submit?)\"; fail 10; }\n" + CONSISTENT, 1),
    (HASH_OLD, HASH_NEW, 1),
    ("        env:\n        - {name: SRC_GIT_COMMIT, value: FILL_AT_SUBMIT}\n",
     "        env:\n        - {name: SRC_GIT_COMMIT, value: FILL_AT_SUBMIT}\n"
     "        - {name: CODE_SHA256, value: FILL_CODE_SHA256}\n", 1),
    ("      containers:\n      - name: main\n", INIT + "      containers:\n      - name: main\n", 1),
    ("        - {name: src, mountPath: /src, readOnly: true}\n",
     "        - {name: code, mountPath: /src, subPath: src, readOnly: true}\n", 1),
    ("      - name: src\n        configMap: {name: stacking-encoders-afm-train-src}\n",
     "      - name: code\n        emptyDir: {sizeLimit: 1Gi}\n", 1),
    (CARD_OLD, CARD_NEW, 1),
    ("case $MODE in fresh) NEED=70;; resume) NEED=40;; *) NEED=5;; esac",
     f"case $MODE in fresh) NEED={NEED_GIB['fresh']};; resume) NEED={NEED_GIB['resume']};; *) NEED=5;; esac", 1),
    ("RUN-stage2-train.md also needs 40 GB per running job before submit",
     f"RUN.md also needs {NEED_GIB['fresh']} GB per running Job before submit", 1),
    ("          stage diffusion_pytorch_model-00001-of-00003.safetensors\n",
     "          stage diffusion_pytorch_model-00001-of-00003.safetensors\n"
     f"          stage {WAN_SHARD2[0]}\n", 1),
    (WAN1, WAN1 + f"          {WAN_SHARD2[1]}  {WAN_SHARD2[0]}\n", 1),
    ("--micro-batch $MICRO_BATCH --first-batch-report --action-mask first_frame\"",
     "--micro-batch $MICRO_BATCH --first-batch-report --keep $KEEP --action-mask $ACTION_MASK\"", 1),
    (LAUNCH_OLD, LAUNCH_NEW, 1),
    (OOM_OLD, OOM_NEW, 1),
    ("          trap finish EXIT\n", "          trap finish EXIT\n" + TERM_TRAP, 1),
    (ENV_OLD, ENV_NEW, 1),
    ('nvidia.com/gpu: "1"', f'{GPU_RESOURCE}: "1"', 2),
    ("ephemeral-storage: 38Gi}", "ephemeral-storage: 42Gi}", 1),
    ("ephemeral-storage: 44Gi}", "ephemeral-storage: 50Gi}", 1),
    ("        emptyDir: {sizeLimit: 24Gi}\n", "        emptyDir: {sizeLimit: 28Gi}\n", 1),
]

L10 = ("#   L10. PRIORITY (only in a render made with --priority opportunistic): the pod spec carries priorityClassName: "
       "opportunistic (_standards/08 line 80: bypasses the GPU quota, preemptable at any time); the inherited header text "
       "\"no priority class\" does not hold for this render.\n")
L9_END = "#       or during a foreground command, the signal is not acted on in time: the kubelet's SIGKILL gives 137.\n"

HDR = """# SIXTEEN-LAYER TRAINING (experiments/2026-12-10-sixteen-layer-runs/PLAN.md "Runs"; RUN.md). Rendered by jobs/render.py;
# one Job per run (config none or dinov3, mask J or F, training seed 0), each on the user's go in the experiment window.
# DERIVED from ../../2026-11-30-action-first-frame-mask/jobs/job-train.template.yaml (its header follows, unchanged, and
# holds for everything not listed here) by exact string replacements, each asserted (render.py REPLACEMENTS). CHANGES
# (values and sources: RUN.md "Values and where they come from"):
#   L1. --keep 0-15 (Wan blocks 0 to 15 in both experts), micro-batch 4 fixed for all four runs, --action-mask all (J,
#       the trainer's default value) or first_frame (F); env KEEP, MICRO_BATCH, ACTION_MASK, MK; the pod checks them.
#   L2. One nvidia.com/a100 card, node affinity gpu.product In the two 80 GB A100 products; the template's driver,
#       region and host rules unchanged. A card that is not an A100 80GB by nvidia-smi exits 15.
#   L3. --ckpt-every CKPT_A100 per configuration; TRAIN_TIMEOUT_S and the pod deadline from the A100 step times; the Job
#       deadline allows 7 days of queue.
#   L4. FIT stop (/src/fit_watch.py beside the trainer): the first FIT_STEPS step lines of every pod (fresh or resume)
#       must peak at or under 0.9 x the card's torch total memory; else the trainer is stopped and the Job fails with
#       exit 22 (FailJob), a stop for the user. No verdict prints "FIT: NO VERDICT" at the end (the run is not failed).
#       CUDA out of memory (exit 20) is the same stop; there is no micro-batch fallback.
#   L5. Wan shard 00002 staged and sha256 checked as well (blocks 8 to 15 are read from it).
#   L6. No ConfigMap and no script in this manifest (NRP policy: Kubernetes objects are not storage). The init container
#       "code" checks 10 files out of the public repository at SRC_GIT_COMMIT into /src: the 9 the trainer needs
#       (two_card_split.py: pretrained_train.py imports it; fit_watch.py: the FIT watcher) and train_pod.sh, the script
#       the template carried in its args. The main container's args compare one sha256 over the ten with CODE_SHA256
#       (exit 19, FailJob) and then run /src/train_pod.sh. What the inherited header says of a ConfigMap does not hold.
#   L7. Names: Job stacking-encoders-l16-train-<cfgk>-<j|f>-s0, label experiment=stacking-l16 and mask, out folder
#       /mnt/runs/runs/l16-<cfgk>-<j|f>-s0 (TAG l16-...), its claim l16-...-s0.claim (the template's claim guard).
#   L8. Free-space guard 100 GiB fresh / 60 GiB resume; /work 28Gi, ephemeral 42Gi / 50Gi; host memory per config;
#       ttlSecondsAfterFinished 604800.
#   L9. trap '...; kill -TERM $TP $FW; exit 143' TERM after trap finish EXIT: a SIGTERM (pod deleted or preempted) during
#       a wait on the trainer or the FIT watcher sends TERM to both (timeout forwards it to the trainer) and ends the script
#       with exit 143 through finish, which passes 143 on unchanged (not in the FailJob list). Before the trap is installed,
#       or during a foreground command, the signal is not acted on in time: the kubelet's SIGKILL gives 137.
"""


def split_script(t):
    """(manifest with the short call in place of the main container's script, the script)."""
    at = t.index("      - name: main\n")
    start = t.index(ARGS_HEAD, at) + len(ARGS_HEAD)
    end = t.index("        env:\n", start)
    block = t[start:end].splitlines(keepends=True)
    if not all(l.startswith(I10) or not l.strip() for l in block):
        die("the main container's args are not one indented script")
    script = "".join(l[len(I10):] if l.strip() else "\n" for l in block)
    if re.search(r"__[A-Z0-9_]+__|FILL_", script):
        die("a placeholder is inside the pod script")
    return t[:start] + CALL + t[end:], script


def derive_all(template_text):
    t = template_text
    for old, new, count in REPLACEMENTS:
        t = rep(t, old, new, count)
    body = "\n".join(l for l in body_of(t)[1].splitlines() if not l.lstrip().startswith("#"))
    for bad in ("afm", "L40", "nvidia.com/gpu:", "__MICRO_BATCH__", "CKPT_L40"):
        if bad in body:
            die(f"{bad!r} is left outside comments")
    manifest, script = split_script(t)
    return HDR + manifest, script


def derive(template_text):
    return derive_all(template_text)[0]


def script_text(template_text=None):
    return derive_all(template_text if template_text is not None else TEMPLATE.read_text())[1]


def git_show(commit, path):
    r = subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:{path}"], capture_output=True)
    if r.returncode:
        die(f"{path} is not in commit {commit}")
    return r.stdout


def code_sha256(files):
    """What `LC_ALL=C; cd /src && sha256sum * | sha256sum` prints for files = {name: bytes}."""
    listing = "".join(f"{hashlib.sha256(files[n]).hexdigest()}  {n}\n" for n in sorted(files))
    return hashlib.sha256(listing.encode()).hexdigest()


def fill_commit(t, commit):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        die("--commit must be a 40-hex commit")
    subprocess.check_call(["git", "-C", str(REPO), "cat-file", "-e", f"{commit}^{{commit}}"])
    files = {p.rsplit("/", 1)[1]: git_show(commit, p) for p in CODE_FILES}
    if files[POD_SCRIPT] != script_text().encode():
        die(f"{POD_SCRIPT} at {commit} is not the script derived from the template: run render.py script and commit it")
    t = rep(t, "{name: SRC_GIT_COMMIT, value: FILL_AT_SUBMIT}", f"{{name: SRC_GIT_COMMIT, value: {commit}}}", 2)
    return rep(t, "FILL_CODE_SHA256", code_sha256(files))


def subs_of(config, mask):
    ck, _, _, _, cap, pod, jobd = timing(config)
    return {"__CFG__": config, "__CFGK__": cfgk(config), "__SEED__": SEED, "__MK__": MASKS[mask][1],
            "__ACTION_MASK__": MASKS[mask][0], "__CKPT_A100__": ck, "__TRAIN_TIMEOUT_S__": cap,
            "__POD_DEADLINE_S__": pod, "__JOB_DEADLINE_S__": jobd, "__MEM_REQ__": MEMORY[config][0],
            "__MEM_LIM__": MEMORY[config][1], "__RUN_ROOT__": RUN_ROOT, "__RUNS_PVC__": RUNS_PVC}


def summary_of(config, mask, priority="quota"):
    ck, w, proj, cap_h, cap, pod, jobd = timing(config)
    tail = "" if priority == "quota" else f", priority {priority}"
    return (f"train {config} mask {mask} ({MASKS[mask][0]}) seed {SEED}: keep {KEEP}, micro-batch {MICRO_BATCH}, "
            f"{STEPS} steps, ckpt-every {ck} ({w} writes), projection {proj / 3600:.2f} h, cap {cap_h} h, pod {pod} s, "
            f"Job {jobd} s, memory {MEMORY[config][0]} / {MEMORY[config][1]}, {GPU_RESOURCE} 1, out {out_dir(config, mask)}{tail}")


def render_text(config, mask, commit=None, template_text=None, priority="quota"):
    if (config, mask) not in RUNS:
        die(f"run ({config!r}, {mask!r}) is not one of the PLAN's four: {RUNS}")
    if priority not in PRIORITIES:
        die(f"priority {priority!r} is not one of {PRIORITIES}")
    t = derive(template_text if template_text is not None else TEMPLATE.read_text())
    if priority == "opportunistic":
        t = rep(t, POD_PRIORITY_OLD, POD_PRIORITY_NEW)
        if t.count(L9_END) != 1:
            die("the L9 header line was not found exactly once")
        t = t.replace(L9_END, L9_END + L10)
    for k, v in subs_of(config, mask).items():
        t = t.replace(k, str(v))
    if commit:
        t = fill_commit(t, commit)
    body = "\n".join(l for l in t.splitlines() if not l.lstrip().startswith("#"))
    left = sorted(set(re.findall(r"__[A-Z0-9_]+__", body)))
    if left:
        die(f"placeholders left: {left}")
    return f"# RENDERED by jobs/render.py: {summary_of(config, mask, priority)}\n" + t


def render(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("kind", choices=("train", "derive", "script"))
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--commit")
    ap.add_argument("--priority", choices=PRIORITIES, default="quota")
    ap.add_argument("--out-dir", default=str(HERE / "rendered"))
    a = ap.parse_args(argv)
    if a.kind == "derive":
        if a.rest:
            die("derive takes no arguments")
        print(f"derived, {len(derive(TEMPLATE.read_text()).splitlines())} lines, {len(REPLACEMENTS)} replacements")
        return 0
    if a.kind == "script":
        if a.rest:
            die("script takes no arguments")
        (HERE / POD_SCRIPT).write_text(script_text())
        print(f"wrote {HERE / POD_SCRIPT}")
        return 0
    if len(a.rest) != 2:
        die("train needs <config> <mask>")
    config, mask = a.rest
    text = render_text(config, mask, a.commit, priority=a.priority)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / file_name(config, mask, a.priority)
    p.write_text(text)
    fills = sorted(set(re.findall(r"FILL_[A-Za-z_]+[A-Za-z0-9_.]*",
                                  "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#")))))
    print(f"wrote {p}\n  {summary_of(config, mask, a.priority)}\n  remaining FILL_ placeholders: {' '.join(fills) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(render())

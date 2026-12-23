"""Render the Job manifests of experiments/2026-12-07-future-conditioning-diagnosis (RUN.md). Runs on the Mac; reads only
templates of earlier experiments and, with --script-commit, git objects; writes one file into jobs/rendered/. Never contacts the
cluster and submits nothing (every Job needs the user's go in the experiment window, PLAN "Compute").

Each manifest is DERIVED from a merged, run template by exact string replacements, each asserted to match the expected
number of times (a template that changed underneath fails the render instead of rendering something else):
  lp, clean  from ../../2026-11-30-action-first-frame-mask/jobs/job-{lp,clean}-eval.template.yaml (the stage 2 protocol;
             per-config rates and caps as that folder's render.sh), for the JOINT-mask stage 2 checkpoints, with --t-d.
  smoke      the clean template, one shard, timing-only, t_d = 1, with gpu_checks.py first (PLAN Hand-off (i), (iii), (vi)).
  partb      from ../../2026-11-15-pretrained-start-pairings/jobs/job-imagined-future-test.yaml (the imagined-future full
             run), eight checkpoints, future_quality.py instead of imagined_future_test.py.

  render.py lp    <config> --t-d 1 [--parallel P] [--envs N] [--try T]
  render.py clean <config> <evalseed> --t-d {1,5,8,10} [--parallel P] [--envs N] [--try T] [--script-commit S]
  render.py script          write jobs/clean_pod.sh, the clean Job's pod script, derived from the same template
  render.py smoke <config>
  render.py partb [--mode full|dryrun] [--try T]
  render.py derive          derive the four templates and report (no file)
configs: none, dinov3, c-radiov4 (wave 1), dinov3+c-radiov4 (wave 2). Cells (PLAN Part A "Cells"): lp at t_d 1 only (t_d K
reuses stage 2's passes); clean t_d 1, 5, 8 at seeds 41, 42, 43 and t_d 10 at seeds 42, 43 (seed 41 at t_d K reuses stage
2 / stage 1).
The clean Job carries no code (NRP policy: Kubernetes objects are not storage). Its init container checks the 11 evaluation
files out of the public repository at CLEAN_COMMIT, the commit the finished clean shards ran, and clean_pod.sh at
--script-commit; the main container compares one sha256 over the 12 files with CODE_SHA256 (exit 19, FailJob) before it runs
/src/clean_pod.sh. lp, smoke and partb still name a ConfigMap in their derivation, so --commit is refused for them: they
render for the tests only and cannot be submitted.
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

CLEAN_COMMIT = "3d2a1cb5ba7b7c33ea3a84526ba980be4d37d178"
POD_SCRIPT = "clean_pod.sh"
TTL_S = 604800
POD_SCRIPT_PATH = f"{DIR}/experiments/2026-12-07-future-conditioning-diagnosis/jobs/{POD_SCRIPT}"
MASK_JOBS = EXP.parent / "2026-11-30-action-first-frame-mask" / "jobs"
IFT_JOB = EXP.parent / "2026-11-15-pretrained-start-pairings" / "jobs" / "job-imagined-future-test.yaml"
K = 10
CONFIGS = ("none", "dinov3", "c-radiov4", "dinov3+c-radiov4")
# Joint-mask checkpoints (stage 2 job-imagined-future-test.yaml header, the pods' === MODEL lines)
JOINT = {"none": ("/mnt/proxy/runs/baseline-none-s0", "b25e63e61d6297d523eb75f9e334f179e5faac58c06aaa81da92d4ca3fcdc732"),
         "dinov3": ("/mnt/runs/runs/pairings-dinov3-s0",
                    "81356eb8c77e99cd5fb8bfe6264e3df57c849a5b28f0627a58e66d988d4d59fa"),
         "c-radiov4": ("/mnt/runs/runs/pairings-c-radiov4-s0",
                       "3a6ce690e34d1123fb9ff32d9b4519ed3cc52450ac5fc181c61ca24f9ed8adab"),
         "dinov3+c-radiov4": ("/mnt/runs/runs/pairings-dinov3-c-radiov4-s0",
                              "e88083e7cd4794c06840e17228ce9815f37e37d05ac7ad450f231d5ea718a70a")}
# First-frame-mask checkpoints (the mask experiment's training pods' === MODEL lines, its LOG; Part B only)
FIRST = {"none": ("/mnt/runs/runs/afm-none-s0", "921a640297d3661c5577492f91d7f4b0d7bcf9fd6e326819932a7686bcb3824a"),
         "dinov3": ("/mnt/runs/runs/afm-dinov3-s0", "dc682eb3b36fdb0c6e73da05c6a3975d06af7006c7ed067596ac7af60c3f0474"),
         "c-radiov4": ("/mnt/runs/runs/afm-c-radiov4-s0",
                       "04fb86cc0ba0fd6e7cc42ac44333f8a40a92f582190f874063c2c914f3a91357"),
         "dinov3+c-radiov4": ("/mnt/runs/runs/afm-dinov3-c-radiov4-s0",
                              "73fd18cea8f0756a76ff3cd2062f7e3970b9f1385393f9b319f74ac3958aff54")}
# per-config timing-only episodes per pod-hour, as the mask render.sh (stage 2's renders); they set the caps only
CLEAN_RATE = {"none": 215, "dinov3": 145, "c-radiov4": 143, "dinov3+c-radiov4": 160}
LP_RATE = {"none": 166, "dinov3": 140, "c-radiov4": 135, "dinov3+c-radiov4": 124}
CLEAN_CELLS = {1: (41, 42, 43), 5: (41, 42, 43), 8: (41, 42, 43), 10: (42, 43)}     # wave 1: none, dinov3, c-radiov4
PAIR_CLEAN_CELLS = {1: (41, 42, 43), 10: (42, 43)}                                  # wave 2: the pair has no t_d 5 or 8


def clean_cells(config):
    """PLAN Part A "Cells": items 2 and 3 for the three wave 1 checkpoints, item 4 for the pair."""
    return PAIR_CLEAN_CELLS if config == "dinov3+c-radiov4" else CLEAN_CELLS
# file name in /src -> repo path
SRC = f"{DIR}/src"
EVAL_KEYS = ["rollout.py", "lp_eval.py", "proxy_wam.py", "t5_cache.py", "diagnostics.py", "extract_fastwam.py",
             "extract_features.py", "fastwam_data.py", "setup_env.sh", "setup_sim.sh", "env_bundle.sh"]
EXP_REL = f"{DIR}/experiments/2026-12-07-future-conditioning-diagnosis"
KEY_PATH = {k: f"{SRC}/{k}" for k in EVAL_KEYS}
KEY_PATH.update({"gpu_checks.py": f"{EXP_REL}/gpu_checks.py", "future_quality.py": f"{EXP_REL}/future_quality.py",
                 "imagined_future_test.py": f"{DIR}/experiments/2026-11-15-pretrained-start-pairings/diagnosis/"
                                            "imagined_future_test.py"})


class RenderError(SystemExit):
    pass


def die(msg):
    raise RenderError(f"render.py: {msg}")


def rep(text, old, new, count=1):
    """Replace old by new in the manifest below the leading comment header (which is kept as the template wrote it);
    exactly count matches there, else the render stops."""
    lines = text.splitlines(keepends=True)
    i = 0
    while i < len(lines) and lines[i].startswith("#"):
        i += 1
    head, body = "".join(lines[:i]), "".join(lines[i:])
    n = body.count(old)
    if n != count:
        die(f"expected {count} match(es), found {n}: {old[:90]!r}")
    return head + body.replace(old, new)


def ceil(a, b):
    return (a + b - 1) // b * b


def cfgk(c):
    return c.replace("+", "-")


# ---------------------------------------------------------------------------
# Derivations (asserted exact replacements)
# ---------------------------------------------------------------------------

GUARD_OLD = ("          grep -q '\"action_mask\": *\"first_frame\"' $RUN/config.json || { echo \"ABORT: $RUN/config.json does "
             "not carry action_mask first_frame (not a checkpoint of this experiment)\"; fail 13; }\n"
             "          echo \"checkpoint config.json carries action_mask first_frame\"\n")
GUARD_NEW = ("          if [ -f $RUN/config.json ] && grep -q '\"action_mask\": *\"first_frame\"' $RUN/config.json; then "
             "echo \"ABORT: $RUN/config.json carries action_mask first_frame (Part A runs the joint-mask checkpoints "
             "only)\"; fail 13; fi\n"
             "          echo \"checkpoint config.json: $([ -f $RUN/config.json ] && echo present || echo absent), no "
             "first_frame mask (joint mask; rollout.py refuses t_d < 10 for a first_frame model again at load)\"\n")
HDR_EVAL = """# FUTURE-CONDITIONING DIAGNOSIS PART A, {what} (experiments/2026-12-07-future-conditioning-diagnosis/PLAN.md, Part A
# "Cells"; RUN.md). Rendered by jobs/render.py; never submit a template. One Job per (checkpoint, t_d{seed}); the user's go in
# the experiment window for each. DERIVED from ../../2026-11-30-action-first-frame-mask/jobs/{tpl} (its header follows,
# unchanged, and holds for everything not listed here) by exact string replacements, each asserted (render.py). CHANGES:
#   A. Job name stacking-encoders-fcd-{kind}-<cfgk>-s0-td<T>{eseed}; labels experiment=stacking-fcd and td=<T>.
#   B. Records in /mnt/proxy/rollouts/fcd/<cfgk>-s0/td<T>/{rec} (new folders; rollout.py refuses stage 2's
#      rollouts/pairings/ and the mask experiment's rollouts/afm/ under --t-d, and a file name without td<T>).
#   C. rollout.py run gets --t-d $TD (every record carries t_d; the run config goes to <out>.run-config.json and one
#      "RUN CONFIG" log line). TD is an env value.
#   D. Code ConfigMap stacking-encoders-fcd-eval-src: the same 11 keys at this experiment's source commit (proxy_wam.py,
#      rollout.py and lp_eval.py carry the switch).
#   E. Mask guard inverted: the pod aborts (13) if the checkpoint's config.json carries action_mask first_frame. The
#      checkpoints are stage 2's joint-mask runs (none: stage 1's /mnt/proxy/runs/baseline-none-s0); their config.json may
#      predate the action_mask key, so a missing key or file passes; the model.pt sha256 pin (13) fixes the checkpoint.
#   F. EXPECT_MODEL_SHA is the stage 2 pin (render.py JOINT), not the mask experiment's.
#   G. The banner names this experiment and t_d.
"""
D = "$" + "{"     # a shell "dollar brace" (kept out of the source text that wrote this file)


def derive_eval(kind, tpl_text):
    t = tpl_text
    eseed = "-e__EVAL_SEED__" if kind == "clean" else ""
    t = rep(t, f"name: stacking-encoders-afm-{kind}-__CFGK__-s__SEED__{eseed}\n",
            f"name: stacking-encoders-fcd-{kind}-__CFGK__-s__SEED__-td__TD__{eseed}\n")
    t = rep(t, "{experiment: stacking-afm, ", "{experiment: stacking-fcd, ", 2)
    t = rep(t, "config: __CFGK__, seed:", "config: __CFGK__, td: \"__TD__\", seed:", 2)
    if kind == "lp":
        t = rep(t, "TAG=afm-lp-$CFGK-s$SEED-shard", "TAG=fcd-lp-$CFGK-s$SEED-td$TD-shard")
        t = rep(t, f"OUT=$ROLL/lp-shard{D}SHARD}}", f"OUT=$ROLL/lp-td$TD-shard{D}SHARD}}")
        t = rep(t, 'echo "=== ACTION FIRST-FRAME MASK LIBERO-PLUS EVALUATION (test-set use): config $CONFIG seed $SEED, ',
                'echo "=== FUTURE-CONDITIONING DIAGNOSIS PART A, LIBERO-PLUS AT t_d $TD (test-set use): config $CONFIG '
                'seed $SEED, ')
        t = rep(t, "--clean 0 --order-seed 0 $GRAPH --monitor-s 600", "--clean 0 --order-seed 0 $GRAPH --t-d $TD "
                                                                      "--monitor-s 600")
    else:
        t = rep(t, "TAG=afm-clean-$CFGK-s$SEED-e$EVAL_SEED-shard", "TAG=fcd-clean-$CFGK-s$SEED-td$TD-e$EVAL_SEED-shard")
        t = rep(t, f"OUT=$ROLL/clean-e{D}EVAL_SEED}}-shard", f"OUT=$ROLL/clean-td$TD-e{D}EVAL_SEED}}-shard")
        t = rep(t, 'echo "=== ACTION FIRST-FRAME MASK CLEAN-LIBERO EVALUATION (test-set use): config $CONFIG seed $SEED, ',
                'echo "=== FUTURE-CONDITIONING DIAGNOSIS PART A, CLEAN LIBERO AT t_d $TD (test-set use): config $CONFIG '
                'seed $SEED, ')
        t = rep(t, "--order-seed -1 $GRAPH --monitor-s 600", "--order-seed -1 $GRAPH --t-d $TD --monitor-s 600")
    t = rep(t, "ROLL=$R/rollouts/afm/$CFGK-s$SEED\n", "ROLL=$R/rollouts/fcd/$CFGK-s$SEED/td$TD\n")
    t = rep(t, "stacking-encoders-afm-eval-src", "stacking-encoders-fcd-eval-src", 2)
    t = rep(t, GUARD_OLD, GUARD_NEW)
    t = rep(t, '        - {name: CFGK, value: "__CFGK__"}\n',
            '        - {name: CFGK, value: "__CFGK__"}\n        - {name: TD, value: "__TD__"}   # t_d (render.py --t-d)\n')
    t = rep(t, "the training Job's out folder, afm-<cfg>-s0 (render.sh)", "the stage 2 joint-mask run folder (render.py)")
    if "afm" in "\n".join(l for l in t.splitlines() if not l.lstrip().startswith("#")):
        die("an 'afm' string is left outside comments")
    tpl = f"job-{kind}-eval.template.yaml"
    what = "LIBERO-PLUS AT t_d = 1" if kind == "lp" else "CLEAN LIBERO AT t_d in {1, 5, 8, 10}"
    rec = ("lp-td<T>-shard<i>of16-try<N>.jsonl" if kind == "lp" else
           "clean-td<T>-e<k>-shard<i>of4-try<N>.jsonl")
    return HDR_EVAL.format(what=what, tpl=tpl, kind=kind, seed=", evaluation seed" if kind == "clean" else "",
                           eseed="-e<k>" if kind == "clean" else "", rec=rec) + t


CONFIGMAP_NOTE = "#   D. Code ConfigMap stacking-encoders-fcd-eval-src: the same 11 keys at this experiment's source commit (proxy_wam.py,\n"
GIT_NOTE = ("#   D. NO CONFIGMAP and no script in this manifest (NRP policy: Kubernetes objects are not storage). The init container\n"
            "#      \"code\" checks the same 11 files out of the public repository at SRC_GIT_COMMIT and clean_pod.sh, the script the\n"
            "#      template carried in its args, at SCRIPT_GIT_COMMIT into /src; the main container's args compare one sha256 over\n"
            "#      the 12 with CODE_SHA256 (exit 19, FailJob) and run /src/clean_pod.sh. What the inherited header says of a\n"
            "#      ConfigMap does not hold. ttlSecondsAfterFinished is 604800 (it was 86400: finished pods' logs were lost\n"
            "#      to it, LOG 2026-12-18). The 11 files are this experiment's (proxy_wam.py,\n")
I10 = " " * 10
HASH_OLD = (I10 + 'echo "/src = ConfigMap stacking-encoders-fcd-eval-src; checking its 11 keys against the hashes rendered into '
                  'this manifest (RUN-stage2-eval.md step 4):"\n'
            + I10 + "( cd /src && sha256sum -c - <<'EOF'\n"
            + "".join(f"{I10}FILL_SHA_{k}  {k}\n" for k in EVAL_KEYS)
            + I10 + "EOF\n"
            + I10 + ') || { echo "ABORT: a /src key differs from the hash rendered at submit (the ConfigMap changed after the '
                    'render, or the render did not run)"; fail 19; }\n')
HASH_NEW = (I10 + 'echo "/src = 11 files of commit $SRC_GIT_COMMIT and clean_pod.sh of commit $SCRIPT_GIT_COMMIT, public '
                  'repository, checked against CODE_SHA256 $CODE_SHA256 before this script started (RUN.md); its files:"\n'
            + I10 + "( export LC_ALL=C; cd /src && sha256sum * )\n")
ARGS_HEAD = "        args:\n        - |\n"


def clean_sources(script_commit):
    return [("SRC_GIT_COMMIT", CLEAN_COMMIT, [KEY_PATH[k] for k in EVAL_KEYS]),
            ("SCRIPT_GIT_COMMIT", script_commit, [POD_SCRIPT_PATH])]


def derive_clean(tpl_text, script_commit="FILL_AT_SUBMIT", code_sha="FILL_CODE_SHA256"):
    """(the clean Job's manifest with its code from git, the pod script)."""
    t = derive_eval("clean", tpl_text)
    if t.count(CONFIGMAP_NOTE) != 1:
        die("the header's ConfigMap line was not found exactly once")
    t = t.replace(CONFIGMAP_NOTE, GIT_NOTE)
    t = rep(t, HASH_OLD, HASH_NEW)
    t = rep(t, "  ttlSecondsAfterFinished: 86400\n", f"  ttlSecondsAfterFinished: {TTL_S}\n")
    t = rep(t, "        env:\n        - {name: SRC_GIT_COMMIT, value: FILL_AT_SUBMIT}\n",
            f'        env:\n        - {{name: SRC_GIT_COMMIT, value: "{CLEAN_COMMIT}"}}\n'
            f'        - {{name: SCRIPT_GIT_COMMIT, value: "{script_commit}"}}\n'
            f'        - {{name: CODE_SHA256, value: "{code_sha}"}}\n')
    t = rep(t, "        - {name: src, mountPath: /src, readOnly: true}\n", G.MOUNT)
    t = rep(t, "      - name: src\n        configMap: {name: stacking-encoders-fcd-eval-src}\n", G.VOLUME)
    at = t.index("      - name: main\n")
    start = t.index(ARGS_HEAD, at) + len(ARGS_HEAD)
    end = t.index("        env:\n", start)
    block = t[start:end].splitlines(keepends=True)
    if not all(l.startswith(I10) or not l.strip() for l in block):
        die("the main container's args are not one indented script")
    script = "".join(l[len(I10):] if l.strip() else "\n" for l in block)
    if re.search(r"__[A-Z0-9_]+__|FILL_|@HFTOKEN|@RUNSVOL", script):
        die("a placeholder is inside the pod script")
    t = t[:start] + G.call(POD_SCRIPT) + t[end:]
    return rep(t, "      containers:\n      - name: main\n",
               G.init_container(clean_sources(script_commit)) + "      containers:\n      - name: main\n"), script


def clean_manifest(tpl_text, script_commit):
    if script_commit is None:
        return derive_clean(tpl_text)[0]
    try:
        files = G.read_files(clean_sources(script_commit))
    except G.CodeError as e:
        die(str(e))
    if files[POD_SCRIPT] != derive_clean(tpl_text)[1].encode():
        die(f"{POD_SCRIPT} at {script_commit} is not the script derived from the template: run render.py script and commit it")
    return derive_clean(tpl_text, script_commit, G.code_sha256(files))[0]


SMOKE_HDR = """# SMOKE (PLAN Hand-off (i) through the CUDA graph, (iii) on a real checkpoint, (vi)): one pod, one L4. First
# gpu_checks.py on the checkpoint (prints its lines, exit 3 = a check failed: the Job fails, nothing else runs), then a
# timing-only clean pass of 40 episodes (one per task, evaluation seed 41) at t_d = 1 with the CUDA graph, GPU use sampled
# every 30 s, episode time in the records ([gpu-summary] lines at the end). Records: /mnt/proxy/rollouts/fcd/<cfgk>-s0/
# smoke/smoke-td1-e41-try<N>.jsonl (timing-only: no outcome; never read as a rate). The clean derivation below, plus:
#   S1. Job name stacking-encoders-fcd-smoke-<cfgk>-s0-td1; one completion; labels kind=smoke.
#   S2. ConfigMap stacking-encoders-fcd-smoke-src: the 11 keys, gpu_checks.py, and proxy_wam_base.py (src/proxy_wam.py at
#       5468297, the code before the switch; its sha256 rendered from git).
#   S3. Exit 3 (gpu_checks.py failed) is a FailJob code.
"""


def derive_smoke(clean_text):
    t = derive_eval("clean", clean_text)
    t = rep(t, "name: stacking-encoders-fcd-clean-__CFGK__-s__SEED__-td__TD__-e__EVAL_SEED__\n",
            "name: stacking-encoders-fcd-smoke-__CFGK__-s__SEED__-td__TD__\n")
    t = rep(t, "kind: clean-eval,", "kind: smoke,", 2)
    t = rep(t, ", evalseed: \"__EVAL_SEED__\"}", "}", 2)
    t = rep(t, "ROLL=$R/rollouts/fcd/$CFGK-s$SEED/td$TD\n", "ROLL=$R/rollouts/fcd/$CFGK-s$SEED/smoke\n")
    t = rep(t, f"OUT=$ROLL/clean-td$TD-e{D}EVAL_SEED}}-shard{D}SHARD}}of{D}NSHARDS}}-try$EVAL_TRY.jsonl",
            f"OUT=$ROLL/smoke-td$TD-e{D}EVAL_SEED}}-try$EVAL_TRY.jsonl")
    t = rep(t, "--clean 50 --clean-seed $EVAL_SEED --order-seed -1 $GRAPH --t-d $TD --monitor-s 600 --shard "
               "$SHARD/$NSHARDS\"",
            "--clean 1 --clean-seed $EVAL_SEED --order-seed -1 $GRAPH --t-d $TD --timing-only --monitor-s 60 --shard "
            "0/1\"")
    t = rep(t, "          phase rollout-envs$ENVS\n",
            "          phase gpu-checks\n"
            "          python /src/gpu_checks.py --run-dir $RUN --base /src/proxy_wam_base.py || { rc=$?; echo \"ABORT: "
            "gpu_checks.py exit $rc (GPU CHECK FAILED line above)\"; fail 3; }\n"
            "          phase rollout-envs$ENVS\n")
    t = rep(t, "  completions: 4\n", "  completions: 1\n")
    t = rep(t, '        - {name: NSHARDS, value: "4"}', '        - {name: NSHARDS, value: "1"}')
    t = rep(t, "PART A, CLEAN LIBERO AT t_d $TD (test-set use): config $CONFIG seed $SEED, evaluation seed $EVAL_SEED, "
               "shard ${SHARD}/" + D + "NSHARDS}, 500 of 2,000 rollouts,",
            "SMOKE AT t_d $TD (timing only, test-set inputs, no outcome read): config $CONFIG seed $SEED, evaluation "
            "seed $EVAL_SEED, 40 episodes,")
    t = rep(t, "stacking-encoders-fcd-eval-src", "stacking-encoders-fcd-smoke-src", 2)
    t = rep(t, "checking its 11 keys", "checking its 13 keys")
    t = rep(t, "          FILL_SHA_env_bundle.sh  env_bundle.sh\n",
            "          FILL_SHA_env_bundle.sh  env_bundle.sh\n          FILL_SHA_gpu_checks.py  gpu_checks.py\n"
            "          FILL_SHA_proxy_wam_base.py  proxy_wam_base.py\n")
    m = re.search(r"values: \[2, 10, 13, 15, 19(, 21)?\]", t)
    if not m or t.count(m.group(0)) != 1:
        die("the clean template's FailJob exit codes changed; add 3 (gpu_checks failed) by hand")
    t = t.replace(m.group(0), m.group(0).replace("[2, 10", "[2, 3, 10"))
    t = rep(t, "case $rc in 2|10|13|15|19", "case $rc in 2|3|10|13|15|19") if "case $rc in 2|10|13|15|19" in t else t
    return SMOKE_HDR + t


PARTB_HDR = """# FUTURE-CONDITIONING DIAGNOSIS PART B (experiments/2026-12-07-future-conditioning-diagnosis/PLAN.md "Part B"; RUN.md):
# future_quality.py on the eight checkpoints (joint mask: none, dinov3, c-radiov4, dinov3+c-radiov4, stage 2's; first-frame
# mask: the same four, the mask experiment's), arm I only, noise seeds A and B, the imagined-future test's 600 training
# clips. Test-set use: none. Rendered by jobs/render.py; the user's go in the experiment window. DERIVED from
# ../../2026-11-15-pretrained-start-pairings/jobs/job-imagined-future-test.yaml (its header follows, unchanged, and holds
# for everything not listed here) by exact string replacements, each asserted (render.py). CHANGES:
#   P1. Job name stacking-encoders-fcd-partb-<mode>; labels experiment=stacking-fcd, kind=future-quality.
#   P2. Output /mnt/proxy/future-quality/fcd-partb-<mode>-try<N>-<date>/result.json (new folder; the script refuses an
#       existing one).
#   P3. Eight checkpoints (CK_J_*, CK_F_*) with their sha256 pins (render.py JOINT, FIRST), hashed in parallel as before;
#       no siglip2 or dinov3+siglip2.
#   P4. ConfigMap stacking-encoders-fcd-partb-src: the 9 keys of the imagined-future test plus future_quality.py.
#   P5. Exit 4 of future_quality.py (done, but done check (viii) found a relative difference above 1% from the stored
#       joint-mask values: stop-and-ask) ends the Job at once (FailJob) and prints the result.
#   P6. CHECK_CAP_S stays 21600 s; the PLAN's estimate is under about 4.7 h (PLAN "Compute" item 4, speculative there).
"""

OLD6 = (("NONE", "none"), ("DINOV3", "dinov3"), ("CRADIOV4", "c-radiov4"), ("SIGLIP2", "siglip2"),
        ("DCR", "dinov3-c-radiov4"), ("DSG", "dinov3-siglip2"))


def derive_partb(t):
    t = rep(t, "  name: stacking-encoders-pairings-imagined-future-test\n", "  name: stacking-encoders-fcd-partb-__MODE__\n")
    t = rep(t, "{experiment: stacking-pairings, kind: imagined-future-test, mode: full}",
            "{experiment: stacking-fcd, kind: future-quality, mode: __MODE__}", 2)
    t = rep(t, "TAG=imagined-future-test-$MODE-try$TRY\n", "TAG=fcd-partb-$MODE-try$TRY\n")
    t = rep(t, "OUT=$R/imagined-future-test/$TAG-$D\n", "OUT=$R/future-quality/$TAG-$D\n")
    t = rep(t, "mkdir -p $R/logs $R/imagined-future-test\n", "mkdir -p $R/logs $R/future-quality\n")
    t = rep(t, 'echo "=== IMAGINED-FUTURE TEST ($MODE) on L4 -> $OUT"',
            'echo "=== FUTURE-CONDITIONING DIAGNOSIS PART B, FUTURE QUALITY ($MODE) on L4 -> $OUT"')
    names = [(m, c) for m in ("J", "F") for c in CONFIGS]
    var = lambda m, c: f"{m}_{cfgk(c).upper().replace('-', '')}"
    t = rep(t, " ".join(f'"$SHA_{v}"' for v, _ in OLD6), " ".join(f'"$SHA_{var(m, c)}"' for m, c in names))
    t = rep(t, "stacking-encoders-pairings-imagined-src", "stacking-encoders-fcd-partb-src", 2)
    t = rep(t, "checking its 9 keys against the hashes rendered into this manifest (RUN-imagined-future-test.md step 4)",
            "checking its 10 keys against the hashes rendered into this manifest (this experiment's RUN.md)")
    t = rep(t, "          FILL_SHA_imagined_future_test.py  imagined_future_test.py\n",
            "          FILL_SHA_future_quality.py  future_quality.py\n"
            "          FILL_SHA_imagined_future_test.py  imagined_future_test.py\n")
    t = rep(t, "for f in " + " ".join(f"$CK_{v}" for v, _ in OLD6) + "; do",
            "for f in " + " ".join(f"$CK_{var(m, c)}" for m, c in names) + "; do")
    old_sha = "".join(f"          timeout --kill-after=60 2700 sha256sum $CK_{v} > /work/sha-{k}.txt & PIDS=\"$PIDS $!\"\n"
                      for v, k in OLD6)
    t = rep(t, old_sha, "".join(f"          timeout --kill-after=60 2700 sha256sum $CK_{var(m, c)} > "
                                f"/work/sha-{m}-{cfgk(c)}.txt & PIDS=\"$PIDS $!\"\n" for m, c in names))
    old_chk = "".join(f"          check_sha {k} $CK_{v} $SHA_{v}\n" for v, k in OLD6)
    t = rep(t, old_chk, "".join(f"          check_sha {m}-{cfgk(c)} $CK_{var(m, c)} $SHA_{var(m, c)}\n" for m, c in names))
    t = rep(t, 'echo "the six model.pt sha256 equal the pinned values"',
            'echo "the eight model.pt sha256 equal the pinned values"')
    i0 = t.index('          FLAGS="--feats $R/feats --t5 $R/feats/t5 --ckpt none=')
    i1 = t.index("\n", i0)
    flags = ("          FLAGS=\"--feats $R/feats --t5 $R/feats/t5 "
             + " ".join(f"--ckpt {m}:{c}=$CK_{var(m, c)}" for m, c in names) + " "
             + " ".join(f"--ckpt-sha {m}:{c}=$SHA_{var(m, c)}" for m, c in names)
             + " --batch-size $BATCH_SIZE --read-threads $READ_THREADS --device cuda --out-dir $OUT $DRY\"")
    t = t[:i0] + flags + t[i1:]
    t = rep(t, 'echo "FLAGS: python /src/imagined_future_test.py run $FLAGS"',
            'echo "FLAGS: python /src/future_quality.py run $FLAGS"')
    t = rep(t, "timeout --kill-after=60 $CHECK_CAP_S python /src/imagined_future_test.py run $FLAGS || rc=$?",
            "timeout --kill-after=60 $CHECK_CAP_S python /src/future_quality.py run $FLAGS || rc=$?")
    t = rep(t, "            2) echo \"ABORT: imagined_future_test.py failed (traceback above, or a checkpoint child that "
               "ended with exit code -9: killed, most likely host OOM; see the [ift] lines)\"; fail 2 ;;\n",
            "            2) echo \"ABORT: future_quality.py failed (traceback above, or a checkpoint child that ended with "
            "exit code -9: killed, most likely host OOM)\"; fail 2 ;;\n"
            "            4) echo \"STOP-AND-ASK: done check (viii) found a relative difference above 1% (lines above); "
            "result.json is printed below; read nothing further, ask the planning lead\"; fail 4 ;;\n")
    t = rep(t, "case $rc in 2|3|10|13|15|19)", "case $rc in 2|3|4|10|13|15|19)")
    t = rep(t, "values: [2, 3, 10, 13, 15, 19]", "values: [2, 3, 4, 10, 13, 15, 19]")
    t = rep(t, '        - {name: MODE, value: "full"}', '        - {name: MODE, value: "__MODE__"}')
    t = rep(t, '        - {name: TRY, value: "1"}', '        - {name: TRY, value: "__TRY__"}')
    i0 = t.index("        - {name: CK_NONE, value:")
    i1 = t.index("        - {name: PYTHONUNBUFFERED")
    env = ""
    for m, c in names:
        path, sha = (JOINT if m == "J" else FIRST)[c]
        env += f"        - {{name: CK_{var(m, c)}, value: {path}/model.pt}}\n"
        env += f"        - {{name: SHA_{var(m, c)}, value: {sha}}}\n"
    t = t[:i0] + env + t[i1:]
    body = "\n".join(l for l in t.splitlines() if not l.lstrip().startswith("#"))
    for bad in ("siglip", "SIGLIP", "DSG", "imagined-future-test", "$CK_NONE", "$CK_DCR", "imagined_future_test.py run"):
        if bad in body:
            die(f"{bad!r} is left outside comments in the Part B render")
    return PARTB_HDR + t


# ---------------------------------------------------------------------------
# Fill and write
# ---------------------------------------------------------------------------

def finish(t, subs, name, summary, out_dir):
    for k, v in subs.items():
        t = t.replace(k, str(v))
    body = "\n".join(l for l in t.splitlines() if not l.lstrip().startswith("#"))
    left = sorted(set(re.findall(r"__[A-Z0-9_]+__", body)))
    if left:
        die(f"placeholders left: {left}")
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / name
    p.write_text(f"# RENDERED by jobs/render.py: {summary}\n" + t)
    fills = sorted(set(re.findall(r"FILL_[A-Za-z_]+[A-Za-z0-9_.]*", body)))
    return p, fills


def render(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("kind", choices=("lp", "clean", "smoke", "partb", "derive", "script"))
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--t-d", type=int)
    ap.add_argument("--parallel", type=int)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--try", dest="try_", type=int, default=1)
    ap.add_argument("--mode", choices=("full", "dryrun"), default="full")
    ap.add_argument("--commit")
    ap.add_argument("--script-commit")
    ap.add_argument("--out-dir", default=str(HERE / "rendered"))
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir)
    for n, v in (("--envs", a.envs), ("--try", a.try_)):
        if v < 1:
            die(f"{n} must be a positive integer")
    lp_t = (MASK_JOBS / "job-lp-eval.template.yaml").read_text()
    cl_t = (MASK_JOBS / "job-clean-eval.template.yaml").read_text()
    if a.kind == "script":
        (HERE / POD_SCRIPT).write_text(derive_clean(cl_t)[1])
        print(f"wrote {HERE / POD_SCRIPT}")
        return 0
    if a.commit:
        die(f"--commit is refused: clean runs the code of {CLEAN_COMMIT} (pass --script-commit), and {a.kind} would name a "
            "ConfigMap, which NRP forbids for code; move it to a git checkout as clean first")
    if a.script_commit and a.kind != "clean":
        die("--script-commit is for clean only")
    if a.kind == "derive":
        for name, t in (("lp", derive_eval("lp", lp_t)), ("clean", derive_clean(cl_t)[0]),
                        ("smoke", derive_smoke(cl_t)), ("partb", derive_partb(IFT_JOB.read_text()))):
            print(f"{name}: derived, {len(t.splitlines())} lines")
        return 0
    if a.kind == "partb":
        if a.rest or a.t_d is not None:
            die("partb takes no config and no --t-d")
        p, fills = finish(derive_partb(IFT_JOB.read_text()), {"__MODE__": a.mode, "__TRY__": a.try_},
                          f"job-partb-{a.mode}.yaml", f"partb mode {a.mode}, try {a.try_}, eight checkpoints", out_dir)
        print(f"wrote {p}\n  remaining FILL_ placeholders: {' '.join(fills) or 'none'}")
        return 0
    if not a.rest or a.rest[0] not in CONFIGS:
        die(f"config must be one of {CONFIGS}")
    c = a.rest[0]
    run_dir, sha = JOINT[c]
    subs = {"__CFG__": c, "__CFGK__": cfgk(c), "__SEED__": 0, "__RUNS_PVC__": "stacking-encoders-runs",
            "__ENVS__": a.envs, "__RUN_DIR__": run_dir, "__TRY__": a.try_, "__MODEL_SHA__": sha}
    if a.kind == "lp":
        if a.t_d != 1 or len(a.rest) != 1:
            die("lp: --t-d 1 only, no evaluation seed (PLAN Part A cells: t_d = K reuses stage 2's passes)")
        par = a.parallel or 4
        if not 1 <= par <= 16:
            die("--parallel must be 1..16")
        per = (30090 + 15) // 16
        cap = ceil((2 * per * 3600 + LP_RATE[c] - 1) // LP_RATE[c], 100)
        pod = ceil(1800 + cap + 120, 600)
        jobd = ceil(72000 + ((16 + par - 1) // par + 2) * pod, 3600)
        subs.update({"__TD__": 1, "__ROLLOUT_CAP_S__": cap, "__POD_DEADLINE_S__": pod, "__JOB_DEADLINE_S__": jobd,
                     "__NSHARDS__": 16, "__PARALLEL__": par})
        t, name = derive_eval("lp", lp_t), f"job-lp-{cfgk(c)}-s0-td1.yaml"
        summary = (f"lp {c} seed 0 t_d 1: 16 shards, parallel {par}, rate {LP_RATE[c]}/h, cap {cap} s, pod {pod} s, "
                   f"Job {jobd} s, envs {a.envs}, try {a.try_}, checkpoint {run_dir} ({sha[:12]})")
    elif a.kind == "clean":
        if len(a.rest) != 2 or not a.rest[1].isdigit():
            die("clean needs <config> <evalseed>")
        e = int(a.rest[1])
        cells = clean_cells(c)
        if a.t_d not in cells or e not in cells[a.t_d]:
            die(f"clean {c} t_d {a.t_d} seed {e} is not a cell (PLAN Part A: {cells})")
        par = a.parallel or 4
        if not 1 <= par <= 4:
            die("--parallel must be 1..4")
        cap = ceil((3600000 + CLEAN_RATE[c] - 1) // CLEAN_RATE[c], 100)
        pod = ceil(1800 + cap + 120, 600)
        jobd = ceil(72000 + (max(2, (4 + par - 1) // par) + 2) * pod, 3600)
        subs.update({"__TD__": a.t_d, "__EVAL_SEED__": e, "__ROLLOUT_CAP_S__": cap, "__POD_DEADLINE_S__": pod,
                     "__JOB_DEADLINE_S__": jobd, "__PARALLEL__": par})
        t, name = clean_manifest(cl_t, a.script_commit), f"job-clean-{cfgk(c)}-s0-td{a.t_d}-e{e}.yaml"
        summary = (f"clean {c} seed 0 t_d {a.t_d} evaluation seed {e}: 4 shards, parallel {par}, rate "
                   f"{CLEAN_RATE[c]}/h, cap {cap} s, pod {pod} s, Job {jobd} s, envs {a.envs}, try {a.try_}, "
                   f"checkpoint {run_dir} ({sha[:12]})")
    else:  # smoke
        if len(a.rest) != 1 or a.t_d not in (None, 1):
            die("smoke takes <config> only (t_d 1)")
        cap = 3600
        t = derive_smoke(cl_t)
        subs.update({"__TD__": 1, "__EVAL_SEED__": 41, "__ROLLOUT_CAP_S__": cap, "__POD_DEADLINE_S__": 7200,
                     "__JOB_DEADLINE_S__": 86400, "__PARALLEL__": 1})
        name = f"job-smoke-{cfgk(c)}-s0-td1.yaml"
        summary = (f"smoke {c} seed 0 t_d 1: gpu_checks.py, then 40 timing-only clean episodes (seed 41), cap {cap} s, "
                   f"envs {a.envs}, checkpoint {run_dir} ({sha[:12]})")
    if c == "none":
        t = "\n".join(l for l in t.splitlines() if "@HFTOKEN" not in l) + "\n"
    p, fills = finish(t, subs, name, summary, out_dir)
    print(f"wrote {p}\n  {summary}\n  remaining FILL_ placeholders: {' '.join(fills) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(render())

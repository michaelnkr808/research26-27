"""Imagined-future test: on training clips, does acting on its own imagined future cost an encoder model more than it
costs the no-encoder model?

Stage 2 diagnosis of the pretrained-start pairings. The design is fixed in
experiments/2026-11-15-pretrained-start-pairings/diagnosis/2026-11-25-imagined-future-test-plan.md and is implemented
here as written; the Job steps and the map from each plan item to the function that implements it are in that
experiment's jobs/RUN-imagined-future-test.md. Where the plan left a choice open, the reading taken is marked
"PLAN READING" in a comment and listed in the RUN file.

What it does, per checkpoint (seed 0 of none, dinov3, c-radiov4, siglip2, dinov3+c-radiov4, dinov3+siglip2):
  clips (plan "Clips"): tasks ordered by (suite, instruction); one numpy default_rng(0) over the tasks in that order,
    rng.permutation(n episodes)[:5] per task, sorted by episode id; windows at frames 0, n // 3, 2n // 3; 600 clips.
  inputs (plan "Inputs"): what a training step receives, built by proxy_wam.Data (the checkpoint's own suites and
    sources), Data.load_file + Data.assemble (the training Loader's path; the next batch's files read by a thread pool
    while the GPU runs the current one) and proxy_wam.to_device, data.context_dev set as train() sets it; Data's action, state and feature statistics must equal the checkpoint's config.
  arms (plan "Three arms"), under bf16 autocast as rollout.Policy.act, eager, one batch size, clip-index order:
    I  proxy_wam.infer_actions as it is (denoise(arm="I") repeats it op for op; checked bit for bit);
    M  latent steps 1 and 2 set to train_video_scheduler.add_noise(x, z, tv[k]) before every step, timestep tv[k];
    N  latent steps 1 and 2 set to z before every step, video timestep tv[0].
    The action schedule and both scheduler steps are unchanged in every arm.
  noise (plan "Starting noise"): per noise seed s (A = 0, B = 1) and clip index i, CPU generator k seeded with
    SeedSequence([s, i, k]).generate_state(1)[0]; k = 0 draws the VAE video noise (48, 3, 14, 28) then the action noise
    (32, 7); k = 1, 2, 3 draw the dinov3, c-radiov4, siglip2 channels.
  action error (plan "Action error"): mean over dims 0-5 and the valid steps among the first 10 of the squared
    difference to the demonstration's normalized chunk; a clip with no valid step there is dropped everywhere.
  statistics (plan "Statistics"): Q, Q_A, Q_B, G, Q_N; 1,000 task-level bootstrap draws (seed 0) for Q and G.
  reading rule and outcome case (plan "Reading rule", "What each outcome leads to"), computed in code.
  descriptive items (plan "Also reported"), including the rollout-noise draws (rollout.request_noise, s = 41, 42, 43).
  partial results: in the full run each checkpoint's per-clip metrics go to <out-dir>/metrics-<cfgk>.json as it ends.
  processes: each checkpoint's whole work (checkpoint_work: load, Data, batches, checks) runs in its own spawned child
    process, one at a time, so its host and GPU memory are returned when it exits (dry run try 1 kept about 7 GB of host
    memory after the first checkpoint and was OOMKilled loading the second); the parent gets back what the in-process
    loop kept and does the rest. Host memory (VmRSS etc., the cgroup's memory.current) after each checkpoint's load and
    at its end goes into timing.configs.<c>. --in-process runs the same function in the parent (Mac test only).

Commands:
  run        on the cluster (torch, Fast-WAM, the caches, the six checkpoints, an NVIDIA L4).
             --dry-run: the first 8 clips of the same draw (clip indices 0-7, so the same noise as in the full run),
             every step end to end, every Hand-off done check printed; no statistic of the test is written or printed.
  correlate  on the Mac, after the full run: Spearman over tasks between per-task Q(e) and the per-task clean success
             drop (none minus e) from the committed clean records (not on the cluster volume).

Exit codes (run): 0 done; 3 a pipeline check failed (a checkpoint config that is not the expected seed 0 run, Data
statistics that differ from the config, a clip list that differs between checkpoints, not 40 tasks, a batch size that
does not divide the clip count, arm I differing from proxy_wam.infer_actions, an input that differs from its cache
file, a card that is not exactly "NVIDIA L4", an existing output folder); 2 the script failed (an exception, also one in a checkpoint's child process, a child that ended without its result,
or bad arguments). 1 is not used. A CheckFailed in a child process is exit 3 with its message, as in the parent.

The pure parts (clip draw, error masking, statistics, bootstrap, reading rule, outcome case, Spearman) need only numpy;
the noise generators and the arm loop need torch only, with any object that has FastWAMJoint's inference interface.
Both are tested on the Mac by test_imagined_future_test.py on a tiny synthetic model and synthetic data.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_SRC = HERE.parents[2] / "src" if len(HERE.parents) > 2 else None     # world-model-stacking-encoders/src in the repo
if _SRC is not None and (_SRC / "proxy_wam.py").exists() and str(_SRC) not in sys.path:
    sys.path.append(str(_SRC))                                         # in the pod, PYTHONPATH=/src holds it already

PLAN = "experiments/2026-11-15-pretrained-start-pairings/diagnosis/2026-11-25-imagined-future-test-plan.md"
RUN_DOC = "experiments/2026-11-15-pretrained-start-pairings/jobs/RUN-imagined-future-test.md"

# Checkpoints (plan "Checkpoints"): the reading rule covers the three single encoders; the pairs are descriptive only.
NONE = "none"
SINGLE = ("dinov3", "c-radiov4", "siglip2")
PAIRS = ("dinov3+c-radiov4", "dinov3+siglip2")
CONFIGS = (NONE,) + SINGLE + PAIRS
VAE, VAE_DIM = "vae", 48
LATENT_T, GRID, HORIZON, ACT_DIM = 3, (14, 28), 32, 7     # = proxy_wam.LATENT_T, GRID, HORIZON (asserted in run)
# Clips (plan "Clips")
CLIP_SEED, PER_TASK, N_TASKS = 0, 5, 40
DRY_CLIPS = 8
# Starting noise (plan "Starting noise"): generator k per (noise seed, clip index, k)
ENC_GEN = {"dinov3": 1, "c-radiov4": 2, "siglip2": 3}
NOISE_SEEDS = (("A", 0), ("B", 1))
ROLLOUT_SEEDS = (41, 42, 43)                              # rollout-noise item: rollout.request_noise(s, channels)
ARMS = ("I", "M", "N")
# Action error (plan "Action error")
FIRST, MOTION = 10, 6                                     # first 10 steps (rollout.REPLAN), dims 0-5
# Reading rule (plan "Reading rule"), fixed before the run
ABOUT_MAX, CLEAR_MIN = 1.2, 1.5
BETTER_MAX = 1.0 / 1.2
G_AWAY, G_STAYS = 2.0 / 3.0, 1.0 / 3.0
QN_LABEL_MIN = 1.5
ABOUT, CLEAR, UNCLEAR = "about the same", "clearly worse", "unclear"
AWAY, STAYS, ATTR_UNCLEAR = "goes away with the true future", "stays with the true future", "attribution unclear"
BETTER_LABEL = "better than none"
QN_LABEL = "also present with no future information"
N_BOOT, BOOT_SEED, CI = 1000, 0, (2.5, 97.5)
GPU_NAME = "NVIDIA L4"                                    # torch.cuda.get_device_name of the evaluation card
# PLAN READING: an input differing from its cache file by more than this is a wiring error (exit 3); smaller
# differences are printed and recorded (the plan says "compared", with no tolerance).
INPUT_TOL = 1e-4

OUTCOME_TEXT = {
    1: "Case 1: at least one encoder is 'clearly worse' and 'goes away with the true future'. Candidate 2 is supported "
       "for the encoders named, and only for them; a lead for the next design, not a finding (one training seed). The "
       "lead brings the user the choice of a training-side change that reduces the action part's dependence on the "
       "imagined future (a new training experiment with its own design by PR and the user's go).",
    2: "Case 2: at least one encoder is 'clearly worse', and the imagined future does not explain it or the attribution "
       "is unclear. Reported with G(e) and the Q_N label; the lead and the experiment session look for the cause in the "
       "inference path before anything else is proposed.",
    3: "Case 3: all three single encoders are 'about the same'. The simple form of candidate 2 is not supported; what "
       "remains goes to the user with the choices already open.",
    4: "Case 4: some encoder 'unclear' or 'not firm', none 'clearly worse'. Reported as it is; the user decides, "
       "including whether a larger clip set is worth running.",
}


# Run first in each checkpoint's child process (checkpoint_in_child); None in the pod. The Mac test sets it to a function
# of its own module that installs, in the child, the same stand-ins it installs in the parent (fake model, CUDA no-ops).
CHILD_INIT = None


class CheckFailed(Exception):
    """A pipeline check failed (exit 3)."""


# ---------------------------------------------------------------------------
# Clips (plan "Clips")
# ---------------------------------------------------------------------------

def draw_clips(episodes, task_names, per_task=PER_TASK, seed=CLIP_SEED):
    """episodes: [(suite, episode_id, length, task_id)] as proxy_wam.Data.episodes; task_names: Data.tasks.
    A task is (suite, instruction); tasks are ordered by that pair, a task's episodes by episode id. One
    default_rng(seed) over the tasks in order: rng.permutation(n)[:per_task] picks positions in the id-ordered list,
    then sorted by episode id; windows start at 0, n // 3, 2n // 3. Returns (tasks, clips), clips in clip-index order
    (task order, episode id, window), each {clip, task, suite, instruction, episode_id, length, window, t, ep_index}
    (ep_index: the position in 'episodes', used to assemble the batch)."""
    by_task = {}
    for ei, (s, e, n, ti) in enumerate(episodes):
        by_task.setdefault((str(s), str(task_names[ti])), []).append((int(e), int(n), ei))
    tasks = sorted(by_task)
    rng = np.random.default_rng(seed)
    clips = []
    for k, key in enumerate(tasks):
        eps = sorted(by_task[key])
        ids = [e for e, _, _ in eps]
        if len(ids) != len(set(ids)):
            raise CheckFailed(f"task {key}: duplicate episode ids")
        pick = rng.permutation(len(eps))[:per_task]
        for e, n, ei in sorted(eps[j] for j in pick):
            for w, t in enumerate((0, n // 3, (2 * n) // 3)):
                clips.append({"clip": len(clips), "task": k, "suite": key[0], "instruction": key[1], "episode_id": e,
                              "length": n, "window": w, "t": int(t), "ep_index": ei})
    return tasks, clips


def clip_identity(clips):
    """What must be the same for every checkpoint: (clip index, suite, instruction, episode id, length, window, t)."""
    return [(c["clip"], c["suite"], c["instruction"], c["episode_id"], c["length"], c["window"], c["t"]) for c in clips]


# ---------------------------------------------------------------------------
# Starting noise (plan "Starting noise"; rollout-noise item)
# ---------------------------------------------------------------------------

def gen_seed(s, i, k):
    """int(numpy.random.SeedSequence([s, i, k]).generate_state(1)[0]), the seed of CPU generator k."""
    return int(np.random.SeedSequence([int(s), int(i), int(k)]).generate_state(1)[0])


def clip_noise(s, i, sources, dims):
    """Starting noise of clip i under noise seed s: (video (C, 3, 14, 28), action (32, 7)) float32 on the CPU, channels
    in the config's order [VAE | sources]. Generator 0 draws the VAE channels then the action noise; generator
    ENC_GEN[src] draws that source's channels, so every checkpoint gets the same VAE and action noise and every config
    holding a source gets the same noise for it."""
    import torch
    g0 = torch.Generator(device="cpu").manual_seed(gen_seed(s, i, 0))
    parts = [torch.randn((VAE_DIM, LATENT_T) + GRID, generator=g0)]
    act = torch.randn((HORIZON, ACT_DIM), generator=g0)
    for src in sources:
        g = torch.Generator(device="cpu").manual_seed(gen_seed(s, i, ENC_GEN[src]))
        parts.append(torch.randn((int(dims[src]), LATENT_T) + GRID, generator=g))
    return torch.cat(parts, 0), act


def batch_noise(s, clip_ids, sources, dims):
    import torch
    nz = [clip_noise(s, i, sources, dims) for i in clip_ids]
    return torch.stack([n[0] for n in nz]), torch.stack([n[1] for n in nz])


def rollout_batch_noise(request_noise, s, channels, B):
    """rollout.request_noise(s, channels), the same tensor for every clip of the batch (as rollout.Policy.act stacks
    the cached per-seed tensor for every request)."""
    import torch
    v, a = request_noise(s, channels)
    return torch.stack([v] * B), torch.stack([a] * B)


# ---------------------------------------------------------------------------
# The three arms (plan "Three arms")
# ---------------------------------------------------------------------------

def denoise(model, current, context, context_mask, proprio, noise, mask_fn, arm="I", future=None, steps=10):
    """proxy_wam.infer_actions with noise given, op for op (arm I), plus the arms M and N. Returns (actions (B, 32, 7),
    final video latents (B, C, 3, 14, 28)). mask_fn(model, B, device) is proxy_wam._mask.
      I: unmodified.
      M: before step k, latent steps 1 and 2 := train_video_scheduler.add_noise(future, z, tv[k])[:, :, 1:], the same
         z (the starting video noise) at every step; video timestep tv[k].
      N: before every step, latent steps 1 and 2 := z[:, :, 1:]; video timestep tv[0].
    In every arm: latent step 0 is set to the observation before the first step and after every step; the action
    schedule is unchanged; infer_video_scheduler.step runs on the whole video tensor and infer_action_scheduler.step on
    the actions every step. future: (B, C, 3, 14, 28) cached latents (arm M only), written as they are, also where a
    future latent step is padding."""
    import torch
    assert arm in ARMS, arm
    with torch.no_grad():
        B, C = current.shape[:2]
        dev = current.device
        lat, a = noise[0].to(dev).clone(), noise[1].to(dev).clone()
        assert lat.shape == (B, C, LATENT_T) + GRID and a.shape == (B, HORIZON, ACT_DIM), (lat.shape, a.shape)
        z = noise[0].to(dev) if arm != "I" else None
        if arm == "M":
            assert future is not None and future.shape == lat.shape, (None if future is None else future.shape)
            future = future.to(dev)
        lat[:, :, 0:1] = current
        ctx, cmask = model._append_proprio_to_context(context, context_mask, proprio)
        tv, dv = model.infer_video_scheduler.build_inference_schedule(steps, device=dev, dtype=lat.dtype)
        ta, da = model.infer_action_scheduler.build_inference_schedule(steps, device=dev, dtype=a.dtype)
        mask = mask_fn(model, B, dev)
        for t_v, d_v, t_a, d_a in zip(tv, dv, ta, da):
            t_in = t_v
            if arm == "M":
                lat[:, :, 1:] = model.train_video_scheduler.add_noise(future, z, t_v.expand(B))[:, :, 1:]
            elif arm == "N":
                lat[:, :, 1:] = z[:, :, 1:]
                t_in = tv[0]
            pv, pa = model._joint_denoise_core(latents_video=lat, latents_action=a, timestep_video=t_in.expand(B),
                                               timestep_action=t_a.expand(B), context=ctx, context_mask=cmask,
                                               attention_mask=mask, fuse_vae_embedding_in_latents=True,
                                               action_condition=None)
            lat = model.infer_video_scheduler.step(pv, d_v, lat)
            a = model.infer_action_scheduler.step(pa, d_a, a)
            lat[:, :, 0:1] = current
        return a, lat


def autocast_ctx(device):
    """bf16 autocast on CUDA, as rollout.Policy.act (enabled only on CUDA)."""
    import torch
    dt = torch.device(device).type
    return torch.autocast(device_type=dt, dtype=torch.bfloat16, enabled=dt == "cuda")


# ---------------------------------------------------------------------------
# Action error (plan "Action error") and the per-clip metrics
# ---------------------------------------------------------------------------

def masked_sq_error(pred, demo, is_pad, first=FIRST, dims=MOTION):
    """Per clip: mean over dims [0, dims) and the valid steps among the first 'first' (not is_pad) of (pred - demo)^2;
    NaN for a clip with no valid step there. pred, demo (B, 32, 7); is_pad (B, 32)."""
    pred, demo = np.asarray(pred, np.float64), np.asarray(demo, np.float64)
    valid = ~np.asarray(is_pad, bool)[:, :first]
    d = ((pred[:, :first, :dims] - demo[:, :first, :dims]) ** 2).sum(2)
    n = valid.sum(1) * dims
    s = (d * valid).sum(1)
    out = np.full(len(pred), np.nan)
    np.divide(s, n, out=out, where=n > 0)
    return out


def exec_gripper_sign(norm_actions, inverse):
    """The executed gripper's sign as a rollout computes it (rollout.to_exec): denormalize, g -> 2g - 1, flip, sign."""
    raw = np.asarray(inverse(np.asarray(norm_actions, np.float32)), np.float64)
    return np.sign(-(raw[..., ACT_DIM - 1] * 2 - 1))


def gripper_agreement(pred, demo, is_pad, inverse, first):
    """Per clip: (number of valid steps among the first 'first' where the output's executed gripper sign equals the
    demonstration's, number of valid steps)."""
    valid = ~np.asarray(is_pad, bool)[:, :first]
    eq = exec_gripper_sign(pred, inverse)[:, :first] == exec_gripper_sign(demo, inverse)[:, :first]
    return (eq & valid).sum(1).astype(np.float64), valid.sum(1).astype(np.float64)


METRICS = ("e10_6", "e32_6", "e10_7", "e32_7", "g10_agree", "g10_n", "g32_agree", "g32_n")


def clip_metrics(pred, demo, is_pad, inverse):
    """All per-clip action metrics of one run: the primary error (10 steps, 6 dims) and the descriptive variants."""
    out = {"e10_6": masked_sq_error(pred, demo, is_pad, FIRST, MOTION),
           "e32_6": masked_sq_error(pred, demo, is_pad, HORIZON, MOTION),
           "e10_7": masked_sq_error(pred, demo, is_pad, FIRST, ACT_DIM),
           "e32_7": masked_sq_error(pred, demo, is_pad, HORIZON, ACT_DIM)}
    out["g10_agree"], out["g10_n"] = gripper_agreement(pred, demo, is_pad, inverse, FIRST)
    out["g32_agree"], out["g32_n"] = gripper_agreement(pred, demo, is_pad, inverse, HORIZON)
    return out


def imagination_sums(lat, x, latent_is_pad, slices):
    """Per clip and source group, after arm I: (sum of squared differences between the imagined and the true latent
    steps 1 and 2 over the valid future steps, number of values summed, sum of squares of the true values there).
    lat, x (B, C, 3, 14, 28) torch; latent_is_pad (B, 2). Returns {group: (sq, n, true_sq)} numpy (B,) each."""
    vf = (~latent_is_pad).double()                                             # (B, 2)
    out = {}
    for g, sl in slices.items():
        diff = ((lat[:, sl, 1:].double() - x[:, sl, 1:].double()) ** 2).sum((1, 3, 4))      # (B, 2)
        tru = (x[:, sl, 1:].double() ** 2).sum((1, 3, 4))
        per_step = (sl.stop - sl.start) * GRID[0] * GRID[1]
        out[g] = ((diff * vf).sum(1).cpu().numpy(), (vf.sum(1) * per_step).cpu().numpy(),
                  (tru * vf).sum(1).cpu().numpy())
    return out


# ---------------------------------------------------------------------------
# Statistics (plan "Statistics"), bootstrap, reading rule, outcome case
# ---------------------------------------------------------------------------

def run_names():
    return [f"{arm}_{s}" for arm in ARMS for s, _ in NOISE_SEEDS] + [f"I_R{s}" for s in ROLLOUT_SEEDS]


def clip_err(m, arm, seeds=("A", "B"), metric="e10_6"):
    """Per-clip error of one arm averaged over the given noise seeds. m: {run name: {metric: (n_clips,)}}."""
    return np.mean([np.asarray(m[f"{arm}_{s}"][metric], np.float64) for s in seeds], axis=0)


def mean_over(err, keep):
    return float(np.mean(np.asarray(err)[keep]))


def ratio(a, b):
    return float(a) / float(b) if b != 0 else None


def boot_counts(K, n_boot=N_BOOT, seed=BOOT_SEED):
    """(n_boot, K) how often each task is drawn: rng = default_rng(seed), rng.integers(0, K, K) per draw, in order."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n_boot, K))
    for b in range(n_boot):
        out[b] = np.bincount(rng.integers(0, K, K), minlength=K)
    return out


class Boot:
    """Task-level bootstrap of E: each draw takes all kept clips of each drawn task (a task drawn twice counts twice),
    E_draw = sum over drawn tasks of the task's error sum / its clip count. One set of draws serves every E, so the
    numerator and the denominator of a ratio use the same draw and the same dropped clips. Tasks are in task order
    (the clip draw's), restricted to tasks with at least one kept clip."""

    def __init__(self, task_of_clip, keep, n_boot=N_BOOT, seed=BOOT_SEED):
        task_of_clip, keep = np.asarray(task_of_clip), np.asarray(keep, bool)
        self.tasks = sorted(set(task_of_clip[keep].tolist()))
        self.pos = {t: j for j, t in enumerate(self.tasks)}
        self.idx = np.array([self.pos.get(t, -1) for t in task_of_clip.tolist()])
        self.keep = keep
        self.K = len(self.tasks)
        self.counts = boot_counts(self.K, n_boot, seed)
        self.n = np.bincount(self.idx[keep], minlength=self.K).astype(np.float64)

    def E(self, err):
        s = np.bincount(self.idx[self.keep], weights=np.asarray(err, np.float64)[self.keep], minlength=self.K)
        return (self.counts @ s) / (self.counts @ self.n)


def interval(draws):
    """95% percentile interval (numpy linear) over the finite draws, and how many draws were not finite."""
    d = np.asarray(draws, np.float64)
    fin = d[np.isfinite(d)]
    lo, hi = (np.percentile(fin, CI) if len(fin) else (np.nan, np.nan))
    return [float(lo), float(hi)], int(len(d) - len(fin))


def gap_share(E_e_M, E_n_M, E_e_I, E_n_I):
    """G = 1 - (E(e, M) - E(none, M)) / (E(e, I) - E(none, I)); None where the denominator is not positive."""
    den = E_e_I - E_n_I
    return None if den <= 0 else float(1.0 - (E_e_M - E_n_M) / den)


def zone(q):
    """Step 1 zones from a value of Q (edges as the plan writes them: <= 1.2 about the same, >= 1.5 clearly worse)."""
    if q <= ABOUT_MAX:
        return ABOUT
    if q >= CLEAR_MIN:
        return CLEAR
    return UNCLEAR


def g_zone(g):
    """Step 2 zones from G (>= 2/3 goes away, <= 1/3 stays, between attribution unclear)."""
    if g >= G_AWAY:
        return AWAY
    if g <= G_STAYS:
        return STAYS
    return ATTR_UNCLEAR


def read_encoder(Q, Q_A, Q_B, Q_int, G, Q_N):
    """The reading rule for one single encoder, from the point estimates.
    Step 1: zone of Q; the "better than none" label when Q <= 1 / 1.2 (same zone). Firmness: not firm when Q_A or Q_B
    is in another zone than Q, or when the zone is "clearly worse" and the bootstrap interval of Q includes 1.0; a
    not-firm encoder is treated as "unclear" in the cases. Step 2, only for a firmly "clearly worse" encoder: zone of G,
    and the Q_N label when Q_N >= 1.5.
    PLAN READING: "includes 1.0" is lo <= 1.0 <= hi; the Q_N label is attached only where step 2 applies (the plan
    lists it under step 2), while Q_N itself is reported for every encoder."""
    z = zone(Q)
    reasons = []
    if zone(Q_A) != z:
        reasons.append(f"Q_A is '{zone(Q_A)}'")
    if zone(Q_B) != z:
        reasons.append(f"Q_B is '{zone(Q_B)}'")
    if z == CLEAR and Q_int[0] <= 1.0 <= Q_int[1]:
        reasons.append("the bootstrap interval of Q includes 1.0")
    firm = not reasons
    out = {"Q": Q, "Q_A": Q_A, "Q_B": Q_B, "Q_interval": list(Q_int), "zone": z, "better_than_none": Q <= BETTER_MAX,
           "firm": firm, "not_firm_because": reasons, "treated_as": z if firm else UNCLEAR, "G": G, "Q_N": Q_N,
           "step2": None, "labels": []}
    if out["better_than_none"]:
        out["labels"].append(BETTER_LABEL)
    if firm and z == CLEAR:
        if G is None:                      # cannot happen: Q >= 1.5 makes the denominator positive
            raise CheckFailed("G undefined for a 'clearly worse' encoder")
        out["step2"] = g_zone(G)
        if Q_N is not None and Q_N >= QN_LABEL_MIN:
            out["labels"].append(QN_LABEL)
    return out


def outcome_case(readings):
    """The plan's four cases, exactly one, checked in order. readings: {encoder: read_encoder(...)}."""
    worse = [e for e, r in readings.items() if r["treated_as"] == CLEAR]
    away = [e for e in worse if readings[e]["step2"] == AWAY]
    if away:
        case = 1
    elif worse:
        case = 2
    elif all(r["treated_as"] == ABOUT for r in readings.values()):
        case = 3
    else:
        case = 4
    return {"case": case, "text": OUTCOME_TEXT[case], "clearly_worse": worse, "goes_away": away}


def spread(vals):
    """Largest over smallest (None when a value is missing or the smallest is not positive)."""
    v = list(vals)
    if not v or any(x is None for x in v) or min(v) <= 0:
        return None
    return float(max(v) / min(v))


def statistics(clips, metrics, imag, keep, padded_future):
    """Everything the plan computes from the per-clip results. clips: the clip list; metrics: {config: {run:
    {metric: (n,)}}}; imag: {config: {run: {group: (sq, n, true_sq)}}} for the arm I runs I_A, I_B; keep: (n,) bool
    (clips with a valid step among the first 10); padded_future: (n,) bool (a future latent step is padding)."""
    keep = np.asarray(keep, bool)
    task = np.array([c["task"] for c in clips])
    window = np.array([c["window"] for c in clips])
    boot = Boot(task, keep)
    cfgs = [c for c in CONFIGS if c in metrics]
    E = {c: {arm: mean_over(clip_err(metrics[c], arm), keep) for arm in ARMS} for c in cfgs}
    E_seed = {c: {arm: {s: mean_over(clip_err(metrics[c], arm, (s,)), keep) for s, _ in NOISE_SEEDS} for arm in ARMS}
              for c in cfgs}
    bE = {c: {arm: boot.E(clip_err(metrics[c], arm)) for arm in ("I", "M")} for c in cfgs}

    def block(e):
        """Q, Q_A, Q_B, Q_N, the Q interval, and G with its interval (G where the point denominator is positive)."""
        out = {"Q": ratio(E[e]["I"], E[NONE]["I"]),
               "Q_A": ratio(E_seed[e]["I"]["A"], E_seed[NONE]["I"]["A"]),
               "Q_B": ratio(E_seed[e]["I"]["B"], E_seed[NONE]["I"]["B"]),
               "Q_N": ratio(E[e]["N"], E[NONE]["N"])}
        out["Q_interval"], out["Q_draws_not_finite"] = interval(bE[e]["I"] / bE[NONE]["I"])
        out["G"] = gap_share(E[e]["M"], E[NONE]["M"], E[e]["I"], E[NONE]["I"])
        out["G_interval"] = out["G_draws_not_finite"] = out["G_draws_nonpositive_denominator"] = None
        if out["G"] is not None:
            den = bE[e]["I"] - bE[NONE]["I"]
            with np.errstate(divide="ignore", invalid="ignore"):
                g_draws = 1.0 - (bE[e]["M"] - bE[NONE]["M"]) / den
            # PLAN READING: every finite draw enters the percentile interval as computed, also a draw whose
            # denominator is not positive; those draws are counted. The reading rule uses only the point estimate.
            out["G_interval"], out["G_draws_not_finite"] = interval(g_draws)
            out["G_draws_nonpositive_denominator"] = int((den <= 0).sum())
        return out

    singles, readings = {}, {}
    for e in SINGLE:
        if e not in metrics:
            continue
        blk = block(e)
        if zone(blk["Q"]) != CLEAR:          # G is computed only for an encoder "clearly worse" in step 1
            blk["G"] = blk["G_interval"] = blk["G_draws_not_finite"] = blk["G_draws_nonpositive_denominator"] = None
        singles[e] = blk
        readings[e] = read_encoder(blk["Q"], blk["Q_A"], blk["Q_B"], blk["Q_interval"], blk["G"], blk["Q_N"])
    pairs = {p: block(p) for p in PAIRS if p in metrics}     # descriptive only: no zone, no reading, no case

    # -- descriptive items (plan "Also reported")
    def gshare(m, runs, which):
        a = sum(np.asarray(m[r][f"{which}_agree"])[keep].sum() for r in runs)
        n = sum(np.asarray(m[r][f"{which}_n"])[keep].sum() for r in runs)
        return float(a / n) if n > 0 else None

    E_table = {}
    for c in cfgs:
        E_table[c] = {}
        for arm in ARMS:
            E_table[c][arm] = {}
            for sname, seeds in (("A", ("A",)), ("B", ("B",)), ("both", ("A", "B"))):
                runs = [f"{arm}_{s}" for s in seeds]
                E_table[c][arm][sname] = {
                    **{mt: mean_over(clip_err(metrics[c], arm, seeds, mt), keep) for mt in METRICS if mt[0] == "e"},
                    "gripper_sign_agreement_first10": gshare(metrics[c], runs, "g10"),
                    "gripper_sign_agreement_all32": gshare(metrics[c], runs, "g32")}

    recovery = {}
    for c in cfgs:
        den = E[c]["N"] - E[c]["M"]
        recovery[c] = None if den <= 0 else float((E[c]["N"] - E[c]["I"]) / den)

    imagination = {}
    for c in cfgs:
        if c not in imag:
            continue
        imagination[c] = {}
        for g in imag[c]["I_A"]:
            sq = sum(np.asarray(imag[c][f"I_{s}"][g][0])[keep].sum() for s, _ in NOISE_SEEDS)
            n = sum(np.asarray(imag[c][f"I_{s}"][g][1])[keep].sum() for s, _ in NOISE_SEEDS)
            tr = sum(np.asarray(imag[c][f"I_{s}"][g][2])[keep].sum() for s, _ in NOISE_SEEDS)
            imagination[c][g] = {"mse": float(sq / n) if n > 0 else None,
                                 "true_mean_square": float(tr / n) if n > 0 else None, "n_values": float(n)}
    if NONE in imagination and imagination[NONE].get(VAE, {}).get("mse"):
        for c in imagination:
            if c != NONE and imagination[c].get(VAE, {}).get("mse") is not None:
                imagination[c][VAE]["ratio_to_none"] = imagination[c][VAE]["mse"] / imagination[NONE][VAE]["mse"]

    tinfo = {x["task"]: (x["suite"], x["instruction"]) for x in clips}
    per_task = []
    for t in boot.tasks:
        m_t = keep & (task == t)
        row = {"task": int(t), "suite": tinfo[t][0], "instruction": tinfo[t][1], "n_clips": int(m_t.sum()),
               "E_I": {c: mean_over(clip_err(metrics[c], "I"), m_t) for c in cfgs}}
        row["Q"] = {e: ratio(row["E_I"][e], row["E_I"][NONE]) for e in cfgs if e != NONE}
        per_task.append(row)
    by_window = {}
    for w, name in enumerate(("0", "one third", "two thirds")):
        m_w = keep & (window == w)
        if not m_w.any():
            continue
        Ew = {c: mean_over(clip_err(metrics[c], "I"), m_w) for c in cfgs}
        by_window[name] = {"n_clips": int(m_w.sum()), "E_I": Ew,
                           "Q": {e: ratio(Ew[e], Ew[NONE]) for e in cfgs if e != NONE}}

    rollout_noise = {}
    for c in cfgs:
        Er = {str(s): mean_over(clip_err(metrics[c], "I", (f"R{s}",)), keep) for s in ROLLOUT_SEEDS}
        Eab = {s: E_seed[c]["I"][s] for s, _ in NOISE_SEEDS}
        rows = []
        for t in boot.tasks:
            m_t = keep & (task == t)
            er = {str(s): mean_over(clip_err(metrics[c], "I", (f"R{s}",)), m_t) for s in ROLLOUT_SEEDS}
            eab = [mean_over(clip_err(metrics[c], "I", (s,)), m_t) for s, _ in NOISE_SEEDS]
            rows.append({"task": int(t), "E_I_rollout": er, "rollout_largest_over_smallest": spread(er.values()),
                         "AB_largest_over_smallest": spread(eab)})
        rollout_noise[c] = {"E_I_rollout": Er, "rollout_largest_over_smallest": spread(Er.values()),
                            "E_I_per_clip_noise": Eab, "AB_largest_over_smallest": spread(Eab.values()),
                            "per_task": rows}

    return {
        "n_clips": len(clips), "n_kept": int(keep.sum()), "n_dropped": int((~keep).sum()),
        "dropped_clips": [int(i) for i in np.flatnonzero(~keep)],
        "n_clips_padded_future": int(np.asarray(padded_future, bool).sum()),
        "n_tasks_bootstrap": boot.K,
        "E": E, "E_per_seed": E_seed,
        "single": singles, "reading": readings,
        "outcome": outcome_case(readings) if len(readings) == len(SINGLE) else None,
        "pairs_descriptive": pairs,
        "bootstrap": {"n_draws": N_BOOT, "seed": BOOT_SEED, "percentiles": list(CI),
                      "resampling": "tasks with replacement (default_rng(0).integers(0, K, K) per draw, tasks in clip "
                                    "draw order), all kept clips of each drawn task, a task drawn twice counts twice; "
                                    "one set of draws for every E, so numerator and denominator share the draw and "
                                    "the dropped clips"},
        "descriptive": {
            "E_table": E_table,
            "none_I_B_over_A": ratio(E_seed[NONE]["I"]["B"], E_seed[NONE]["I"]["A"]) if NONE in E_seed else None,
            "recovery_share": recovery, "imagination_error": imagination, "per_task": per_task,
            "by_window": by_window, "rollout_noise": rollout_noise},
    }


# ---------------------------------------------------------------------------
# Correlate (Mac): Spearman over tasks against the committed clean records
# ---------------------------------------------------------------------------

DIR = HERE.parents[2] if len(HERE.parents) > 2 else HERE   # world-model-stacking-encoders/ in the repo
RECORDS = {
    NONE: ("experiments/2026-11-15-pretrained-start-baseline/results/clean-eval/records",
           "clean-none-s0-shard*of4-try1.jsonl"),
    **{e: (f"experiments/2026-11-15-pretrained-start-pairings/results/clean/{e}-s0/records",
           "clean-shard*of4-try1.jsonl") for e in SINGLE},
}


def rankdata(v):
    """Ranks 1..n with ties given their average rank (as scipy.stats.rankdata 'average')."""
    v = np.asarray(v, np.float64)
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(len(v))
    sv = v[order]
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(x, y):
    """Spearman rank correlation (Pearson correlation of average ranks); None when either side is constant."""
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / den) if den > 0 else None


def task_success(files):
    """{(suite, instruction): (successes, trials)} from clean rollout records."""
    succ, n, seen = {}, {}, set()
    for f in files:
        for line in Path(f).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["suite"], int(r["episode_id"]), int(r["eval_seed"]))
            if key in seen:
                raise CheckFailed(f"{f}: duplicate record {key}")
            seen.add(key)
            k = (r["suite"], r["instruction"])
            succ[k] = succ.get(k, 0) + int(r["success"])
            n[k] = n.get(k, 0) + 1
    return {k: (succ[k], n[k]) for k in n}


def correlate(result, records=None):
    """Per single encoder: Spearman over the tasks between the per-task Q(e) and the per-task clean success drop
    (none minus e, success rates over the task's trials). Tasks matched by (suite, instruction)."""
    records = records or {c: sorted((DIR / d).glob(p)) for c, (d, p) in RECORDS.items()}
    succ = {}
    for c, files in records.items():
        if len(files) != 4:
            raise CheckFailed(f"{c}: expected 4 record files, found {len(files)}")
        succ[c] = task_success(files)
    rows = []
    for t in result["statistics"]["descriptive"]["per_task"]:
        k = (t["suite"], t["instruction"])
        for c in records:
            if k not in succ[c]:
                raise CheckFailed(f"{c}: no clean records for {k}")
        rate = {c: succ[c][k][0] / succ[c][k][1] for c in records}
        rows.append({"suite": k[0], "instruction": k[1], "success": {c: list(succ[c][k]) for c in records},
                     **{f"Q_{e}": t["Q"][e] for e in SINGLE}, **{f"drop_{e}": rate[NONE] - rate[e] for e in SINGLE}})
    out = {}
    for e in SINGLE:
        ok = [r for r in rows if r[f"Q_{e}"] is not None]
        out[e] = {"spearman": spearman([r[f"Q_{e}"] for r in ok], [r[f"drop_{e}"] for r in ok]), "n_tasks": len(ok)}
    return {"spearman": out, "rows": rows,
            "records": {c: [str(Path(f).relative_to(DIR)) if str(f).startswith(str(DIR)) else str(f) for f in fs]
                        for c, fs in records.items()}}


# ---------------------------------------------------------------------------
# Host batches, read one batch ahead (as proxy_wam.Loader reads ahead of the training step)
# ---------------------------------------------------------------------------

def batch_keys(cb):
    """The (suite, episode id) files a batch of clips needs, in first-use order."""
    out = []
    for x in cb:
        k = (x["suite"], x["episode_id"])
        if k not in out:
            out.append(k)
    return out


def batch_windows(cb):
    return np.array([[x["ep_index"], x["t"]] for x in cb], np.int64)


def serial_host_batches(data, batches, srcs):
    """The reference path: each batch's files read with Data.load_file in the main thread, files kept only while the
    current batch needs them, then Data.assemble. Yields one host batch per entry of batches, in order."""
    cache = {}
    for cb in batches:
        keys = batch_keys(cb)
        for k in [k for k in cache if k not in keys]:
            del cache[k]
        for k in keys:
            if k not in cache:
                cache[k] = {src: data.load_file(k, src) for src in srcs}
        yield data.assemble(batch_windows(cb), cache)


def prefetched_host_batches(data, batches, srcs, threads=8, ahead=1):
    """The same host batches as serial_host_batches, in the same order, with the files of the next 'ahead' batches read
    by a pool of 'threads' threads (Data.load_file per (episode, source), as proxy_wam.Loader's reader pool) while the
    caller runs the current batch on the GPU. A file is dropped once neither the current nor the next 'ahead' batches
    need it, so at most 1 + ahead batches' episodes are held. Reads change only when files are read, not what is read
    or how a batch is assembled."""
    from concurrent.futures import ThreadPoolExecutor
    keys = [batch_keys(cb) for cb in batches]
    pool = ThreadPoolExecutor(max_workers=max(1, int(threads)))
    files = {}
    try:
        def submit(j):
            if j < len(batches):
                for k in keys[j]:
                    for src in srcs:
                        if (k, src) not in files:
                            files[k, src] = pool.submit(data.load_file, k, src)
        for j in range(min(len(batches), 1 + ahead)):
            submit(j)
        for i, cb in enumerate(batches):
            submit(i + ahead)
            cache = {k: {src: files[k, src].result() for src in srcs} for k in keys[i]}
            hb = data.assemble(batch_windows(cb), cache)
            del cache
            need = {k for j in range(i + 1, min(len(batches), i + 1 + ahead)) for k in keys[j]}
            for fk in [fk for fk in files if fk[0] not in need]:
                del files[fk]
            yield hb
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


# ---------------------------------------------------------------------------
# One batch of one checkpoint: every arm, both noise seeds, the rollout-noise runs
# ---------------------------------------------------------------------------

def run_batch(model, PW, request_noise, bt, ids, sources, dims, slices, inverse, device, check_arm_i):
    """bt: proxy_wam.to_device output for the batch's clips (clip indices ids). Runs I, M, N under noise seeds A and B
    and arm I under rollout.request_noise(s) for s = 41, 42, 43, each under bf16 autocast as rollout.Policy.act.
    check_arm_i: also run proxy_wam.infer_actions on the same inputs and noise under the same autocast and compare it
    with arm I (Hand-off done check 1). Returns ({run: {metric: (B,)}}, {I_A/I_B: {group: (sq, n, true_sq)}},
    [arm I checks])."""
    import torch
    x = bt["latents"]
    current = x[:, :, 0:1]
    B, C = x.shape[:2]
    demo = bt["action"].cpu().numpy()
    is_pad = bt["action_is_pad"].cpu().numpy()
    args = (current, bt["context"], bt["context_mask"], bt["proprio"])
    out, imag, chk = {}, {}, []
    for sname, s in NOISE_SEEDS:
        noise = batch_noise(s, ids, sources, dims)
        for arm in ARMS:
            with autocast_ctx(device):
                a, lat = denoise(model, *args, noise, PW._mask, arm=arm, future=x if arm == "M" else None,
                                 steps=PW.INFER_STEPS)
            if arm == "I" and check_arm_i:
                with autocast_ctx(device):
                    ref = PW.infer_actions(model, *args, noise=noise)
                d = float((ref.float() - a.float()).abs().max())
                chk.append({"seed": sname, "max_abs_diff": d, "equal": bool(torch.equal(ref, a))})
            out[f"{arm}_{sname}"] = clip_metrics(a.float().cpu().numpy(), demo, is_pad, inverse)
            if arm == "I":
                imag[f"I_{sname}"] = imagination_sums(lat, x, bt["latent_is_pad"], slices)
    for s in ROLLOUT_SEEDS:
        noise = rollout_batch_noise(request_noise, s, C, B)
        with autocast_ctx(device):
            a, _ = denoise(model, *args, noise, PW._mask, arm="I", steps=PW.INFER_STEPS)
        out[f"I_R{s}"] = clip_metrics(a.float().cpu().numpy(), demo, is_pad, inverse)
    return out, imag, chk


# ---------------------------------------------------------------------------
# Cluster side (torch, Fast-WAM, caches, checkpoints)
# ---------------------------------------------------------------------------

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def clean_json(x):
    """NaN and inf to None, numpy to Python, so json.dumps(allow_nan=False) holds."""
    if isinstance(x, dict):
        return {str(k): clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean_json(x.tolist())
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    return x


def check_config(cfg, config, PW):
    got = {"config": cfg.get("config"), "seed": cfg.get("seed"), "sources": cfg.get("sources"),
           "suites": cfg.get("suites"), "feats": cfg.get("feats"), "t5": cfg.get("t5"),
           "git_commit": cfg.get("git_commit"), "in_dim": cfg.get("in_dim"), "model_kw": cfg.get("model_kw")}
    if cfg.get("config") != config or int(cfg.get("seed", -1)) != 0 or \
            list(cfg.get("sources", [])) != [PW.VAE] + PW.config_sources(config):
        raise CheckFailed(f"not the {config} seed 0 checkpoint: {got}")
    return got


def check_data_stats(data, cfg):
    """Plan "Inputs": the Data object's action, state and feature statistics equal the checkpoint's."""
    fs = {k: [m.tolist(), s.tolist()] for k, (m, s) in data.fstats.items()}
    out = {"action_norm_equal": data.a_norm.state() == cfg["action_norm"],
           "state_norm_equal": data.s_norm.state() == cfg["state_norm"],
           "feature_stats_equal": fs == cfg["feature_stats"],
           "dims_equal": dict(data.dims) == dict(cfg["dims"]), "in_dim_equal": data.in_dim == cfg["in_dim"]}
    if not all(out.values()):
        raise CheckFailed(f"Data statistics differ from the checkpoint config: {out}")
    return out


def input_check(data, clip, bt, row, feats, PW):
    """Hand-off: one clip's inputs (observation latents, proprio, action chunk) against the cache files they came from,
    read here directly (not through Data.assemble): the VAE file's latent step 0 at frame t, each source's per-frame
    feature at t z-scored with Data's statistics, the meta file's action window (indices clamped, padded delta dims
    zeroed) and state at t, normalized with Data's MinMax. Largest absolute differences."""
    s, e, n, t = clip["suite"], clip["episode_id"], clip["length"], clip["t"]
    meta = np.load(Path(feats) / "meta" / f"{s}.npz")
    ids = [int(v) for v in meta["episode_ids"]]
    j = ids.index(e)
    off = int(np.sum(meta["lengths"][:j]))
    if int(meta["lengths"][j]) != n:
        raise CheckFailed(f"{s} ep {e}: meta length {int(meta['lengths'][j])}, clip length {n}")
    act = meta["action"][off:off + n]
    idx = np.minimum(t + np.arange(HORIZON), n - 1)
    pad = (t + np.arange(HORIZON)) >= n
    a = act[idx].copy()
    a[pad, :PW.DELTA_DIMS] = 0.0
    out = {"clip": clip["clip"], "suite": s, "episode_id": e, "t": t}
    out["action_max_abs_diff"] = float(np.abs(data.a_norm(a) - bt["action"][row].cpu().numpy()).max())
    out["action_is_pad_equal"] = bool(np.array_equal(pad, bt["action_is_pad"][row].cpu().numpy()))
    out["proprio_max_abs_diff"] = float(np.abs(data.s_norm(meta["state"][off + t][None])[0]
                                               - bt["proprio"][row].cpu().numpy()).max())
    sl = data.channel_slices()
    lat0 = bt["latents"][row, :, 0].cpu().numpy()                                     # (C, 14, 28)
    vae = np.load(data._path(PW.VAE, s, e), mmap_mode="r")
    obs = {PW.VAE: float(np.abs(np.transpose(np.asarray(vae[t, 0], np.float32), (2, 0, 1)) - lat0[sl[PW.VAE]]).max())}
    for src in data.sources:
        f = np.load(data._path(src, s, e), mmap_mode="r")
        mu, sd = data.fstats[src]
        zs = (np.asarray(f[t], np.float16).astype(np.float32) - mu) / sd                # (14, 28, D)
        obs[src] = float(np.abs(np.transpose(zs, (2, 0, 1)) - lat0[sl[src]]).max())
    out["observation_max_abs_diff"] = obs
    out["max_abs_diff"] = max([out["action_max_abs_diff"], out["proprio_max_abs_diff"]] + list(obs.values()))
    if out["max_abs_diff"] > INPUT_TOL or not out["action_is_pad_equal"]:
        raise CheckFailed(f"clip {clip['clip']} inputs differ from the cache files: {out}")
    return out


def schedule_check(model, x, z, steps):
    """Hand-off: the ten levels of tv with the share of training draws at or below each (sigma = t /
    num_train_timesteps of the training video scheduler; share = sigma / (shift - (shift - 1) sigma), which is
    s / (5 - 4s) at shift 5); add_noise at the schedule's smallest level against the cached future (and whether the
    schedule has a fully clean level, t = 0; the difference at t = 0 is printed beside it)."""
    import torch
    B, dev = x.shape[0], x.device
    tv, dv = model.infer_video_scheduler.build_inference_schedule(steps, device=dev, dtype=torch.float32)
    ta, da = model.infer_action_scheduler.build_inference_schedule(steps, device=dev, dtype=torch.float32)
    tr = model.train_video_scheduler
    shift, ntt = float(tr.shift), float(tr.num_train_timesteps)
    levels = []
    for k, t in enumerate(tv.tolist()):
        sig = t / ntt
        levels.append({"k": k, "timestep": t, "sigma": sig, "share_of_training_draws_at_or_below":
                       sig / (shift - (shift - 1.0) * sig) if 0.0 <= sig <= 1.0 else None})
    t_min = tv.min()
    noisy = tr.add_noise(x, z, t_min.expand(B))
    at0 = tr.add_noise(x, z, torch.zeros(B, device=dev, dtype=tv.dtype))
    return {"train_video_shift": shift, "num_train_timesteps": ntt, "tv_levels": levels,
            "dv": dv.tolist(), "ta": ta.tolist(), "da": da.tolist(),
            "has_clean_level": bool((tv == 0).any()), "smallest_level": float(t_min),
            "add_noise_smallest_level_max_abs_diff_future": float((noisy[:, :, 1:] - x[:, :, 1:]).abs().max()),
            "add_noise_at_t0_max_abs_diff_future": float((at0[:, :, 1:] - x[:, :, 1:]).abs().max())}


def checkpoint_metrics_path(out_dir, config):
    return Path(out_dir) / f"metrics-{config.replace('+', '-')}.json"


def save_checkpoint_metrics(out_dir, config, clips, m, imag_c, pad10, padf, arm_chk):
    """One checkpoint's per-clip metrics and imagination sums, written (tmp + rename) as soon as the checkpoint ends.
    Full run only: the dry run writes no number of the test. The same values go into result.json at the end; this file
    only keeps them if the pod is lost before that."""
    obj = {"config": config, "clips": [[x["clip"], x["suite"], x["episode_id"], x["t"]] for x in clips],
           "no_valid_step_in_first_10": pad10, "padded_future": padf, "arm_I_vs_infer_actions": arm_chk,
           "per_clip": {r: {mt: m[r][mt] for mt in METRICS} for r in m},
           "imagination_sums": {r: {g: {"sq": v[0], "n": v[1], "true_sq": v[2]} for g, v in d.items()}
                                for r, d in imag_c.items()}}
    p = checkpoint_metrics_path(out_dir, config)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(clean_json(obj), allow_nan=False))
    tmp.replace(p)
    return p


def host_memory():
    """Host memory now, in GB (1e9 bytes), None where not readable (the Mac has neither file): this process's resident
    set from /proc/self/status (VmRSS, its peak so far VmHWM, and its anonymous and file-backed parts RssAnon and
    RssFile) and the pod cgroup's memory.current and memory.peak (cgroup v2, the whole pod: parent and child)."""
    out = {}
    try:
        status = Path("/proc/self/status").read_text()
    except OSError:
        status = ""
    for key in ("VmRSS", "VmHWM", "RssAnon", "RssFile"):
        mt = re.search(rf"^{key}:\s+(\d+) kB", status, re.M)
        out[key] = int(mt.group(1)) * 1024 / 1e9 if mt else None
    for name in ("memory.current", "memory.peak"):
        try:
            out["cgroup_" + name.replace(".", "_")] = int(Path("/sys/fs/cgroup", name).read_text().split()[0]) / 1e9
        except (OSError, ValueError, IndexError):
            out["cgroup_" + name.replace(".", "_")] = None
    return out


def memory_text(mem):
    return ", ".join(f"{k} {'n/a' if v is None else format(v, '.2f') + ' GB'}" for k, v in mem.items())


def checkpoint_work(job):
    """One checkpoint's whole work: load, Data, clip draw and its checks, the batches with every arm and noise draw, the
    per-batch checks. job is a plain dict (picklable, so the same call runs in a child process): config, ckpt, feats,
    t5, device, dry_run, batch_size, read_threads, t_start, tc (when the parent started this checkpoint), ref_ident
    (the first checkpoint's clip identity, None for the first), known_meta (suites whose meta file is already pinned).
    Returns what the run's loop used to keep from one checkpoint: the checks, the clips, the per-clip metrics,
    imagination sums, padding masks, the arm I checks, the timings and the host memory after the load and at the end.
    Raises CheckFailed for a failed pipeline check, as the loop did."""
    import gc
    import torch
    import proxy_wam as PW
    import rollout

    c, device, bs = job["config"], job["device"], int(job["batch_size"])
    t_start, tc = job["t_start"], job["tc"]
    feats, t5 = Path(job["feats"]), Path(job["t5"])
    log = lambda m: print(f"[ift {time.time() - t_start:7.0f}s] {m}", flush=True)
    out = {"meta_files": {}}
    ck = torch.load(job["ckpt"], map_location="cpu", weights_only=False, mmap=True)
    cfg = ck["config"]
    out["config_check"] = check_config(cfg, c, PW)
    suites = cfg["suites"].split(",") if isinstance(cfg["suites"], str) else list(cfg["suites"])
    data = PW.Data(feats, suites, PW.config_sources(c), t5)
    data.context_dev = data.context.to(device)                      # as proxy_wam.train() sets it
    out["data_stats"] = check_data_stats(data, cfg)
    for s in suites:
        if s not in job["known_meta"] and s not in out["meta_files"]:
            p = feats / "meta" / f"{s}.npz"
            out["meta_files"][s] = {"path": str(p), "sha256": sha256_file(p)}
    tk, cl = draw_clips(data.episodes, data.tasks)
    if len(tk) != N_TASKS:
        raise CheckFailed(f"{c}: {len(tk)} tasks, the plan has {N_TASKS}")
    if job["ref_ident"] is None:
        out["ident"] = clip_identity(cl)
        per = {}
        for x_ in cl:
            per[(x_["suite"], x_["instruction"])] = per.get((x_["suite"], x_["instruction"]), 0) + 1
        out["first"] = {"n_clips_full_draw": len(cl), "n_tasks": len(tk),
                        "tasks_with_fewer_than_5_episodes": [list(k) for k in tk if per.get(k, 0) < 3 * PER_TASK]}
    elif clip_identity(cl) != [tuple(x_) for x_ in job["ref_ident"]]:
        raise CheckFailed(f"{c}: the clip list differs from {CONFIGS[0]}'s")
    if job["dry_run"]:
        cl = cl[:DRY_CLIPS]          # PLAN READING: the dry run's 8 clips are clip indices 0-7 of the same draw
    if len(cl) % bs:
        raise CheckFailed(f"batch size {bs} does not divide the {len(cl)} clips (one fixed batch size)")
    clips = cl
    model = PW.build_model(cfg["in_dim"], device, **cfg["model_kw"])         # as rollout.Policy.load
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()
    del ck
    gc.collect()
    t_load = time.time() - tc
    mem_load = host_memory()
    log(f"{c}: model and Data ready in {t_load:.0f}s; {len(clips)} clips, batch {bs}")
    log(f"{c}: host memory after load: {memory_text(mem_load)}")
    sources, dims, slices = list(data.sources), dict(data.dims), data.channel_slices()
    n = len(clips)
    m = {r: {mt: np.full(n, np.nan) for mt in METRICS} for r in run_names()}
    im = {f"I_{s}": {g: [np.zeros(n), np.zeros(n), np.zeros(n)] for g in slices} for s, _ in NOISE_SEEDS}
    pad10, padf = np.zeros(n, bool), np.zeros(n, bool)
    arm_chk, t_batches = [], []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    batches = [clips[b0:b0 + bs] for b0 in range(0, n, bs)]
    # the training Loader's read (Data.load_file per (episode, source)), the next batch read while this one runs
    hosts = prefetched_host_batches(data, batches, [PW.VAE] + sources, threads=job["read_threads"])
    tb = time.time()
    for b0, cb, hb in zip(range(0, n, bs), batches, hosts):
        bt = PW.to_device(hb, data, device)
        del hb
        B = len(cb)
        is_pad = bt["action_is_pad"].cpu().numpy()
        pad10[b0:b0 + B] = ~(~is_pad[:, :FIRST]).any(1)
        padf[b0:b0 + B] = bt["latent_is_pad"].cpu().numpy().any(1)
        ids = [x_["clip"] for x_ in cb]
        if b0 == 0:
            out["inputs"] = input_check(data, cb[0], bt, 0, feats, PW)
            z0 = batch_noise(NOISE_SEEDS[0][1], ids, sources, dims)[0].to(device)
            out["schedule"] = schedule_check(model, bt["latents"], z0, PW.INFER_STEPS)
        # Hand-off done check 1 on every batch of the dry run and on the first batch of each checkpoint in the
        # full run (PLAN READING: a nonzero difference stops the run, exit 3)
        res, ims, chk = run_batch(model, PW, rollout.request_noise, bt, ids, sources, dims, slices,
                                  data.a_norm.inverse, device, check_arm_i=job["dry_run"] or b0 == 0)
        for r_ in chk:
            r_["batch"] = b0 // bs
            arm_chk.append(r_)
            if r_["max_abs_diff"] != 0.0 or not r_["equal"]:
                raise CheckFailed(f"{c} batch {b0 // bs} seed {r_['seed']}: arm I differs from "
                                  f"proxy_wam.infer_actions by {r_['max_abs_diff']}")
        for r_, v in res.items():
            for mt in METRICS:
                m[r_][mt][b0:b0 + B] = v[mt]
        for r_, d in ims.items():
            for g, v in d.items():
                for q in range(3):
                    im[r_][g][q][b0:b0 + B] = v[q]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_batches.append(time.time() - tb)          # includes waiting for this batch's reads
        tb = time.time()
        if (b0 // bs) % 10 == 0 or b0 + bs >= n:
            log(f"{c}: batch {b0 // bs + 1}/{n // bs} in {t_batches[-1]:.1f}s")
    mem_end = host_memory()
    log(f"{c}: host memory at end: {memory_text(mem_end)}")
    out.update({"clips": clips, "m": m, "imag": {r_: {g: tuple(v) for g, v in d.items()} for r_, d in im.items()},
                "pad10": pad10, "padf": padf, "arm_chk": arm_chk,
                "timing": {"load_s": t_load, "batches": len(t_batches), "batch_s_median": float(np.median(t_batches)),
                           "batch_s_total": float(np.sum(t_batches)),
                           "gpu_peak_allocated_gb": (torch.cuda.max_memory_allocated() / 1e9
                                                     if torch.cuda.is_available() else None),
                           "host_memory_after_load": mem_load, "host_memory_at_end": mem_end}})
    del model, data, bt, hosts
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _checkpoint_child(conn, job, init):
    """Body of one checkpoint's child process: run checkpoint_work and send ("ok", result), ("check", message) for a
    CheckFailed, or ("error", traceback) for anything else, then exit (its host and GPU memory go with it)."""
    try:
        if init is not None:
            init()
        msg = ("ok", checkpoint_work(job))
    except CheckFailed as e:
        msg = ("check", str(e))
    except BaseException:
        msg = ("error", traceback.format_exc())
    try:
        conn.send(msg)
    except Exception:                         # e.g. a result that does not pickle
        conn.send(("error", traceback.format_exc()))
    finally:
        conn.close()


def checkpoint_in_child(job):
    """checkpoint_work(job) in a new child process (multiprocessing "spawn": a fresh interpreter, no state shared with
    this one), one at a time; returns its result once the child has exited. A CheckFailed in the child is raised here
    with its message (exit 3); any other failure, or a child that ends without a result (killed, e.g. OOM), raises
    RuntimeError (exit 2)."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    recv, send = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_checkpoint_child, args=(send, job, CHILD_INIT), name=f"ift-{job['config']}")
    p.start()
    send.close()                              # so recv() sees EOF if the child dies before sending
    try:
        kind, val = recv.recv()
    except EOFError:
        p.join()
        raise RuntimeError(f"{job['config']}: the child process ended with exit code {p.exitcode} and sent no result "
                           f"(killed? a negative code is the signal, -9 for an OOM kill)") from None
    finally:
        recv.close()
    p.join()
    if kind == "check":
        raise CheckFailed(val)
    if kind == "error":
        print(f"{job['config']}: the child process failed:\n{val}", flush=True)
        raise RuntimeError(f"{job['config']}: the child process failed (its traceback above)")
    if p.exitcode != 0:
        raise RuntimeError(f"{job['config']}: the child process sent its result but exited with code {p.exitcode}")
    return val



def run(args):
    import gc
    import torch
    import proxy_wam as PW
    import rollout

    t_start = time.time()
    log = lambda m: print(f"[ift {time.time() - t_start:7.0f}s] {m}", flush=True)
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        raise CheckFailed(f"{out_dir} exists: nothing is overwritten; use a new --out-dir")
    ckpt = dict(kv.split("=", 1) for kv in args.ckpt)
    ckpt_sha = dict(kv.split("=", 1) for kv in args.ckpt_sha)
    if sorted(ckpt) != sorted(CONFIGS) or sorted(ckpt_sha) != sorted(CONFIGS):
        raise CheckFailed(f"--ckpt and --ckpt-sha need exactly {CONFIGS}")
    if (PW.LATENT_T, tuple(PW.GRID), PW.HORIZON, PW.VAE_DIM, PW.INFER_STEPS, rollout.REPLAN) != \
            (LATENT_T, GRID, HORIZON, VAE_DIM, 10, FIRST):
        raise CheckFailed("proxy_wam / rollout constants differ from this script's")
    device = args.device
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    if gpu != GPU_NAME:            # exact: "NVIDIA L40" and "NVIDIA L40S" contain "L4" and are refused
        raise CheckFailed(f"GPU {gpu!r}: the manifests pin {GPU_NAME!r} (one card model for all six checkpoints)")
    bs = int(args.batch_size)
    if bs < 1 or DRY_CLIPS % bs:
        raise CheckFailed(f"batch size {bs} must divide the dry run's {DRY_CLIPS} clips (one fixed batch size)")
    out_dir.mkdir(parents=True)
    feats, t5 = Path(args.feats), Path(args.t5)
    pins = {"plan": PLAN, "src_git_commit": os.environ.get("SRC_GIT_COMMIT"), "image": os.environ.get("IMAGE"),
            "feats": str(feats), "t5": str(t5), "batch_size": bs, "gpu": gpu, "torch": torch.__version__,
            "python": sys.version.split()[0], "mode": "dry-run" if args.dry_run else "full",
            "precision": "bf16 autocast as rollout.Policy.act, eager path, fp32 weights",
            "checkpoints": {c: {"path": ckpt[c], "sha256_checked_in_pod": ckpt_sha[c]} for c in CONFIGS},
            "meta_files": {}}
    t5m = t5 / "_meta.json"
    pins["t5_meta"] = {"path": str(t5m), "sha256": sha256_file(t5m) if t5m.exists() else None}
    checks = {"configs": {}, "data_stats": {}, "arm_I_vs_infer_actions": {}, "schedule": {}, "inputs": {},
              "clip_list_equal_across_checkpoints": True}
    timing = {"checkpoint_process": "in-process" if args.in_process else "one spawned child process per checkpoint",
              "configs": {}}
    metrics, imag = {}, {}
    ref_ident, clips, is_pad10, padded = None, None, None, None

    for c in CONFIGS:
        tc = time.time()
        log(f"--- {c}: loading {ckpt[c]}" + (" (in this process)" if args.in_process else " (in a child process)"))
        job = {"config": c, "ckpt": ckpt[c], "feats": str(feats), "t5": str(t5), "device": device,
               "dry_run": bool(args.dry_run), "batch_size": bs, "read_threads": int(args.read_threads),
               "t_start": t_start, "tc": tc, "ref_ident": ref_ident, "known_meta": sorted(pins["meta_files"])}
        # each checkpoint in its own child process, one at a time, so its host and GPU memory are returned when it
        # ends (dry run try 1 kept about 7 GB of host memory after the first checkpoint and was OOMKilled on the
        # second); --in-process runs the same function here (the Mac test checks the two give the same result.json)
        r = checkpoint_work(job) if args.in_process else checkpoint_in_child(job)
        checks["configs"][c] = r["config_check"]
        checks["data_stats"][c] = r["data_stats"]
        for s, v in r["meta_files"].items():
            pins["meta_files"].setdefault(s, v)
        if ref_ident is None:
            ref_ident = r["ident"]
            checks.update(r["first"])
        checks["inputs"][c] = r["inputs"]
        checks["schedule"][c] = r["schedule"]
        clips, m, pad10, padf, arm_chk = r["clips"], r["m"], r["pad10"], r["padf"], r["arm_chk"]
        checks["arm_I_vs_infer_actions"][c] = {"checked": arm_chk,
                                               "max_abs_diff": max(r_["max_abs_diff"] for r_ in arm_chk)}
        if is_pad10 is None:
            is_pad10, padded = pad10, padf
        elif not (np.array_equal(is_pad10, pad10) and np.array_equal(padded, padf)):
            raise CheckFailed(f"{c}: padding masks differ from {CONFIGS[0]}'s")
        metrics[c] = m
        imag[c] = r["imag"]
        if not args.dry_run:      # kept on the volume as each checkpoint ends, so a late pod loss keeps the earlier ones
            save_checkpoint_metrics(out_dir, c, clips, m, imag[c], pad10, padf, arm_chk)
        tr = r["timing"]
        timing["configs"][c] = {"load_s": tr["load_s"], "batches": tr["batches"], "batch_s_median": tr["batch_s_median"],
                                "batch_s_total": tr["batch_s_total"], "total_s": time.time() - tc,
                                "gpu_peak_allocated_gb": tr["gpu_peak_allocated_gb"],
                                "host_memory_after_load": tr["host_memory_after_load"],
                                "host_memory_at_end": tr["host_memory_at_end"]}
        log(f"{c}: done in {timing['configs'][c]['total_s']:.0f}s "
            f"(median batch {timing['configs'][c]['batch_s_median']:.1f}s)")
        del r
        if args.in_process:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        # this process's memory and the pod's once the checkpoint is gone (its child exited)
        timing["configs"][c]["host_memory_after_checkpoint_parent"] = host_memory()
        log(f"{c}: host memory after it ended (this process; cgroup = the pod): "
            f"{memory_text(timing['configs'][c]['host_memory_after_checkpoint_parent'])}")

    keep = ~is_pad10
    checks["n_clips_run"] = len(clips)
    checks["n_clips_dropped_no_valid_step_in_first_10"] = int(is_pad10.sum())
    checks["n_clips_padded_future"] = int(padded.sum())
    sched = [checks["schedule"][c]["tv_levels"] for c in CONFIGS]
    checks["schedule_same_for_all_checkpoints"] = all(s_ == sched[0] for s_ in sched)
    st = statistics(clips, metrics, imag, keep, padded)
    st["clips"] = [{k: v for k, v in x_.items() if k != "ep_index"} for x_ in clips]
    st["per_clip"] = {c: {r_: {mt: metrics[c][r_][mt] for mt in METRICS} for r_ in metrics[c]} for c in metrics}
    timing["total_s"] = time.time() - t_start
    print_done_checks(checks, timing, bs)
    result = clean_json({"test": "imagined-future test", "pins": pins, "pipeline_checks": checks, "timing": timing,
                         "statistics": st})
    if args.dry_run:      # no number of the test is written or printed: done checks, shapes and timings only
        result = {"test": result["test"], "pins": result["pins"], "pipeline_checks": result["pipeline_checks"],
                  "timing": result["timing"],
                  "dry_run_note": "statistics computed end to end on 8 clips and withheld (plan Hand-off: no number "
                                  "of this test is read before the full run)", "statistics_keys": sorted(st)}
    text = json.dumps(result, allow_nan=False)
    (out_dir / "result.json").write_text(text)
    log(f"wrote {out_dir / 'result.json'} ({len(text)} bytes, sha256 {hashlib.sha256(text.encode()).hexdigest()})")
    if not args.dry_run:
        print_summary(result)
    return 0


def print_done_checks(checks, timing, bs):
    """The plan's Hand-off done checks, printed in both modes (they hold no number of the test)."""
    print("=== DONE CHECKS (plan Hand-off)")
    for c, v in checks["arm_I_vs_infer_actions"].items():
        print(f"arm I vs proxy_wam.infer_actions, {c}: largest absolute difference {v['max_abs_diff']:.3g} over "
              f"{len(v['checked'])} checked batch x noise seed runs (expected 0)")
    s = checks["schedule"][CONFIGS[0]]
    print(f"inference video schedule tv (training video scheduler shift {s['train_video_shift']:g}, "
          f"{s['num_train_timesteps']:g} train timesteps; same for all six checkpoints: "
          f"{checks['schedule_same_for_all_checkpoints']}):")
    for lv in s["tv_levels"]:
        sh = lv["share_of_training_draws_at_or_below"]
        print(f"  tv[{lv['k']}] = {lv['timestep']:.4f} (sigma {lv['sigma']:.4f}): share of training draws at or below "
              + ("n/a" if sh is None else f"{sh:.4f}"))
    for c, v in checks["schedule"].items():
        print(f"add_noise vs cached future, {c}: clean level in the schedule: {v['has_clean_level']}; smallest level "
              f"{v['smallest_level']:.4f}, largest absolute difference "
              f"{v['add_noise_smallest_level_max_abs_diff_future']:.4g} (at t = 0: "
              f"{v['add_noise_at_t0_max_abs_diff_future']:.3g})")
    for c, v in checks["inputs"].items():
        print(f"inputs of clip {v['clip']} ({v['suite']} ep {v['episode_id']} t {v['t']}) vs cache files, {c}: action "
              f"{v['action_max_abs_diff']:.3g}, proprio {v['proprio_max_abs_diff']:.3g}, observation "
              + ", ".join(f"{g} {d:.3g}" for g, d in v["observation_max_abs_diff"].items())
              + f"; padding mask equal {v['action_is_pad_equal']}")
    print(f"clips: {checks['n_clips_run']} run of {checks['n_clips_full_draw']} drawn over {checks['n_tasks']} tasks; "
          f"tasks with fewer than 5 episodes: {checks['tasks_with_fewer_than_5_episodes'] or 'none'}; clip list equal "
          f"across checkpoints: {checks['clip_list_equal_across_checkpoints']}; dropped (no valid step in the first "
          f"10): {checks['n_clips_dropped_no_valid_step_in_first_10']}; with a padded future latent step: "
          f"{checks['n_clips_padded_future']}")
    for c, v in checks["data_stats"].items():
        print(f"Data statistics equal the checkpoint config, {c}: {all(v.values())}")
    for c, v in timing["configs"].items():
        print(f"timing {c}: load {v['load_s']:.0f}s, {v['batches']} batches of {bs}, median {v['batch_s_median']:.1f}s, "
              f"total {v['total_s']:.0f}s, GPU peak allocated {v['gpu_peak_allocated_gb']} GB; host memory after load: "
              f"{memory_text(v['host_memory_after_load'])}; at end: {memory_text(v['host_memory_at_end'])}; after it "
              f"ended (parent): {memory_text(v['host_memory_after_checkpoint_parent'])}")


def _f(v, fmt=".4f"):
    return "n/a" if v is None else format(v, fmt)


def print_summary(result):
    st = result["statistics"]
    print("=== SUMMARY (plan reading rule; the descriptive items below it carry no decision)")
    print(f"clips {st['n_clips']}, kept {st['n_kept']}, dropped {st['n_dropped']}, with a padded future latent step "
          f"{st['n_clips_padded_future']}, bootstrap tasks {st['n_tasks_bootstrap']}")
    print("E (primary error, both noise seeds): " + "; ".join(
        f"{c} I {_f(v['I'], '.5g')} M {_f(v['M'], '.5g')} N {_f(v['N'], '.5g')}" for c, v in st["E"].items()))
    for e, r in st["reading"].items():
        g = st["single"][e]
        gtxt = "" if r["G"] is None else \
            f"; G {_f(r['G'])} [{_f(g['G_interval'][0])}, {_f(g['G_interval'][1])}]"
        firm = "firm" if r["firm"] else "not firm (" + "; ".join(r["not_firm_because"]) + ")"
        print(f"{e}: Q {_f(r['Q'])} [{_f(r['Q_interval'][0])}, {_f(r['Q_interval'][1])}] (A {_f(r['Q_A'])}, "
              f"B {_f(r['Q_B'])}), zone '{r['zone']}', {firm}, treated as '{r['treated_as']}'{gtxt}; Q_N {_f(r['Q_N'])}; "
              f"step 2: {r['step2'] or 'not applied'}; labels: {', '.join(r['labels']) or 'none'}")
    print(st["outcome"]["text"] if st["outcome"] else "no outcome case (not all three single encoders present)")
    for p, b in st["pairs_descriptive"].items():
        print(f"{p} (descriptive): Q {_f(b['Q'])} [{_f(b['Q_interval'][0])}, {_f(b['Q_interval'][1])}], "
              f"Q_N {_f(b['Q_N'])}, G {_f(b['G'])}")
    d = st["descriptive"]
    print(f"none, E(I) under noise seed B over seed A: {_f(d['none_I_B_over_A'])}")
    print("recovery share: " + ", ".join(f"{c} {_f(v)}" for c, v in d["recovery_share"].items()))
    for c, v in d["rollout_noise"].items():
        print(f"rollout noise {c}: E(I) at 41/42/43 " + "/".join(_f(x, ".5g") for x in v["E_I_rollout"].values())
              + f", largest/smallest {_f(v['rollout_largest_over_smallest'])}; per-clip noise A/B largest/smallest "
              f"{_f(v['AB_largest_over_smallest'])}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="Plan: " + PLAN + "; steps: " + RUN_DOC)
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run", help="the test, on the cluster (L4)")
    r.add_argument("--feats", required=True, help="extract_fastwam cache root (meta/, vae/, vae_b/, <encoder>/)")
    r.add_argument("--t5", required=True, help="t5_cache.py output dir")
    r.add_argument("--ckpt", action="append", required=True, metavar="CONFIG=PATH",
                   help="model.pt of the config's seed 0 run, once per config (" + ", ".join(CONFIGS) + ")")
    r.add_argument("--ckpt-sha", action="append", required=True, metavar="CONFIG=SHA256",
                   help="the sha256 the pod checked for that model.pt (recorded in the pins)")
    r.add_argument("--out-dir", required=True, help="new folder (refused if it exists)")
    r.add_argument("--batch-size", type=int, default=8,
                   help="one fixed batch size for every arm and checkpoint; must divide 8 (default 8)")
    r.add_argument("--read-threads", type=int, default=8,
                   help="threads reading the next batch's episode files while the GPU runs (default 8)")
    r.add_argument("--dry-run", action="store_true", help="clips 0-7 only; done checks printed; no statistic written")
    r.add_argument("--device", default="cuda")
    r.add_argument("--in-process", action="store_true",
                   help="run every checkpoint in this process (the path before 2026-11-30, kept for the Mac test that "
                        "checks it gives the same result.json); by default each checkpoint runs in its own child "
                        "process, one at a time, so its host and GPU memory are returned when it ends")
    c = sp.add_parser("correlate", help="Mac: Spearman of per-task Q(e) against the committed clean records")
    c.add_argument("--result", required=True, help="result.json of the full run")
    c.add_argument("--out", default=None, help="write the correlation JSON here (default: print only)")
    args = p.parse_args(argv)
    try:
        if args.cmd == "run":
            return run(args)
        res = json.loads(Path(args.result).read_text())
        if res.get("pins", {}).get("mode") != "full":
            raise CheckFailed("correlate needs the full run's result.json")
        out = correlate(res)
        out["result_sha256"] = sha256_file(args.result)
        text = json.dumps(clean_json(out), indent=1, allow_nan=False)
        if args.out:
            Path(args.out).write_text(text + "\n")
        for e, v in out["spearman"].items():
            print(f"Spearman {e}: per-task Q vs clean success drop (none minus {e}), {v['n_tasks']} tasks: "
                  f"{v['spearman']}")
        return 0
    except CheckFailed as e:
        print(f"CHECK FAILED: {e}", flush=True)
        return 3
    except Exception:
        traceback.print_exc()
        return 2


if __name__ == "__main__":
    sys.exit(main())

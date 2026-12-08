"""Part B of experiments/2026-12-07-future-conditioning-diagnosis (PLAN "Part B", "Statistic", "Reading rule", "Also
reported", Hand-off (vii) and (viii)): how close the imagined future is to the true one on training clips, for the
joint-mask and the first-frame-mask checkpoints.

Built on ../2026-11-15-pretrained-start-pairings/diagnosis/imagined_future_test.py (imported, not copied: its clip draw,
per-clip noise generators, arm I loop, imagination sums, input and data checks, read-ahead batches, bootstrap counts and
child-process pattern are used as they are, so every checkpoint gets the clips and the noise that test used). Only arm I
runs (unmodified proxy_wam.infer_actions, done op for op by imagined_future_test.denoise and checked against it), under
noise seeds A = 0 and B = 1, bf16 autocast as rollout.Policy.act, eager, one batch size, clip order fixed.

Eight checkpoints, training seed 0 (PLAN "Part B", "Checkpoints"), each with its own stored mask (asserted):
  joint mask (J):       none, dinov3, c-radiov4, dinov3+c-radiov4
  first-frame mask (F): none, dinov3, c-radiov4, dinov3+c-radiov4
The reading rule covers none, dinov3 and c-radiov4 under both masks; the pairs are descriptive.

Statistic (per mask m and configuration e): e_VAE(e, m) = sum over clips, noise seeds A and B, valid future latent steps
and all 14 x 28 positions of the squared difference between the imagined and the true VAE channels (48), over the
number of values summed; e_enc(e, m, s) the same over source s's channels, reported beside the mean square of the true
values there. rho_m(e) = e_VAE(e, m) / e_VAE(none, m); rho_m^A, rho_m^B from one noise seed; 95% percentile interval
from 1,000 task bootstrap draws (seed 0: imagined_future_test.boot_counts over the 40 tasks in clip-draw order, all clips
of a drawn task, a task drawn twice counts twice), numerator and denominator from the same draw. x_m(e) = rho_m(e) - 1.
Reading rule and cases: PLAN "Reading rule" Part B and "What each outcome leads to" Part B, computed in code below.

Commands:
  run   on Nautilus (torch, Fast-WAM, the caches, the eight checkpoints, an NVIDIA L4). --dry-run: clips 0-7, every done
        check printed, no statistic written or printed.
Exit codes: 0 done; 3 a pipeline check failed (a checkpoint that is not the expected seed 0 run or has another stored
mask, Data statistics differ, clip lists differ, not 40 tasks, batch size, arm I differs from infer_actions, an input
differs from its cache file, not an L4, an existing output folder); 4 done, but done check (viii) found a relative
difference above 1% from the stored joint-mask values (stop-and-ask, PLAN Hand-off (viii)); 2 the script failed.
"""

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_SRC = HERE.parents[1] / "src"
_DIAG = HERE.parents[0] / "2026-11-15-pretrained-start-pairings" / "diagnosis"
for _p in (_DIAG, _SRC):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.append(str(_p))       # in the pod, PYTHONPATH=/src holds both files

import imagined_future_test as IFT     # noqa: E402

PLAN = "experiments/2026-12-07-future-conditioning-diagnosis/PLAN.md"
NONE = "none"
SINGLE = ("dinov3", "c-radiov4")
PAIR = "dinov3+c-radiov4"
CONFIGS = (NONE,) + SINGLE + (PAIR,)
MASKS = {"J": "all", "F": "first_frame"}
CKPTS = tuple(f"{m}:{c}" for m in MASKS for c in CONFIGS)
VAE = IFT.VAE
NOISE_SEEDS = IFT.NOISE_SEEDS               # (("A", 0), ("B", 1))
# Reading rule (PLAN "Reading rule", Part B), fixed before the run
WORSE_MIN, SAME_MAX = 1.10, 1.05
WORSE, SAME, UNCLEAR = "worse", "about the same", "unclear"
AWAY, CARRIES, PARTLY = "excess goes away", "excess carries over", "partly"
CASE_TEXT = {
    "B1": "B1: both encoders 'worse' under the joint mask and 'excess carries over': the encoder models imagine the "
          "picture worse whatever the action part may read (crowding, in its video-prediction form).",
    "B2": "B2: both encoders 'worse' under the joint mask and 'excess goes away': the worse imagined picture goes with "
          "joint training, not with the encoder channels alone.",
    "B3": "B3: none of the above; reported as it is, the user decides.",
}
# Done check (viii): the joint-mask imagination errors stored by the imagined-future test (stage 2 LOG line 1166,
# verified there: "VAE channels, ratio to none" and "encoder channels, MSE over the true mean square")
STORED_J = {"vae_ratio": {"dinov3": 1.1773, "c-radiov4": 1.1993, PAIR: 1.2067},
            "enc_mse": {"dinov3": 0.5797, "c-radiov4": 0.5989},
            "enc_true_mean_square": {"dinov3": 0.8069, "c-radiov4": 0.8879}}
VIII_REL_MAX = 0.01
GPU_NAME = IFT.GPU_NAME
CHILD_INIT = None


class CheckFailed(IFT.CheckFailed):
    pass


def ck_parts(ck):
    m, c = ck.split(":", 1)
    return m, c


# ---------------------------------------------------------------------------
# Statistics (pure numpy)
# ---------------------------------------------------------------------------

def err(imag_ck, group, seeds=("A", "B"), mask=None):
    """(sum of squared differences, number of values, sum of true squares) over the clips in mask (all if None)."""
    sq = n = tr = 0.0
    for s in seeds:
        a, b, c = (np.asarray(v, np.float64) for v in imag_ck[f"I_{s}"][group])
        k = np.ones(len(a), bool) if mask is None else np.asarray(mask, bool)
        sq, n, tr = sq + a[k].sum(), n + b[k].sum(), tr + c[k].sum()
    return sq, n, tr


def mse(imag_ck, group, seeds=("A", "B"), mask=None):
    sq, n, _ = err(imag_ck, group, seeds, mask)
    return float(sq / n) if n > 0 else None


def boot_rho(imag_e, imag_n, task, n_boot=IFT.N_BOOT, seed=IFT.BOOT_SEED):
    """Bootstrap draws of rho = e_VAE(e) / e_VAE(none): tasks in clip-draw order, imagined_future_test.boot_counts."""
    task = np.asarray(task)
    tasks = sorted(set(task.tolist()))
    idx = np.array([tasks.index(t) for t in task.tolist()])
    counts = IFT.boot_counts(len(tasks), n_boot, seed)

    def per_task(imag_ck):
        sq = np.zeros(len(tasks))
        nn = np.zeros(len(tasks))
        for s, _ in NOISE_SEEDS:
            a, b, _c = (np.asarray(v, np.float64) for v in imag_ck[f"I_{s}"][VAE])
            sq += np.bincount(idx, weights=a, minlength=len(tasks))
            nn += np.bincount(idx, weights=b, minlength=len(tasks))
        return sq, nn

    se, ne = per_task(imag_e)
    sn, nn = per_task(imag_n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return ((counts @ se) / (counts @ ne)) / ((counts @ sn) / (counts @ nn))


def seed_zone(r):
    if r is None:
        return UNCLEAR
    if r >= WORSE_MIN:
        return WORSE
    if r <= SAME_MAX:
        return SAME
    return UNCLEAR


def pooled_zone(r, lo):
    if r >= WORSE_MIN and lo > 1.0:
        return WORSE
    if r <= SAME_MAX:
        return SAME
    return UNCLEAR


def final_zone(r, lo, rA, rB):
    """The pooled zone if both noise seeds' zones equal it, otherwise "unclear" (PLAN: seed disagreement overrides
    "worse" and "about the same" alike)."""
    p = pooled_zone(r, lo)
    return p if seed_zone(rA) == p and seed_zone(rB) == p else UNCLEAR


def ff_vs_joint(J, F):
    """Only for an encoder whose joint final zone is "worse"; in order."""
    if J["final"] != WORSE:
        return None
    if F["final"] == SAME:
        return AWAY
    half = J["x"] / 2
    if F["x"] >= half and F["rho_A"] - 1 >= half and F["rho_B"] - 1 >= half:
        return CARRIES
    return PARTLY


def part_b_case(read):
    """read: {(mask, e): block} for the single encoders; None when a reading checkpoint has no measurement."""
    need = [(m, e) for m in MASKS for e in SINGLE]
    if any(read.get(k) is None for k in need):
        return None, "no case: a reading checkpoint has no measurement (PLAN Part B)"
    J = {e: read[("J", e)] for e in SINGLE}
    F = {e: read[("F", e)] for e in SINGLE}
    if all(J[e]["final"] == WORSE for e in SINGLE):
        rel = {e: ff_vs_joint(J[e], F[e]) for e in SINGLE}
        if all(v == CARRIES for v in rel.values()):
            return "B1", CASE_TEXT["B1"]
        if all(v == AWAY for v in rel.values()):
            return "B2", CASE_TEXT["B2"]
    return "B3", CASE_TEXT["B3"]


def statistics(clips, imag, keep=None):
    """imag: {ck: {"I_A"/"I_B": {group: (sq, n, true_sq)}}} per clip. keep: the imagined-future test's clip mask (a
    valid action step among the first 10), used only for done check (viii)."""
    task = np.array([c["task"] for c in clips])
    window = np.array([c["window"] for c in clips])
    suite = np.array([c["suite"] for c in clips])
    E = {ck: {g: {"mse": mse(imag[ck], g), "mse_A": mse(imag[ck], g, ("A",)), "mse_B": mse(imag[ck], g, ("B",)),
                  "true_mean_square": (lambda t: float(t[2] / t[1]) if t[1] > 0 else None)(err(imag[ck], g))}
              for g in imag[ck]["I_A"]} for ck in imag}
    blocks, read = {}, {}
    for m in MASKS:
        n_ck = f"{m}:{NONE}"
        if n_ck not in imag:
            continue
        for e in SINGLE + (PAIR,):
            ck = f"{m}:{e}"
            if ck not in imag:
                continue
            rho = E[ck][VAE]["mse"] / E[n_ck][VAE]["mse"]
            rA = E[ck][VAE]["mse_A"] / E[n_ck][VAE]["mse_A"]
            rB = E[ck][VAE]["mse_B"] / E[n_ck][VAE]["mse_B"]
            ci, nonfin = IFT.interval(boot_rho(imag[ck], imag[n_ck], task))
            b = {"rho": rho, "rho_A": rA, "rho_B": rB, "interval": ci, "draws_not_finite": nonfin, "x": rho - 1}
            if e in SINGLE:
                b.update({"zone_A": seed_zone(rA), "zone_B": seed_zone(rB), "pooled": pooled_zone(rho, ci[0])})
                b["final"] = final_zone(rho, ci[0], rA, rB)
                read[(m, e)] = b
            blocks[ck] = b
    for e in SINGLE:
        if ("J", e) in read and ("F", e) in read:
            read[("F", e)]["vs_joint"] = ff_vs_joint(read[("J", e)], read[("F", e)])
    case, text = part_b_case(read)
    by_window, by_suite = {}, {}
    for label, sel, keys in (("window", window, ((0, "0"), (1, "one third"), (2, "two thirds"))),
                             ("suite", suite, tuple((s, s) for s in sorted(set(suite.tolist()))))):
        out = by_window if label == "window" else by_suite
        for v, name in keys:
            k = sel == v
            out[name] = {"n_clips": int(k.sum())}
            for m in MASKS:
                n_ck = f"{m}:{NONE}"
                if n_ck not in imag:
                    continue
                den = mse(imag[n_ck], VAE, mask=k)
                for e in SINGLE + (PAIR,):
                    ck = f"{m}:{e}"
                    if ck in imag and den:
                        out[name][ck] = mse(imag[ck], VAE, mask=k) / den
    return {"n_clips": len(clips), "E": E, "rho": {ck: b for ck, b in blocks.items()},
            "reading": {f"{m}:{e}": b for (m, e), b in read.items()}, "case": case, "case_text": text,
            "descriptive": {"rho_by_window": by_window, "rho_by_suite": by_suite},
            "bootstrap": {"n_draws": IFT.N_BOOT, "seed": IFT.BOOT_SEED, "percentiles": list(IFT.CI),
                          "resampling": "the 40 tasks with replacement (imagined_future_test.boot_counts), all clips of "
                                        "a drawn task, numerator and denominator from the same draw"},
            "check_viii": check_viii(imag, keep)}


def check_viii(imag, keep):
    """Done check (viii): the rerun joint-mask values (computed over the imagined-future test's kept clips, as it
    computed them) against the stored ones; a relative difference above 1% on any of them is a stop-and-ask."""
    if f"J:{NONE}" not in imag:
        return None
    rows = []
    den = mse(imag[f"J:{NONE}"], VAE, mask=keep)
    for e, v in STORED_J["vae_ratio"].items():
        if f"J:{e}" in imag:
            rows.append(("vae_ratio", e, v, mse(imag[f"J:{e}"], VAE, mask=keep) / den))
    for e in STORED_J["enc_mse"]:
        if f"J:{e}" in imag:
            sq, n, tr = err(imag[f"J:{e}"], e, mask=keep)
            rows.append(("enc_mse", e, STORED_J["enc_mse"][e], sq / n))
            rows.append(("enc_true_mean_square", e, STORED_J["enc_true_mean_square"][e], tr / n))
    out = [{"item": i, "config": e, "stored": s, "rerun": float(r), "relative_difference": float(abs(r - s) / abs(s))}
           for i, e, s, r in rows]
    return {"rows": out, "max_relative_difference": max((r["relative_difference"] for r in out), default=None),
            "stop_and_ask": any(r["relative_difference"] > VIII_REL_MAX for r in out)}


# ---------------------------------------------------------------------------
# Cluster side
# ---------------------------------------------------------------------------

def check_mask(cfg, model, mask_code, PW):
    """Done check (vii): the checkpoint's stored mask is the one its row names, and the rebuilt model carries it."""
    want = MASKS[mask_code]
    stored = cfg.get("model_kw", {}).get("action_mask", "all")
    got = getattr(model, "action_mask", "all")
    if stored != want or got != want:
        raise CheckFailed(f"{mask_code}: stored mask {stored!r}, model mask {got!r}, expected {want!r}")
    return {"stored": stored, "model": got}


def checkpoint_work(job):
    """One checkpoint: load, Data, clip draw and its checks, arm I under noise seeds A and B on every batch, the arm I
    check against proxy_wam.infer_actions (first batch; every batch in the dry run). Plain-dict job (picklable)."""
    import gc
    import torch
    import proxy_wam as PW

    ck, device, bs = job["ck"], job["device"], int(job["batch_size"])
    mcode, c = ck_parts(ck)
    t_start = job["t_start"]
    feats, t5 = Path(job["feats"]), Path(job["t5"])
    log = lambda s: print(f"[fcd-b {time.time() - t_start:7.0f}s] {s}", flush=True)
    out = {}
    tc = time.time()
    st = torch.load(job["path"], map_location="cpu", weights_only=False, mmap=True)
    cfg = st["config"]
    out["config_check"] = IFT.check_config(cfg, c, PW)
    suites = cfg["suites"].split(",") if isinstance(cfg["suites"], str) else list(cfg["suites"])
    data = PW.Data(feats, suites, PW.config_sources(c), t5)
    data.context_dev = data.context.to(device)
    out["data_stats"] = IFT.check_data_stats(data, cfg)
    tk, cl = IFT.draw_clips(data.episodes, data.tasks)
    if len(tk) != IFT.N_TASKS:
        raise CheckFailed(f"{ck}: {len(tk)} tasks, the plan has {IFT.N_TASKS}")
    ident = IFT.clip_identity(cl)
    if job["ref_ident"] is not None and ident != [tuple(x) for x in job["ref_ident"]]:
        raise CheckFailed(f"{ck}: the clip list differs from {CKPTS[0]}'s")
    out["ident"] = ident
    if job["dry_run"]:
        cl = cl[:IFT.DRY_CLIPS]
    if len(cl) % bs:
        raise CheckFailed(f"batch size {bs} does not divide the {len(cl)} clips")
    model = PW.build_model(cfg["in_dim"], device, **cfg["model_kw"])
    model.load_state_dict(st["model"])
    model = model.to(device).eval()
    del st
    gc.collect()
    out["mask_check"] = check_mask(cfg, model, mcode, PW)
    log(f"{ck}: ready in {time.time() - tc:.0f}s, mask {out['mask_check']['stored']}, {len(cl)} clips, batch {bs}")
    sources, dims, slices = list(data.sources), dict(data.dims), data.channel_slices()
    n = len(cl)
    im = {f"I_{s}": {g: [np.zeros(n), np.zeros(n), np.zeros(n)] for g in slices} for s, _ in NOISE_SEEDS}
    pad10 = np.zeros(n, bool)
    arm_chk, t_batches = [], []
    batches = [cl[b0:b0 + bs] for b0 in range(0, n, bs)]
    hosts = IFT.prefetched_host_batches(data, batches, [PW.VAE] + sources, threads=job["read_threads"])
    tb = time.time()
    for b0, cb, hb in zip(range(0, n, bs), batches, hosts):
        bt = PW.to_device(hb, data, device)
        del hb
        B = len(cb)
        x = bt["latents"]
        pad10[b0:b0 + B] = ~(~bt["action_is_pad"].cpu().numpy()[:, :IFT.FIRST]).any(1)
        ids = [x_["clip"] for x_ in cb]
        if b0 == 0:
            out["inputs"] = IFT.input_check(data, cb[0], bt, 0, feats, PW)
        args = (x[:, :, 0:1], bt["context"], bt["context_mask"], bt["proprio"])
        for sname, s in NOISE_SEEDS:
            noise = IFT.batch_noise(s, ids, sources, dims)
            with IFT.autocast_ctx(device):
                a, lat = IFT.denoise(model, *args, noise, PW._mask, arm="I", steps=PW.INFER_STEPS)
            if job["dry_run"] or b0 == 0:
                with IFT.autocast_ctx(device):
                    ref = PW.infer_actions(model, *args, noise=noise)
                d = float((ref.float() - a.float()).abs().max())
                arm_chk.append({"batch": b0 // bs, "seed": sname, "max_abs_diff": d, "equal": bool(torch.equal(ref, a))})
                if d != 0.0 or not torch.equal(ref, a):
                    raise CheckFailed(f"{ck} batch {b0 // bs} seed {sname}: arm I differs from infer_actions by {d}")
            for g, v in IFT.imagination_sums(lat, x, bt["latent_is_pad"], slices).items():
                for q in range(3):
                    im[f"I_{sname}"][g][q][b0:b0 + B] = v[q]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_batches.append(time.time() - tb)
        tb = time.time()
        if (b0 // bs) % 10 == 0 or b0 + bs >= n:
            log(f"{ck}: batch {b0 // bs + 1}/{n // bs} in {t_batches[-1]:.1f}s")
    out.update({"clips": cl, "imag": {r: {g: tuple(v) for g, v in d.items()} for r, d in im.items()}, "pad10": pad10,
                "arm_chk": arm_chk, "timing": {"total_s": time.time() - tc, "batch_s_median": float(np.median(t_batches)),
                                               "gpu_peak_allocated_gb": (torch.cuda.max_memory_allocated() / 1e9
                                                                         if torch.cuda.is_available() else None),
                                               "host_memory_at_end": IFT.host_memory()}})
    del model, data
    gc.collect()
    return out


def _child(conn, job, init):
    try:
        if init is not None:
            init()
        msg = ("ok", checkpoint_work(job))
    except IFT.CheckFailed as e:
        msg = ("check", str(e))
    except BaseException:
        msg = ("error", traceback.format_exc())
    try:
        conn.send(msg)
    finally:
        conn.close()


def in_child(job):
    """checkpoint_work in its own spawned process, one at a time (imagined_future_test.checkpoint_in_child's pattern:
    the host and GPU memory of a checkpoint go when its process ends)."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    recv, send = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_child, args=(send, job, CHILD_INIT), name=f"fcd-b-{job['ck']}")
    p.start()
    send.close()
    try:
        kind, val = recv.recv()
    except EOFError:
        p.join()
        raise RuntimeError(f"{job['ck']}: the child process ended with code {p.exitcode} and sent no result") from None
    finally:
        recv.close()
    p.join()
    if kind == "check":
        raise CheckFailed(val)
    if kind == "error":
        print(val, flush=True)
        raise RuntimeError(f"{job['ck']}: the child process failed (traceback above)")
    return val


def run(args):
    import torch
    import proxy_wam as PW

    t_start = time.time()
    log = lambda s: print(f"[fcd-b {time.time() - t_start:7.0f}s] {s}", flush=True)
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        raise CheckFailed(f"{out_dir} exists: nothing is overwritten")
    path = dict(kv.split("=", 1) for kv in args.ckpt)
    sha = dict(kv.split("=", 1) for kv in args.ckpt_sha)
    if sorted(path) != sorted(CKPTS) or sorted(sha) != sorted(CKPTS):
        raise CheckFailed(f"--ckpt and --ckpt-sha need exactly {CKPTS}")
    if (PW.LATENT_T, tuple(PW.GRID), PW.HORIZON, PW.VAE_DIM, PW.INFER_STEPS) != \
            (IFT.LATENT_T, IFT.GRID, IFT.HORIZON, IFT.VAE_DIM, 10):
        raise CheckFailed("proxy_wam constants differ from the imagined-future test's")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    if gpu != GPU_NAME:              # exact, as the imagined-future test (the Mac test fakes the card name)
        raise CheckFailed(f"GPU {gpu!r}: one card model for all eight checkpoints, {GPU_NAME!r}")
    bs = int(args.batch_size)
    if bs < 1 or IFT.DRY_CLIPS % bs:
        raise CheckFailed(f"batch size {bs} must divide {IFT.DRY_CLIPS}")
    out_dir.mkdir(parents=True)
    pins = {"plan": PLAN, "src_git_commit": os.environ.get("SRC_GIT_COMMIT"), "image": os.environ.get("IMAGE"),
            "feats": args.feats, "t5": args.t5, "batch_size": bs, "gpu": gpu, "torch": torch.__version__,
            "mode": "dry-run" if args.dry_run else "full", "arm": "I only", "noise_seeds": dict(NOISE_SEEDS),
            "precision": "bf16 autocast as rollout.Policy.act, eager, fp32 weights",
            "checkpoints": {ck: {"path": path[ck], "sha256_checked_in_pod": sha[ck], "mask": MASKS[ck_parts(ck)[0]]}
                            for ck in CKPTS}}
    checks = {"config": {}, "data_stats": {}, "mask": {}, "inputs": {}, "arm_I_vs_infer_actions": {},
              "clip_list_equal_across_checkpoints": True}
    imag, ref, clips, keep, timing = {}, None, None, None, {}
    for ck in CKPTS:
        log(f"--- {ck}: {path[ck]}")
        job = {"ck": ck, "path": path[ck], "feats": args.feats, "t5": args.t5, "device": args.device,
               "dry_run": bool(args.dry_run), "batch_size": bs, "read_threads": int(args.read_threads),
               "t_start": t_start, "ref_ident": ref}
        r = checkpoint_work(job) if args.in_process else in_child(job)
        ref = ref or r["ident"]
        checks["config"][ck], checks["data_stats"][ck] = r["config_check"], r["data_stats"]
        checks["mask"][ck], checks["inputs"][ck] = r["mask_check"], r["inputs"]
        checks["arm_I_vs_infer_actions"][ck] = {"checked": r["arm_chk"],
                                                "max_abs_diff": max(x["max_abs_diff"] for x in r["arm_chk"])}
        if keep is None:
            clips, keep = r["clips"], ~r["pad10"]
        elif not np.array_equal(keep, ~r["pad10"]):
            raise CheckFailed(f"{ck}: padding mask differs from {CKPTS[0]}'s")
        imag[ck] = r["imag"]
        timing[ck] = r["timing"]
    print("=== DONE CHECKS (PLAN Hand-off (vii))")
    for ck in CKPTS:
        print(f"{ck}: stored mask {checks['mask'][ck]['stored']} (asserted), arm I vs infer_actions largest absolute "
              f"difference {checks['arm_I_vs_infer_actions'][ck]['max_abs_diff']:.3g} (expected 0)")
    print(f"clip list identical across the eight checkpoints: {checks['clip_list_equal_across_checkpoints']} "
          f"({len(clips)} clips run); clips without a valid action step in the first 10: {int((~keep).sum())}")
    st = statistics(clips, imag, keep)
    result = IFT.clean_json({"test": "future-conditioning diagnosis Part B", "pins": pins, "pipeline_checks": checks,
                             "timing": timing, "statistics": st,
                             "clips": [{k: v for k, v in x.items() if k != "ep_index"} for x in clips]})
    if args.dry_run:
        result = {k: result[k] for k in ("test", "pins", "pipeline_checks", "timing")}
        result["dry_run_note"] = "statistics computed on 8 clips and withheld"
    text = json.dumps(result, allow_nan=False)
    (out_dir / "result.json").write_text(text)
    log(f"wrote {out_dir / 'result.json'} (sha256 {hashlib.sha256(text.encode()).hexdigest()})")
    if args.dry_run:
        return 0
    print_summary(st)
    return 4 if st["check_viii"] and st["check_viii"]["stop_and_ask"] else 0


def _f(v, fmt=".4f"):
    return "n/a" if v is None else format(v, fmt)


def print_summary(st):
    print("=== DONE CHECK (viii): rerun joint-mask values against stage 2 LOG line 1166")
    v8 = st["check_viii"]
    for r in (v8 or {}).get("rows", []):
        print(f"  {r['item']} {r['config']}: stored {r['stored']}, rerun {r['rerun']:.6f}, relative difference "
              f"{r['relative_difference']:.4%}")
    if v8 and v8["stop_and_ask"]:
        print("STOP-AND-ASK: a relative difference above 1% (PLAN Hand-off (viii)); read nothing further, ask the lead")
    print("=== SUMMARY (PLAN Part B reading rule) [one training seed per checkpoint; a lead, not a finding]")
    for ck, b in st["rho"].items():
        rd = st["reading"].get(ck)
        print(f"{ck}: rho {_f(b['rho'])} [{_f(b['interval'][0])}, {_f(b['interval'][1])}] (A {_f(b['rho_A'])}, "
              f"B {_f(b['rho_B'])})" + (f"; seed zones {rd['zone_A']} / {rd['zone_B']}, pooled {rd['pooled']}, final "
                                        f"'{rd['final']}'" + (f", vs joint: {rd.get('vs_joint')}" if ck.startswith("F")
                                                              else "") if rd else " (descriptive)"))
    print(f"case: {st['case'] or 'none'}: {st['case_text']}")
    for ck, g in st["E"].items():
        print(f"  e {ck}: " + "; ".join(f"{k} mse {_f(v['mse'], '.5g')} (true mean square "
                                        f"{_f(v['true_mean_square'], '.5g')})" for k, v in g.items()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--feats", required=True)
    r.add_argument("--t5", required=True)
    r.add_argument("--ckpt", action="append", required=True, metavar="MASK:CONFIG=PATH",
                   help="model.pt per checkpoint, once each: " + ", ".join(CKPTS))
    r.add_argument("--ckpt-sha", action="append", required=True, metavar="MASK:CONFIG=SHA256")
    r.add_argument("--out-dir", required=True)
    r.add_argument("--batch-size", type=int, default=8)
    r.add_argument("--read-threads", type=int, default=8)
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--device", default="cuda")
    r.add_argument("--in-process", action="store_true", help="Mac test only: every checkpoint in this process")
    args = p.parse_args(argv)
    try:
        return run(args)
    except IFT.CheckFailed as e:
        print(f"CHECK FAILED: {e}", flush=True)
        return 3
    except Exception:
        traceback.print_exc()
        return 2


if __name__ == "__main__":
    sys.exit(main())

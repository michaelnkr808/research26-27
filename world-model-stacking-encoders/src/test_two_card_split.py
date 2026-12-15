"""CPU checks for the two-card layer split (two_card_split.py; pretrained_train.py and pretrained_sizing.py
--split-devices / --split-layer / --record-dir). Run from src/: python test_two_card_split.py

The model is the tiny real FastWAMJoint the other tests build (test_pretrained_sizing.TINY, Wan's real tensor names at
width 48) with 4 layer pairs and the split at 2, so pairs 0-1 and every embedding stay on the first device, pairs 2-3 and
both heads go on the second, as the 16-layer 8 / 8 split does.

Tolerance: none. Every comparison is exact (torch.equal, ==). With both "devices" the CPU, Tensor.to is a no-op, so the
split path runs the copied MoT loop, the head wrappers and the split clip on the same tensors as the one-device path; and
check 3 repeats the run with every boundary transfer forced to be a real copy (Tensor.to(copy=True), the same autograd
node as a copy between cards), which is also exact: the gradients of the tensors used on both sides of the boundary are
summed in the same order. cpu + mps cannot be tried: Fast-WAM's RoPE uses float64 and complex128, which MPS lacks (the
attempt raises TypeError, printed in check 3).

What a one-device Mac can show: that the copied loop and the head wrappers compute what upstream computes; that the
split clip equals torch's clip; the checkpoint, resume and evaluation paths across layouts; the per-card bookkeeping
(names, counts, flags); and that the default path is unchanged. What it cannot show: that no tensor is left on the
wrong card, that per-tensor norms of torch._foreach_norm on CUDA do not depend on which other tensors share the call,
that two CUDA cards give bit-equal results (cuBLAS / SDPA kernels, autograd's per-device threads), the per-card memory
and time figures. On real cards a tensor on the wrong card is an error, not a silent change: every op used in the
blocks, heads and loss requires its operands on one device (mixing cuda:0 and cuda:1 raises), every transfer added
here is an explicit Tensor.to to a named device, and the one tensor upstream moves itself (the attention mask,
mot.py ctx_mask=attention_mask.to(q.device)) is already on the right card. The GPU check (the amendment's part 1) is
what shows equality on two cards.
"""

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import pretrained_sizing as S
import pretrained_train as T
import proxy_wam as P
import rollout as R
import step_records
import two_card_split as TCS
from test_pretrained_sizing import TINY, fake_wan, run_launch, strip
from test_proxy_wam import fake_cache

HERE = Path(__file__).resolve().parent
BASE = "e1c3bbfcec3047de190df39b71f5e14980dff182"     # origin/main before the split option
SUITES = "suite_a,suite_b"
LENGTHS = (200, 150, 250)
VOLATILE = {"s_step", "data_wait_s", "sec", "seconds_this_process", "git_commit"}


def argv(d, out, *extra, micro=8, gb=32):
    return ["--feats", str(d), "--t5", str(d / "t5"), "--suites", SUITES, "--wan-dir", str(d / "wan"), "--keep", "0-3",
            "--hidden", "48", "--action-hidden", "16", "--heads", "2", "--head-dim", "24", "--device", "cpu",
            "--global-batch", str(gb), "--micro-batch", str(micro), "--allow-any-micro-batch", "--buffer-episodes",
            "16", "--read-threads", "2", "--assemble-threads", "1", "--epochs", "1", "--out", str(d / out), *extra]


SPLIT = ("--split-devices", "cpu,cpu", "--split-layer", "2")


def run(mod, a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = mod.main(a)
    return rc, buf.getvalue()


def model_pt(d, out):
    return torch.load(d / out / "model.pt", map_location="cpu", weights_only=False)


def same_state(a, b):
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


def expect(exc, fn, *args, contains=""):
    try:
        fn(*args)
    except exc as e:
        assert contains in str(e), (contains, str(e))
        return
    raise AssertionError(f"{fn.__name__}{args} did not raise {exc.__name__}")


def check_validation(d):
    """4. --split-devices / --split-layer are validated: option off, one device, bad index, bad device strings."""
    assert TCS.parse(None, None, 16) is None
    for devs, layer, msg in [("cuda:0", 8, "two devices"), ("cpu,cpu,cpu", 8, "two devices"), ("cpu,", 8, "two"),
                             ("cpu,cuda:0", 8, "two cuda devices"), ("mps,mps", 8, "two cuda devices"),
                             ("cuda,cuda", 8, "index"), ("cuda:0,cuda:0", 8, "same card"), (None, 8, "go together"),
                             ("cpu,cpu", None, "go together"), ("cpu,cpu", 0, "1..15"), ("cpu,cpu", 16, "1..15"),
                             ("cpu,cpu", -1, "1..15"), ("cpu,cpu", True, "1..15"), ("cpu,cpu", 1.5, "1..15")]:
        expect(ValueError, TCS.parse, devs, layer, 16, contains=msg)
    assert TCS.parse("cpu,cpu", 8, 16) == TCS.Split(8, torch.device("cpu"), torch.device("cpu"))
    assert TCS.parse(" cpu , cpu ", 1, 2).layer == 1
    expect(ValueError, TCS.parse, "cpu,cpu", 2, 2, contains="1..1")
    real = (torch.cuda.device_count, torch.cuda.get_device_properties, TCS.copy_check, S.run_process)

    def no_cuda(*a, **k):
        raise AssertionError("CUDA was touched")
    cmds = []

    def fake_run(args, mode, config, m, from_wan=False):
        cmds.append(S._child_cmd(args, mode, config, m, from_wan, "r.json"))
        return {"mode": mode, "config": config, "m": m, "outcome": "ok"}
    torch.cuda.device_count = torch.cuda.get_device_properties = no_cuda
    S.run_process = fake_run
    try:
        sp = TCS.parse("cuda:0,cuda:2", 8, 16)
        assert sp == TCS.Split(8, torch.device("cuda", 0), torch.device("cuda", 2))
        TCS.check_device("cuda", sp)
        TCS.check_device("cuda:0", sp)
        expect(ValueError, TCS.check_device, "cuda:2", sp, contains="first split device")
        expect(ValueError, TCS.check_device, "cpu", sp, contains="first split device")
        la = S.parser().parse_args(["launch", "--feats", str(d), "--wan-dir", "w", "--out", str(d / "VL"),
                                    "--state-dir", str(d / "VLs"), "--device", "cuda:0", "--keep", "0-1", "--configs",
                                    "none", "--ms", "1,2", "--split-devices", "cuda:0,cuda:1", "--split-layer", "1"])
        assert S.launch(la) == 0 and cmds
        assert all(c[-5:-1] == ["--split-devices", "cuda:0,cuda:1", "--split-layer", "1"] or
                   c[-4:] == ["--split-devices", "cuda:0,cuda:1", "--split-layer", "1"] for c in cmds), cmds
        assert json.loads((d / "VL" / "measure-none.json").read_text())["split"] == {"layer": 1,
                                                                                     "devices": ["cuda:0", "cuda:1"]}
        names = {0: "NVIDIA L40S", 1: "NVIDIA L40", 2: "NVIDIA L40S"}
        torch.cuda.device_count = lambda: 3
        torch.cuda.get_device_properties = lambda dv: type("Props", (), {"name": names[torch.device(dv).index]})()
        copies = []
        TCS.copy_check = lambda split: copies.append(split) or True
        expect(ValueError, TCS.check_cards, TCS.parse("cuda:0,cuda:1", 8, 16), contains="differ")
        expect(ValueError, TCS.check_cards, TCS.parse("cuda:0,cuda:3", 8, 16), contains="sees 3")
        assert copies == []
        TCS.check_cards(sp)
        assert copies == [sp]
    finally:
        torch.cuda.device_count, torch.cuda.get_device_properties, TCS.copy_check, S.run_process = real
    for extra, msg in [(("--split-layer", "2"), "go together"), (("--split-devices", "cpu,cpu"), "go together"),
                       (("--split-devices", "cpu,cpu", "--split-layer", "4"), "1..3"),
                       (("--split-devices", "cpu", "--split-layer", "2"), "two devices")]:
        expect(SystemExit, run, T, argv(d, "V", *extra), contains=msg)
    largs = ["launch", "--feats", str(d), "--wan-dir", "w", "--out", str(d / "VS"), "--state-dir", str(d / "VSs"),
             "--device", "cpu", "--keep", "0-1"]
    expect(SystemExit, S.main, largs + ["--split-devices", "cpu,cpu", "--split-layer", "2"], contains="1..1")
    expect(SystemExit, S.main, largs + ["--split-layer", "1"], contains="go together")
    assert not (d / "VS").exists()
    print("4 ok: split arguments validated (option off -> None; one device, three, mixed types, no index, same card, "
          "card not visible and differing card names (checked where the cards are used, not in the launcher's parent, "
          "which runs with every CUDA call made to raise), bad layer index 0 / n / -1 / bool / 1.5, one flag without the "
          "other, --device not the first card); the trainer and the sizing launcher refuse them before any work")


def tiny(data, layers=4):
    return S.build(data.in_dim, "cpu", layers, TINY, seed=0)


def steer_to_clip(m):
    """Larger head weights (both experts, the same in every arm) so the first steps' gradient norm is above 1 and the
    clip is active."""
    with torch.no_grad():
        m.video_expert.head.head.weight.mul_(40)
        m.action_expert.head.weight.mul_(40)


def check_placement(data, hb):
    """2. Placement: apply() puts layer pairs 2-3 and both heads on the second device, everything else on the first;
    the block counters see every block and head once per forward, on plan; parameter counts per card add up."""
    m = tiny(data)
    total = sum(p.numel() for p in m.parameters())
    TCS.apply(m, TCS.parse("cpu,cpu", 2, 4))
    second = TCS.second_device_names(m)
    assert second and all(n.startswith(("video_expert.blocks.2.", "video_expert.blocks.3.", "action_expert.blocks.2.",
                                        "action_expert.blocks.3.", "video_expert.head.", "action_expert.head."))
                          for n in second)
    assert any(n.startswith("video_expert.head.") for n in second) and any(n.startswith("action_expert.head.")
                                                                         for n in second)
    assert not any(n.startswith(("video_expert.patch_embedding", "video_expert.text_embedding",
                                 "video_expert.time_embedding", "action_expert.action_encoder", "proprio_encoder"))
                   for n in second)
    pc = TCS.params_per_card(m)
    assert sum(pc["params_per_card"]) == total and pc["tensors_off_plan"] == 0 and min(pc["params_per_card"]) > 0
    expect(ValueError, TCS.apply, m, TCS.parse("cpu,cpu", 2, 4), contains="already split")
    probe = TCS.PlacementProbe(m)
    draws = T.draw_step(m, 0, 0, 32, T.lat_shape_of(data))
    T.forward_backward(m, hb, data, draws, 8, "cpu")
    rep = probe.report(4)
    assert rep["all_once_per_forward_on_plan"], rep
    assert len(rep["modules"]) == 2 * 4 + 2 and all(e["calls"] == 4 for e in rep["modules"].values())
    T.forward_backward(m, hb, data, draws, 8, "cpu")
    assert all(e["calls"] == 4 for e in rep["modules"].values()), "hooks not removed"
    probe = TCS.PlacementProbe(m)
    T.forward_backward(m, hb, data, draws, 8, "cpu")
    bad = probe.report(5)
    assert not bad["all_once_per_forward_on_plan"] and len(bad["off"]) == 10
    m2 = tiny(data)
    m2.mot.compile_training_layers = True
    expect(ValueError, TCS.apply, m2, TCS.parse("cpu,cpu", 2, 4), contains="compile_training_layers")
    print(f"2 ok: placement: layer pairs 2-3 and both heads on the second device, embeddings and pairs 0-1 on the first "
          f"(params per card {pc['params_per_card']}); the block counter sees each of the 10 modules 4 times in a "
          f"4-micro-batch step, on plan, and flags a wrong count")


def check_equality(data, hb):
    """3. Split against unsplit, same inputs and draws: the loss and every gradient after an accumulated backward
    (4 micro-batches), then 3 optimizer steps with the clip active (losses, pre-clip norms, every parameter). Exact.
    Repeated with every boundary transfer a real copy."""
    def arm(split, force=False):
        m = tiny(data)
        steer_to_clip(m)
        m.train()
        if split:
            TCS.apply(m, TCS.parse("cpu,cpu", 2, 4))
        opt = S.make_opt(m)
        orig = TCS._move
        if force:
            TCS._move = lambda x, dv: x.to(dv, copy=True)
        try:
            draws = T.draw_step(m, 0, 0, 32, T.lat_shape_of(data))
            loss, parts = T.forward_backward(m, hb, data, draws, 8, "cpu")
            grads = [p.grad.clone() for p in m.parameters()]
            steps = []
            for s in range(3):
                d_ = T.draw_step(m, 0, s, 32, T.lat_shape_of(data))
                steps.append(T.optimizer_step(m, opt, hb, data, d_, 8, "cpu", 1e-3))
        finally:
            TCS._move = orig
        return (loss, parts), grads, steps, [p.detach().clone() for p in m.parameters()]

    ref = arm(False)
    assert ref[2][0][2] > 1.0, f"clip not active: grad norm {ref[2][0][2]}"
    for name, got in (("split", arm(True)), ("split, real copies", arm(True, True))):
        assert got[0] == ref[0], (name, got[0], ref[0])
        assert all(torch.equal(a, b) for a, b in zip(got[1], ref[1])), name
        assert got[2] == ref[2], (name, got[2], ref[2])
        assert all(torch.equal(a, b) for a, b in zip(got[3], ref[3])), name
    m = tiny(data)
    steer_to_clip(m)
    m2 = tiny(data)
    steer_to_clip(m2)
    for mm in (m, m2):
        T.forward_backward(mm, hb, data, T.draw_step(mm, 0, 0, 32, T.lat_shape_of(data)), 8, "cpu")
    n1 = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    n2 = TCS.clip_grad_norm_(m2, 1.0)
    assert torch.equal(n1, n2) and float(n1) > 1.0
    assert all(torch.equal(a.grad, b.grad) for a, b in zip(m.parameters(), m2.parameters()))
    mps = "not available"
    if torch.backends.mps.is_available():
        m3 = tiny(data)
        TCS.apply(m3, TCS.Split(2, torch.device("cpu"), torch.device("mps")))
        try:
            T.forward_backward(m3, hb, data, T.draw_step(m3, 0, 0, 32, T.lat_shape_of(data)), 8, "cpu")
            mps = "ran"
        except (TypeError, RuntimeError) as e:
            mps = f"{type(e).__name__}: {str(e)[:120]}"
    print(f"3 ok: split = unsplit exactly: loss, all {len(ref[1])} gradients after 4 accumulated micro-batches, 3 "
          f"optimizer steps with the clip active (pre-clip norms {[round(s[2], 3) for s in ref[2]]}), every parameter; "
          f"the same with real copies at the boundary; split clip = torch's clip (norm and scaled gradients); "
          f"cpu + mps: {mps}")


def check_layouts(d):
    """5. Training across layouts (pretrained_train.main): a split run equals the unsplit run; split-saved resumes
    unsplit and unsplit-saved resumes split, both to the parameters of the uninterrupted run; model.pt of a split run
    loads through rollout.Policy.load; checkpoints have the same keys and shapes; config and step records say split only
    when it is on; the first-batch report, overfit mode, the non-finite stop and the watchdog work in split mode."""
    rc, logA = run(T, argv(d, "A", "--max-steps", "4", "--ckpt-every", "2", "--first-batch-report"))
    assert rc == 0
    rc, logD = run(T, argv(d, "D", "--max-steps", "4", "--ckpt-every", "2", "--first-batch-report", *SPLIT))
    assert rc == 0 and "[split] layer pairs 2-3 and both heads on cpu" in logD and "params_per_card" in logD, logD
    A, D = model_pt(d, "A"), model_pt(d, "D")
    assert same_state(A["model"], D["model"])
    hA = [json.loads(x) for x in (d / "A" / "history.jsonl").read_text().splitlines()]
    hD = [json.loads(x) for x in (d / "D" / "history.jsonl").read_text().splitlines()]
    strip_ = lambda h: {k: v for k, v in h.items() if k not in VOLATILE and k != "peak_reserved_bytes_by_device"}
    assert [strip_(h) for h in hA] == [strip_(h) for h in hD]
    assert all("peak_reserved_bytes_by_device" not in h for h in hA)
    assert all(h["peak_reserved_bytes_by_device"] == [None, None] for h in hD)
    assert '"peak_reserved_bytes_by_device": [null, null]' in logD
    fa = json.loads((d / "A" / "first-batch.json").read_text())
    fdd = json.loads((d / "D" / "first-batch.json").read_text())
    assert fa["loss_at_start"] == fdd["loss_at_start"]
    cA, cD = json.loads((d / "A" / "config.json").read_text()), json.loads((d / "D" / "config.json").read_text())
    assert "split_devices" not in cA and "split_layer" not in cA
    assert cD["split_devices"] == "cpu,cpu" and cD["split_layer"] == 2
    assert {k: v for k, v in cD.items() if k not in ("split_devices", "split_layer", "out")} == \
        {k: v for k, v in cA.items() if k != "out"}
    kA = torch.load(d / "A" / "ckpt.pt", map_location="cpu", weights_only=False)
    kD = torch.load(d / "D" / "ckpt.pt", map_location="cpu", weights_only=False)
    assert sorted(kA) == sorted(kD) and kA["run_identity"] == kD["run_identity"]
    assert same_state(kA["model"], kD["model"])
    assert kA["opt"]["param_groups"] == kD["opt"]["param_groups"]
    assert all(set(kA["opt"]["state"][i]) == set(kD["opt"]["state"][i])
               and all(torch.equal(kA["opt"]["state"][i][k], kD["opt"]["state"][i][k]) for k in kA["opt"]["state"][i])
               for i in kA["opt"]["state"])
    print("5a ok: split training = unsplit training (model.pt, every step record, first-batch report, ckpt.pt "
          "model and both AdamW moments, exact); config and step records carry the split only when it is on")

    rc, _ = run(T, argv(d, "B", "--max-steps", "4", "--ckpt-every", "2", "--stop-after", "2", *SPLIT))
    assert rc == 3
    rc, logB = run(T, argv(d, "B", "--max-steps", "4", "--ckpt-every", "2"))
    assert rc == 0 and "resuming" in logB and "[split]" not in logB and "split layout" not in logB
    assert [x for x in logB.splitlines() if "resuming from" in x][0].endswith("at step 2"), logB
    rc, _ = run(T, argv(d, "C", "--max-steps", "4", "--ckpt-every", "2", "--stop-after", "2"))
    assert rc == 3
    rc, logC = run(T, argv(d, "C", "--max-steps", "4", "--ckpt-every", "2", *SPLIT))
    assert rc == 0 and "[split] layer pairs 2-3 and both heads on cpu" in logC
    assert [x for x in logC.splitlines() if "resuming from" in x][0].endswith(
        "at step 2 on the split layout cpu,cpu at layer 2"), logC
    assert same_state(model_pt(d, "B")["model"], A["model"]) and same_state(model_pt(d, "C")["model"], A["model"])
    orig = R.Featurizer
    R.Featurizer = lambda *a, **k: None
    try:
        pol = R.Policy.load(d / "D", d / "t5", None, "cpu")
    finally:
        R.Featurizer = orig
    assert same_state(pol.model.state_dict(), D["model"]) and TCS.split_of(pol.model) is None
    print("5b ok: split-saved ckpt.pt resumes unsplit and unsplit-saved resumes split, each to the uninterrupted run's "
          "parameters exactly; a split resume logs its step and layout, a one-card resume logs the line as before; a "
          "split run's model.pt loads through rollout.Policy.load on one device")

    rc, _ = run(T, argv(d, "O1", "--overfit-steps", "3"))
    rc2, _ = run(T, argv(d, "O2", "--overfit-steps", "3", *SPLIT))
    o1, o2 = (json.loads((d / o / "overfit.json").read_text()) for o in ("O1", "O2"))
    assert rc == rc2 == 0 and [h["loss"] for h in o1["history"]] == [h["loss"] for h in o2["history"]]
    porig = P.training_loss
    P.training_loss = lambda *a, **k: (lambda l, p: (l * float("nan"), p))(*porig(*a, **k))
    try:
        rcN, logN = run(T, argv(d, "N", "--max-steps", "2", "--ckpt-every", "1", *SPLIT))
    finally:
        P.training_loss = porig
    assert rcN == 2 and "STOP" in logN and not (d / "N" / "ckpt.pt").exists()
    import time
    codes, slow, orig_step = [], [], T.optimizer_step

    def slow_step(*a, **k):
        slow.append(1)
        if len(slow) == 2:
            time.sleep(1.5)
        return orig_step(*a, **k)
    orig_exit, T._watchdog_exit = T._watchdog_exit, codes.append
    T.optimizer_step = slow_step
    try:
        rcW, logW = run(T, argv(d, "W", "--max-steps", "3", "--ckpt-every", "2", "--step-watchdog-s", "0.6", *SPLIT))
    finally:
        T.optimizer_step, T._watchdog_exit = orig_step, orig_exit
    assert rcW == 0 and codes == [T.WATCHDOG_EXIT] and "[watchdog] fired in the training steps phase" in logW
    print("5c ok: split mode keeps overfit mode (same losses as unsplit), the non-finite stop (exit 2, no checkpoint) "
          "and the step watchdog (fires on a slow step)")


def check_cuda_rng():
    """5d. A checkpoint from a pod with more visible cards resumes on fewer: only the visible cards' RNG states are set
    (the same call as before when the counts match)."""
    got = []
    real = (torch.cuda.device_count, torch.cuda.set_rng_state_all)
    torch.cuda.device_count = lambda: 1
    torch.cuda.set_rng_state_all = lambda states: got.append(list(states))
    try:
        T._set_cuda_rng([torch.zeros(2), torch.ones(2)])
        torch.cuda.device_count = lambda: 2
        T._set_cuda_rng([torch.zeros(2), torch.ones(2)])
    finally:
        torch.cuda.device_count, torch.cuda.set_rng_state_all = real
    assert len(got[0]) == 1 and len(got[1]) == 2 and torch.equal(got[1][1], torch.ones(2))
    print("5d ok: CUDA RNG states of a two-card checkpoint set only for the cards a one-card pod sees")


def _base_module(name, fname):
    top = Path(subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "--show-toplevel"], text=True).strip())
    rel = (HERE / fname).relative_to(top)
    src = subprocess.check_output(["git", "-C", str(HERE), "show", f"{BASE}:{rel.as_posix()}"], text=True)
    assert "split_devices" not in src
    path = Path(tempfile.mkdtemp()) / fname
    path.write_text(src)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path


def _base_dir():
    """pretrained_train.py and pretrained_sizing.py as they were at BASE, in a temporary folder."""
    top = Path(subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "--show-toplevel"], text=True).strip())
    folder = Path(tempfile.mkdtemp()).resolve()
    for fname in ("pretrained_train.py", "pretrained_sizing.py"):
        rel = (HERE / fname).relative_to(top)
        src = subprocess.check_output(["git", "-C", str(HERE), "show", f"{BASE}:{rel.as_posix()}"], text=True)
        assert "split_devices" not in src and "two_card_split" not in src
        (folder / fname).write_text(src)
    return folder


DRIVER = ("import sys, pretrained_train as T, pretrained_sizing as S; "
          "assert T.__file__.startswith(sys.argv[1]) and S.__file__.startswith(sys.argv[1]), (T.__file__, S.__file__); "
          "sys.exit(T.main(sys.argv[2:]))")


def check_off_unchanged(d, feats, wan):
    """1. Option off = the files before it (BASE), each side run as its own process with its own files (base
    pretrained_train.py with base pretrained_sizing.py, new with new; the modules this change does not touch come from
    src): pretrained_train writes the same config, load, first-batch and train JSON, history, model.pt and ckpt.pt
    (equal apart from times); the pretrained_sizing launcher writes the same files (sweep, optimizer steps, long run with
    checkpoint, extras) apart from times, process ids and the output folders' names, and the same child command
    lines."""
    base = _base_dir()
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONPATH": str(HERE)}
    for folder, out in ((base, "OLD"), (HERE, "NEW")):
        r = subprocess.run([sys.executable, "-c", DRIVER, str(folder),
                            *argv(d, out, "--max-steps", "3", "--ckpt-every", "2", "--first-batch-report")],
                           cwd=folder, env=env, capture_output=True, text=True)
        assert r.returncode == 0, (out, r.stdout[-2000:] + r.stderr[-2000:])
    for f in ("config.json", "load.json", "first-batch.json"):
        a, b = (json.loads((d / o / f).read_text()) for o in ("OLD", "NEW"))
        a.pop("out", None), b.pop("out", None)
        assert a == b, (f, _first_diff(a, b))
    ta, tb = (json.loads((d / o / "train.json").read_text()) for o in ("OLD", "NEW"))
    rm = lambda x: {k: v for k, v in x.items() if k not in VOLATILE}
    assert [rm(h) for h in ta["history"]] == [rm(h) for h in tb["history"]] and ta["n_params"] == tb["n_params"]
    assert set(ta) == set(tb)
    assert same_state(model_pt(d, "OLD")["model"], model_pt(d, "NEW")["model"])
    assert same_state(torch.load(d / "OLD" / "ckpt.pt", weights_only=False)["model"],
                      torch.load(d / "NEW" / "ckpt.pt", weights_only=False)["model"])
    spec = importlib.util.spec_from_file_location("pretrained_sizing_base2", base / "pretrained_sizing.py")
    SO = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(SO)
    la = ["launch", "--feats", str(feats), "--wan-dir", "w", "--out", "o", "--state-dir", "s", "--device", "cpu",
          "--keep", "0-1", "--hidden", "48", "--action-hidden", "16", "--heads", "2", "--head-dim", "24",
          "--global-batch", "4", "--sanity-batch", "4", "--long-steps", "2", "--ckpt-dir", "c"]
    a_old, a_new = SO.parser().parse_args(la), S.parser().parse_args(la)
    for mode, m, fw in (("sweep", 1, True), ("optstep", 2, False), ("longrun", 2, False)):
        c_old, c_new = SO._child_cmd(a_old, mode, "dinov3", m, fw, "r"), S._child_cmd(a_new, mode, "dinov3", m, fw, "r")
        assert c_old[2:] == c_new[2:], (c_old, c_new)
    res, n_chars = {}, 0
    for tag, script in (("old", base / "pretrained_sizing.py"), ("new", HERE / "pretrained_sizing.py")):
        o = d / f"sz-{tag}"
        r = run_launch(feats, wan, o, d / f"sz-state-{tag}", configs="dinov3", script=script, env=env,
                       extra=["--optstep-every-ok", "--optstep-min-m", "1", "--long-steps", "2", "--ckpt-dir",
                              str(d / f"sz-ck-{tag}"), "--report-extras"])
        assert r.returncode == 0, (tag, r.stdout[-2000:] + r.stderr[-2000:])
        res[tag] = {}
        for p in sorted(o.rglob("*.json")):
            text = p.read_text()
            for sub in (f"sz-state-{tag}", f"sz-ck-{tag}", f"sz-{tag}"):
                text = text.replace(str(d / sub), f"<{sub.replace('-' + tag, '')}>")
            res[tag][p.relative_to(o).as_posix()] = json.loads(text)
    assert sorted(res["old"]) == sorted(res["new"])
    for name in res["old"]:
        a, b = _drop_times(strip(res["old"][name])), _drop_times(strip(res["new"][name]))
        assert a == b, (name, _first_diff(a, b))
        n_chars += len(json.dumps(b))
    print(f"1 ok: option off = the files at {BASE[:7]}, each side its own process with its own files: pretrained_train "
          f"(config, load, first-batch, train JSON, history, model.pt, ckpt.pt) and the sizing launcher "
          f"({len(res['new'])} JSON files incl. the long run, checkpoint report and extras, {n_chars} characters "
          f"compared; child command lines) equal apart from times, process ids and folder names")


def _first_diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                return f"{path}/{k}: only in {'b' if k not in a else 'a'}"
            r = _first_diff(a[k], b[k], f"{path}/{k}")
            if r:
                return r
        return None
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            r = _first_diff(x, y, f"{path}[{i}]")
            if r:
                return r
        return None
    return None if a == b else f"{path}: {str(a)[:200]} != {str(b)[:200]}"


TIME_KEYS = {"host_assembly_s_per_step", "ckpt_write_s", "model_write_s", "disk_free_before_bytes"}


def _drop_times(x):
    """Drops the timing keys test_pretrained_sizing.VOLATILE does not cover (the long run's host assembly seconds, the
    checkpoint report's write seconds) and the free disk space before the write; nothing else."""
    if isinstance(x, dict):
        return {k: _drop_times(v) for k, v in x.items() if k not in TIME_KEYS}
    if isinstance(x, list):
        return [_drop_times(v) for v in x]
    return x


def check_sizing_split(d, feats, wan):
    """6. The sizing launcher in split mode: per-card fields and the placement report in its rows, the same losses as
    one card, and --record-dir records (both layouts) that step_records.compare finds equal in everything."""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONPATH": str(HERE)}
    res = {}
    for tag, extra in (("one", []), ("split", ["--split-devices", "cpu,cpu", "--split-layer", "1"])):
        o = d / f"ss-{tag}"
        r = run_launch(feats, wan, o, d / f"ss-state-{tag}", configs="dinov3", env=env,
                       extra=["--optstep-every-ok", "--optstep-min-m", "1", "--long-steps", "2", "--record-dir",
                              str(d / f"rec-{tag}")] + extra)
        assert r.returncode == 0, (tag, r.stdout[-3000:] + r.stderr[-3000:])
        res[tag] = json.loads((o / "measure-dinov3.json").read_text())
    one, sp = res["one"], res["split"]
    assert "split" not in one and sp["split"] == {"layer": 1, "devices": ["cpu", "cpu"]}
    assert sp["fit_per_card"] == {"note": "no CUDA memory figures per card"} and "fit_per_card" not in one
    assert [r["first_step_loss"] for r in one["rows"]] == [r["first_step_loss"] for r in sp["rows"]]
    assert [o["losses"] for o in one["optimizer_steps"]] == [o["losses"] for o in sp["optimizer_steps"]]
    assert one["long_run"]["losses"] == sp["long_run"]["losses"]
    for r in sp["rows"]:
        assert r["peak_reserved_bytes_by_device"] == [None, None] and r["split_cards"] == [{"device": "cpu"}] * 2
    for o in sp["optimizer_steps"] + [sp["long_run"]]:
        assert o["placement"]["all_once_per_forward_on_plan"] and o["placement"]["forwards"] == o["accumulation"]
        assert o["tensors_off_plan"] == 0 and len(o["params_per_card"]) == 2
    for o in one["optimizer_steps"] + one["rows"] + [one["long_run"]]:
        assert not any(k.endswith("_by_device") or k in ("placement", "params_per_card", "split_cards") for k in o)
    m = sp["long_run"]["m"]
    ra, rb = d / "rec-one" / f"dinov3-longrun-m{m}", d / "rec-split" / f"dinov3-longrun-m{m}"
    c = step_records.compare(rb, ra)
    assert c["start_params_equal"] and all(c["batch_hashes_equal"]) and all(c["draw_hashes_equal"])
    assert c["steps_compared"] == 3 and c["max_abs_diff"]["loss"] == 0 and c["max_abs_diff"]["grad_norm_pre_clip"] == 0
    assert all(v == 0 for v in c["max_abs_diff"]["parts"].values())
    assert all(v == 0 for v in c["grads"]["rel_l2"].values()) and all(v == 0 for v in c["update"]["rel_l2"].values())
    assert step_records.load(rb)["meta"]["layout"] == "split" and step_records.load(ra)["meta"]["layout"] == "one card"
    print(f"6 ok: sizing launcher in split mode (sweep, optimizer steps, long run): same losses as one card, per-card "
          f"fields and a placement report on plan in every global-batch row, none of them in one-card rows; "
          f"--record-dir records of both layouts equal in loss, parts, pre-clip norm, start/batch/draw hashes and all "
          f"{len(c['grads']['rel_l2'])} gradient and update tensors")


def check_fit_per_card():
    """6b. fit_per_card on made-up CUDA rows: each card against 0.9 x its own total."""
    cards = [{"device": "cuda:0", "total_memory_bytes": 1000}, {"device": "cuda:1", "total_memory_bytes": 2000}]
    rows = [{"m": 1, "outcome": "ok", "split_cards": cards, "peak_reserved_bytes_by_device": [500, 1500],
             "full_step_peak_reserved_bytes_by_device": [600, 1700]},
            {"m": 2, "outcome": "ok", "split_cards": cards, "peak_reserved_bytes_by_device": [880, 1800],
             "full_step_peak_reserved_bytes_by_device": [890, 1790]},
            {"m": 4, "outcome": "ok", "split_cards": cards, "peak_reserved_bytes_by_device": [800, 1700],
             "full_step_peak_reserved_bytes_by_device": [800, 1700]}]
    opt = [{"m": 1, "outcome": "ok", "peak_reserved_bytes_by_device": [650, 1795]}, {"m": 4, "outcome": "oom"}]
    f = S.fit_per_card(rows, opt)
    assert f["by_m"][1]["peak_reserved_bytes"] == [650, 1795] and f["by_m"][1]["fits"]
    assert f["by_m"][2]["above_line"] == [False, False] and f["by_m"][2]["fits"]
    assert f["by_m"][4]["global_batch_oom"] and not f["by_m"][4]["fits"]
    rows[1]["peak_reserved_bytes_by_device"] = [901, 1000]
    assert S.fit_per_card(rows, opt)["by_m"][2]["above_line"] == [True, False]
    assert S.fit_per_card(rows, opt)["largest_m_that_fits"] == 1
    print("6b ok: per-card fit: each card's largest peak against 0.9 x its own total; an oom at global batch fails the m")


def check_direct_longrun(d, feats, wan):
    """7. The part 1 path: ONE state file made once (a sweep process from Wan), then recorded long runs started directly
    against it (no launcher), twice on one card and once split: equal start hashes, records equal by the section 3
    verdict (all differences zero); the timed statistics leave out the warm-up step that holds the gradient write; a
    missing state file stops the process before anything is recorded."""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONPATH": str(HERE)}
    common = ["--feats", str(feats), "--wan-dir", str(wan), "--keep", "0-1", "--hidden", "48", "--action-hidden", "16",
              "--heads", "2", "--head-dim", "24", "--global-batch", "4", "--sanity-batch", "4", "--device", "cpu",
              "--config", "dinov3", "--out", str(d / "DL"), "--state-dir", str(d / "DL-state")]
    sweep = [sys.executable, str(HERE / "pretrained_sizing.py"), "sweep", "--m", "1", "--from-wan", "--row-file",
             str(d / "DL" / "rows" / "state.json"), *common]
    r = subprocess.run(sweep, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    state = d / "DL-state" / "state-dinov3.pt"
    before = state.read_bytes()
    rows = {}
    for name, extra in (("A1", []), ("A2", []), ("S1", ["--split-devices", "cpu,cpu", "--split-layer", "1"])):
        cmd = [sys.executable, str(HERE / "pretrained_sizing.py"), "longrun", "--m", "2", "--long-steps", "4",
               "--record-dir", str(d / "DLrec" / name), "--row-file", str(d / "DL" / "rows" / f"{name}.json"),
               *common, *extra]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        assert r.returncode == 0, (name, r.stdout[-2000:] + r.stderr[-2000:])
        rows[name] = json.loads((d / "DL" / "rows" / f"{name}.json").read_text())
        assert rows[name]["outcome"] == "ok", rows[name]
        assert len(rows[name]["sec_per_opt_step"]["timed"]) == 4 and len(rows[name]["sec_per_opt_step"]["warmup"]) == 1
    assert state.read_bytes() == before
    assert S.OPT_WARMUP >= 1
    recs = {n: d / "DLrec" / n / "dinov3-longrun-m2" for n in rows}
    metas = {n: step_records.load(p)["meta"] for n, p in recs.items()}
    assert len({m["start_params_sha256"] for m in metas.values()}) == 1
    assert all(m["state_file"] == str(state) for m in metas.values())
    assert [len(step_records.load(p)["steps"]) for p in recs.values()] == [5, 5, 5]
    v = step_records.verdict([recs["A1"], recs["A2"]], [recs["S1"]])
    assert v["pass"] and v["quantities"]["hashes"] == {"start": True, "batch": True, "draws": True, "pass": True}
    assert all(max(q["D_by_step"]) == 0 for k, q in v["quantities"].items() if "D_by_step" in q)
    assert all(t["D"] == 0 for k in ("grads", "update") for t in v["quantities"][k]["per_tensor"].values())
    assert rows["S1"]["placement"]["all_once_per_forward_on_plan"] and "placement" not in rows["A1"]
    cmd = [sys.executable, str(HERE / "pretrained_sizing.py"), "longrun", "--m", "2", "--long-steps", "4",
           "--record-dir", str(d / "DLrec" / "none"), "--row-file", str(d / "DL" / "rows" / "missing.json"),
           *[x if x != str(d / "DL-state") else str(d / "no-state") for x in common]]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    row = json.loads((d / "DL" / "rows" / "missing.json").read_text())
    assert r.returncode == 4 and row["outcome"] == "error" and row["error_type"] == "FileNotFoundError", row
    assert not (d / "DLrec" / "none").exists()
    print("7 ok: one state file made once, three recorded long runs started directly against it (two one-card, one "
          "split): the same start hash, the state file unchanged, the section 3 verdict passes with every difference "
          "zero (5 steps, all gradient and update tensors); 4 timed steps, the warm-up step (gradient write) left out; "
          "a missing state file is an error row and no record folder")


def check_copy_check(d):
    """8. The card-to-card copy check: passes on cpu,cpu (no-op copies); a corrupted copy stops with a clear error; the
    trainer runs it in split mode before any work, and the sizing child processes run it (the launcher's parent does
    not)."""
    sp = TCS.parse("cpu,cpu", 2, 4)
    assert TCS.copy_check(sp) is True
    orig = TCS._move
    TCS._move = lambda x, dv: x.to(dv).clone().index_fill_(0, torch.tensor([7]), 1.0)
    try:
        expect(RuntimeError, TCS.copy_check, sp, contains="copy check failed")
    finally:
        TCS._move = orig
    real = TCS.copy_check
    calls = []

    def fail(split):
        calls.append(split)
        raise RuntimeError("card-to-card copy check failed: test")
    TCS.copy_check = fail
    try:
        expect(RuntimeError, run, T, argv(d, "CC", *SPLIT), contains="copy check failed")
        assert len(calls) == 1 and not (d / "CC" / "config.json").exists()
        rc, _ = run(T, argv(d, "CC1", "--max-steps", "1"))
        assert rc == 0 and len(calls) == 1
        a = S.parser().parse_args(["sweep", "--feats", "f", "--wan-dir", "w", "--out", "o", "--state-dir", "s",
                                   "--device", "cpu", "--keep", "0-3", *SPLIT])
        expect(RuntimeError, S.split_of_args, a, contains="copy check failed")
        assert len(calls) == 2 and S.split_of_args(a, cards=False) == sp and len(calls) == 2
    finally:
        TCS.copy_check = real
    print("8 ok: copy check passes on cpu,cpu and stops a corrupted copy with a clear error; the trainer runs it once "
          "in split mode before any work (not in one-card mode); the sizing children run it, the launcher's parent "
          "does not")


def check_recheck_commands(d):
    """9. The re-check's comparisons (step_records bitequal, hard, p3) on the real tiny records of check 7 (two
    one-card runs and one split run from one state file) through the command line: on a CPU the split equals one card,
    so the gate and P2 find every recorded quantity bit-equal, the hard items pass and P3 lists nothing; the trainer in
    split mode with --attn-probe gives the same weights as without it and names the layout in its probe file."""
    rec = {n: str(d / "DLrec" / n / "dinov3-longrun-m2") for n in ("A1", "A2", "S1")}
    outs = {}
    for name, a in (("gate", ["bitequal", rec["A1"], rec["A2"]]), ("p2", ["bitequal", rec["S1"], rec["A1"],
                                                                         "--floors-against", rec["A1"]]),
                    ("p1", ["hard", rec["A1"], rec["A2"], rec["S1"]]),
                    ("p3", ["p3", "--reference", rec["A1"], "--split", rec["S1"]])):
        out = d / f"rc-{name}.json"
        r = subprocess.run([sys.executable, str(HERE / "step_records.py"), *a, "--out", str(out)], capture_output=True,
                           text=True, cwd=HERE)
        assert r.returncode == 0, (name, r.stderr[-2000:])
        outs[name] = json.loads(out.read_text())
        assert outs[name]["pass"] is True, (name, r.stderr)
    assert outs["gate"]["differs"] == [] and outs["gate"]["n_compared"]["grads"] == len(
        step_records.load(rec["A1"])["grads"]["index"])
    assert outs["p2"]["against_p3_floors"]["scalars"] == [] and outs["p2"]["against_p3_floors"]["tensors"] == []
    run3 = outs["p3"]["runs"][rec["S1"]]
    assert run3["n_not_bit_equal"] == {"scalars": 0, "grads": 0, "update": 0} and run3["steps_compared"] == 5
    assert set(run3["section5_groups"]) == set(step_records.P3_GROUPS)
    assert outs["p1"]["steps_compared"] == 5 and outs["p1"]["failing"] == []
    rc1, _ = run(T, argv(d, "RPN", "--max-steps", "2", *SPLIT))
    rc2, _ = run(T, argv(d, "RPP", "--max-steps", "2", "--attn-probe", *SPLIT))
    assert rc1 == rc2 == 0 and same_state(model_pt(d, "RPN")["model"], model_pt(d, "RPP")["model"])
    ab = json.loads((d / "RPP" / "attention-backend-step0.json").read_text())
    assert ab["split"] and ab["sdpa_calls"] > 0 and not (d / "RPN" / "attention-backend-step0.json").exists()
    print("9 ok: step_records bitequal (gate and P2 with P3's floors), hard (P1) and p3 on real tiny records through "
          "the command line: one card twice and the split are bit-equal in every recorded quantity, P3 lists nothing; "
          "the split trainer with --attn-probe gives the same weights as without it")


def main():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        fake_cache(d, SUITES.split(","), [], np.random.default_rng(0), n_eps=3, lengths=LENGTHS)
        fake_wan(d / "wan", n_blocks=4)
        feats = d / "feats-sz"
        fake_cache(feats, ["libero_spatial", "libero_10"], ["dinov3"], np.random.default_rng(1), n_eps=2)
        wan2 = d / "wan-sz"
        fake_wan(wan2)
        data = P.Data(d, SUITES.split(","), [], d / "t5")
        data.context_dev = data.context
        plan = P.make_plan([n for _, _, n, _ in data.episodes], 1, 32, 16, 0)
        hb = data.assemble(plan[0], {k: {P.VAE: data.load_file(k, P.VAE)} for k in
                                     {data.episodes[ei][:2] for ei in np.unique(plan[0][:, 0])}})
        check_off_unchanged(d, feats, wan2)
        check_placement(data, hb)
        check_equality(data, hb)
        check_validation(d)
        check_layouts(d)
        check_cuda_rng()
        check_sizing_split(d, feats, wan2)
        check_fit_per_card()
        check_direct_longrun(d, feats, wan2)
        check_recheck_commands(d)
        check_copy_check(d)
    print("all checks passed")


if __name__ == "__main__":
    main()

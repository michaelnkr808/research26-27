"""Mac tests of future_quality.py (Part B) on synthetic numbers, a synthetic cache and fake checkpoints.

What is real here: future_quality.py's statistics, reading rule, cases, done-check (viii) arithmetic and its run() path
(clip draw, noise, arm I loop, imagination sums, mask and clip checks, result file, exit codes). What is not: the model.
Fast-WAM is not installed on the Mac, so its modules are replaced by empty stand-ins before proxy_wam is imported, and
the model is the imagined-future test's FakeModel (a small deterministic module with FastWAMJoint's inference
interface), as that test does. The done checks (vii) and (viii) on the real checkpoints run in the Part B Job.
Run (Mac): /opt/homebrew/bin/python3.11 test_future_quality.py   (from this folder)
"""

import contextlib
import io
import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src"
DIAG = HERE.parents[0] / "2026-11-15-pretrained-start-pairings" / "diagnosis"
for p in (HERE, DIAG, SRC):
    sys.path.insert(0, str(p))


def _stub_fastwam():
    try:
        import fastwam  # noqa: F401
        return
    except ImportError:
        pass
    mods = {"fastwam": None, "fastwam.models": None, "fastwam.models.wan22": None,
            "fastwam.models.wan22.action_dit": "ActionDiT", "fastwam.models.wan22.fastwam_joint": "FastWAMJoint",
            "fastwam.models.wan22.fastwam": "FastWAM", "fastwam.models.wan22.mot": "MoT",
            "fastwam.models.wan22.wan_video_dit": "WanVideoDiT"}
    for name, cls in mods.items():
        m = types.ModuleType(name)
        if cls:
            setattr(m, cls, type(cls, (), {}))
        sys.modules[name] = m


_stub_fastwam()
import torch  # noqa: E402

import proxy_wam as PW  # noqa: E402
import imagined_future_test as IFT  # noqa: E402
import test_imagined_future_test as TT  # noqa: E402
import future_quality as FQ  # noqa: E402


# ---------------------------------------------------------------------------
# reading rule (pure)
# ---------------------------------------------------------------------------

def test_zones_and_edges():
    assert FQ.seed_zone(1.10) == FQ.WORSE and FQ.seed_zone(1.0999) == FQ.UNCLEAR and FQ.seed_zone(1.05) == FQ.SAME
    assert FQ.pooled_zone(1.10, 1.0001) == FQ.WORSE and FQ.pooled_zone(1.10, 1.0) == FQ.UNCLEAR
    assert FQ.pooled_zone(1.05, 0.9) == FQ.SAME and FQ.pooled_zone(1.07, 0.9) == FQ.UNCLEAR
    assert FQ.final_zone(1.04, 0.95, 1.07, 1.02) == FQ.UNCLEAR          # the PLAN's example
    assert FQ.final_zone(1.04, 0.95, 1.03, 1.02) == FQ.SAME
    assert FQ.final_zone(1.2, 1.1, 1.15, 1.08) == FQ.UNCLEAR            # seed disagreement overrides "worse"
    assert FQ.final_zone(1.2, 1.1, 1.15, 1.12) == FQ.WORSE
    J = {"final": FQ.WORSE, "x": 0.10}
    blk = lambda r, rA, rB, final: {"final": final, "x": r - 1, "rho_A": rA, "rho_B": rB}
    assert FQ.ff_vs_joint(J, blk(1.05, 1.05, 1.05, FQ.SAME)) == FQ.AWAY   # the PLAN's overlap at rho_F = 1.05
    assert FQ.ff_vs_joint(J, blk(1.05, 1.05, 1.05, FQ.UNCLEAR)) == FQ.CARRIES
    assert FQ.ff_vs_joint(J, blk(1.06, 1.07, 1.04, FQ.UNCLEAR)) == FQ.PARTLY   # one seed below half the excess
    assert FQ.ff_vs_joint({"final": FQ.UNCLEAR, "x": 0.2}, blk(1.2, 1.2, 1.2, FQ.WORSE)) is None


def test_cases():
    W = lambda: {"final": FQ.WORSE, "x": 0.2, "rho_A": 1.2, "rho_B": 1.2}
    S = lambda: {"final": FQ.SAME, "x": 0.0, "rho_A": 1.0, "rho_B": 1.0}
    C = lambda: {"final": FQ.WORSE, "x": 0.15, "rho_A": 1.15, "rho_B": 1.15}
    r = {("J", e): W() for e in FQ.SINGLE}
    assert FQ.part_b_case({**r, **{("F", e): C() for e in FQ.SINGLE}})[0] == "B1"
    assert FQ.part_b_case({**r, **{("F", e): S() for e in FQ.SINGLE}})[0] == "B2"
    assert FQ.part_b_case({**r, ("F", "dinov3"): S(), ("F", "c-radiov4"): C()})[0] == "B3"
    assert FQ.part_b_case({("J", "dinov3"): W(), ("J", "c-radiov4"): S(),
                           **{("F", e): S() for e in FQ.SINGLE}})[0] == "B3"
    assert FQ.part_b_case({**r, ("F", "dinov3"): S()})[0] is None       # a reading checkpoint without a measurement


def fake_imag(n, scale, seed, groups=("vae",), true=1.0):
    rng = np.random.default_rng(seed)
    out = {}
    for s in ("A", "B"):
        out[f"I_{s}"] = {}
        for g in groups:
            cnt = np.full(n, 100.0)
            out[f"I_{s}"][g] = (rng.uniform(0.5, 1.5, n) * 100 * scale, cnt, np.full(n, 100.0 * true))
    return out


def test_statistics_arithmetic_and_viii():
    n = 24
    clips = [{"task": i // 6, "window": i % 3, "suite": "libero_goal" if i < 12 else "libero_10"} for i in range(n)]
    imag = {}
    for m in FQ.MASKS:
        imag[f"{m}:none"] = fake_imag(n, 1.0, 1)
        imag[f"{m}:dinov3"] = fake_imag(n, 1.3 if m == "J" else 1.2, 2, ("vae", "dinov3"), true=0.8)
        imag[f"{m}:c-radiov4"] = fake_imag(n, 1.3 if m == "J" else 1.0, 3, ("vae", "c-radiov4"))
        imag[f"{m}:{FQ.PAIR}"] = fake_imag(n, 1.4, 4, ("vae", "dinov3", "c-radiov4"))
    keep = np.ones(n, bool)
    st = FQ.statistics(clips, imag, keep)
    sq = lambda ck, seeds=("A", "B"): sum(imag[ck][f"I_{s}"]["vae"][0].sum() for s in seeds) / \
        sum(imag[ck][f"I_{s}"]["vae"][1].sum() for s in seeds)
    b = st["rho"]["J:dinov3"]
    assert abs(b["rho"] - sq("J:dinov3") / sq("J:none")) < 1e-12
    assert abs(b["rho_A"] - sq("J:dinov3", ("A",)) / sq("J:none", ("A",))) < 1e-12
    assert b["interval"][0] <= b["rho"] <= b["interval"][1] and b["draws_not_finite"] == 0
    assert st["E"]["J:dinov3"]["dinov3"]["true_mean_square"] == 0.8
    assert set(st["reading"]) == {f"{m}:{e}" for m in FQ.MASKS for e in FQ.SINGLE}
    assert "J:" + FQ.PAIR in st["rho"] and "J:" + FQ.PAIR not in st["reading"]
    assert st["case"] in ("B1", "B2", "B3")
    assert set(st["descriptive"]["rho_by_window"]) == {"0", "one third", "two thirds"}
    assert st["descriptive"]["rho_by_suite"]["libero_10"]["n_clips"] == 12
    # the same bootstrap draws for numerator and denominator: a checkpoint against itself gives exactly 1
    d = FQ.boot_rho(imag["J:none"], imag["J:none"], [c["task"] for c in clips])
    assert np.allclose(d, 1.0)
    v8 = st["check_viii"]
    assert {(r["item"], r["config"]) for r in v8["rows"]} == {("vae_ratio", "dinov3"), ("vae_ratio", "c-radiov4"),
                                                             ("vae_ratio", FQ.PAIR), ("enc_mse", "dinov3"),
                                                             ("enc_mse", "c-radiov4"),
                                                             ("enc_true_mean_square", "dinov3"),
                                                             ("enc_true_mean_square", "c-radiov4")}
    assert v8["stop_and_ask"]                       # made-up sums are far from the stored values
    keep_stored = FQ.STORED_J
    try:
        FQ.STORED_J = {k: {e: next(r["rerun"] for r in v8["rows"] if r["item"] == k and r["config"] == e) * 1.009
                           for e in v} for k, v in keep_stored.items()}
        assert not FQ.check_viii(imag, keep)["stop_and_ask"]        # 0.9% off: fine
        FQ.STORED_J["vae_ratio"]["dinov3"] *= 1.002 / 1.009 * 1.011
        assert FQ.check_viii(imag, keep)["stop_and_ask"]            # about 1.1% off: stop
    finally:
        FQ.STORED_J = keep_stored


def test_t_d_switch_logic_on_fake_model():
    """The switch's loop logic (proxy_wam.infer_actions with t_d) against the imagined-future arms on FakeModel: t_d =
    None and 10 equal arm I, t_d = 1 equals arm N, exactly. The same checks on a real tiny FastWAMJoint are done checks
    (i) and (ii) in test_t_d_switch.py (they need Fast-WAM)."""
    keep = PW._mask
    PW._mask = lambda model, B, dev: None
    try:
        model = TT.FakeModel()
        inp = TT.fake_inputs(B=3, C=52)
        noise = IFT.batch_noise(0, [0, 1, 2], ["dinov3"], {"vae": 48, "dinov3": 4})
        args = (inp["latents"][:, :, 0:1], inp["context"], inp["context_mask"], inp["proprio"])
        aI, _ = IFT.denoise(model, *args, noise, PW._mask, arm="I")
        aN, _ = IFT.denoise(model, *args, noise, PW._mask, arm="N")
        for td in (None, 10):
            assert torch.equal(PW.infer_actions(model, *args, noise=noise, t_d=td), aI)
        assert torch.equal(PW.infer_actions(model, *args, noise=noise, t_d=1), aN)
        assert not torch.equal(aI, aN)
        for td in range(2, 10):
            a = PW.infer_actions(model, *args, noise=noise, t_d=td)
            assert not torch.equal(a, aI) and not torch.equal(a, aN), td
    finally:
        PW._mask = keep


# ---------------------------------------------------------------------------
# run() end to end on fake checkpoints
# ---------------------------------------------------------------------------

def _install_fakes():
    """CUDA no-ops and an L4's card name, FakeModel (carrying its stored mask) for PW.build_model, a mask builder the
    fake can use, the 40-task check set to the synthetic cache's 3 tasks. Also FQ.CHILD_INIT, for the child path."""
    torch.cuda.is_available = lambda: True
    torch.cuda.get_device_name = lambda i=0: "NVIDIA L4"
    torch.cuda.reset_peak_memory_stats = torch.cuda.synchronize = torch.cuda.empty_cache = lambda *a, **k: None
    torch.cuda.max_memory_allocated = lambda *a, **k: 0

    def build(in_dim, device, **kw):
        m = TT.FakeModel(seed=kw.get("seed_for_test", 0))
        m.action_mask = kw.get("action_mask", "all")
        return m
    PW.build_model = build
    PW._mask = lambda model, B, dev: None
    IFT.N_TASKS = 3


@contextlib.contextmanager
def _fakes():
    saved = {k: getattr(torch.cuda, k) for k in ("is_available", "get_device_name", "reset_peak_memory_stats",
                                                 "synchronize", "max_memory_allocated", "empty_cache")}
    s2 = (PW.build_model, PW._mask, IFT.N_TASKS, FQ.CHILD_INIT)
    try:
        _install_fakes()
        FQ.CHILD_INIT = _install_fakes
        yield
    finally:
        for k, v in saved.items():
            setattr(torch.cuda, k, v)
        PW.build_model, PW._mask, IFT.N_TASKS, FQ.CHILD_INIT = s2


def _setup(tmp, wrong_mask=()):
    dims = {"dinov3": 4, "c-radiov4": 2}
    suites = {"libero_goal": [(3, 20, "open the drawer"), (1, 18, "open the drawer"), (2, 25, "put the bowl")],
              "libero_10": [(0, 30, "turn on the stove")]}
    t5 = TT._write_cache(tmp, suites, dims)
    args = []
    for ck in FQ.CKPTS:
        m, c = FQ.ck_parts(ck)
        srcs = PW.config_sources(c)
        data = PW.Data(tmp, list(suites), srcs, t5)
        kw = {"seed_for_test": len(srcs) + (10 if m == "F" else 0)}
        if (m == "F") != (ck in wrong_mask):
            kw["action_mask"] = "first_frame"
        cfg = {"config": c, "seed": 0, "sources": [PW.VAE] + srcs, "suites": ",".join(suites), "dims": data.dims,
               "in_dim": data.in_dim, "model_kw": kw, "git_commit": "test", "action_norm": data.a_norm.state(),
               "state_norm": data.s_norm.state(),
               "feature_stats": {k: [mm.tolist(), s.tolist()] for k, (mm, s) in data.fstats.items()}}
        p = Path(tmp) / "runs" / ck.replace(":", "-").replace("+", "-") / "model.pt"
        p.parent.mkdir(parents=True)
        torch.save({"model": TT.FakeModel().state_dict(), "config": cfg}, p)
        args += ["--ckpt", f"{ck}={p}", "--ckpt-sha", f"{ck}={IFT.sha256_file(p)}"]
    return t5, args


def _main(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = FQ.main(argv)
    return rc, buf.getvalue()


def test_run_end_to_end():
    with _fakes(), tempfile.TemporaryDirectory() as tmp:
        t5, ck = _setup(tmp)
        base = ["run", "--feats", tmp, "--t5", str(t5), *ck, "--batch-size", "4", "--device", "cpu"]
        rc, log = _main(base + ["--out-dir", f"{tmp}/dry", "--dry-run", "--in-process"])
        assert rc == 0, log[-3000:]
        res = json.loads(Path(f"{tmp}/dry/result.json").read_text())
        assert "statistics" not in res and "=== SUMMARY" not in log and "=== DONE CHECKS" in log
        assert all(v["max_abs_diff"] == 0.0 for v in res["pipeline_checks"]["arm_I_vs_infer_actions"].values())
        assert {k: v["stored"] for k, v in res["pipeline_checks"]["mask"].items()} == \
            {ck_: FQ.MASKS[ck_[0]] for ck_ in FQ.CKPTS}
        rc, log = _main(base + ["--out-dir", f"{tmp}/full", "--in-process"])
        assert rc == 4 and "STOP-AND-ASK" in log, log[-3000:]        # fake numbers are far from the stored ones
        res = json.loads(Path(f"{tmp}/full/result.json").read_text())
        st = res["statistics"]
        assert st["n_clips"] == 12 and len(st["rho"]) == 6 and set(st["reading"]) == \
            {f"{m}:{e}" for m in FQ.MASKS for e in FQ.SINGLE}
        assert "=== SUMMARY" in log and "case:" in log
        # the child-process path gives the same statistics
        rc2, log2 = _main(base + ["--out-dir", f"{tmp}/child"])
        assert rc2 == 4, log2[-3000:]
        st2 = json.loads(Path(f"{tmp}/child/result.json").read_text())["statistics"]
        assert json.dumps(st2) == json.dumps(st)
        # an existing output folder is refused; a wrong card is refused
        assert _main(base + ["--out-dir", f"{tmp}/full", "--in-process"])[0] == 3
        torch.cuda.get_device_name = lambda i=0: "NVIDIA L40S"
        assert _main(base + ["--out-dir", f"{tmp}/l40s", "--in-process"])[0] == 3
    with _fakes(), tempfile.TemporaryDirectory() as tmp:
        t5, ck = _setup(tmp, wrong_mask=("F:dinov3",))                # a checkpoint whose stored mask is not its row's
        rc, log = _main(["run", "--feats", tmp, "--t5", str(t5), *ck, "--batch-size", "4", "--device", "cpu",
                         "--out-dir", f"{tmp}/o", "--in-process"])
        assert rc == 3 and "F: stored mask 'all'" in log, log[-2000:]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all ok")

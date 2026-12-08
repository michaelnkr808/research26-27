"""Done check (v) of experiments/2026-12-07-future-conditioning-diagnosis (PLAN "Hand-off"): t_d in the records, the run
config and the records folders, and the refusals that keep one rate to one t_d (src/rollout.py, src/lp_eval.py).
No model and no simulator: rollout.record, check_t_d_out, write_run_config, Policy's refusal, rollout.main up to the
refusal, and lp_eval.rows_t_d and its CLI. Fast-WAM is not needed: when it is not importable, its modules are replaced
by empty stand-ins before proxy_wam is imported, as the imagined-future test does (proxy_wam uses them only in
build_model, which this file never calls).
Run (Mac): /opt/homebrew/bin/python3.11 test_t_d_records.py   (from this folder)
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src"
sys.path.insert(0, str(SRC))
BASE = "5468297f7ea74e7b93b8a8e071c8c9b6481d60ac"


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

import lp_eval as L  # noqa: E402
import proxy_wam as PW  # noqa: E402
import rollout as R  # noqa: E402


def base_rollout():
    top = Path(subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "--show-toplevel"], text=True).strip())
    src = subprocess.check_output(["git", "-C", str(SRC), "show",
                                   f"{BASE}:{(SRC / 'rollout.py').relative_to(top).as_posix()}"], text=True)
    assert "check_t_d_out" not in src, "BASE already has the switch"
    path = Path(tempfile.mkdtemp()) / "rollout_base.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location("rollout_base", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def raises(fn, exc=SystemExit, text=""):
    try:
        fn()
    except exc as e:
        assert text in str(e), (text, str(e))
        return str(e)
    raise AssertionError(f"not raised: {text}")


JOB = {"benchmark": L.LP, "suite": "libero_goal", "episode_id": 7, "category": "Light Conditions", "eval_seed": 42,
       "subset_id": "s"}
RES = {"success": True, "steps": 120, "instruction": "open it", "wall_s": 3.5, "final_state": [0.1] * 8,
       "worker_peak_rss_mb": 900}
RES_T = {"steps": 430, "instruction": "open it", "wall_s": 9.0, "worker_peak_rss_mb": 800}
META = {"config": "dinov3", "train_seed": 0, "checkpoint": "/mnt/runs/runs/pairings-dinov3-s0"}


def test_records():
    B = base_rollout()
    for res in (RES, RES_T):
        old, new = B.record(JOB, res, **META), R.record(JOB, res, **META)
        assert old == new and json.dumps(old) == json.dumps(new) and "t_d" not in new    # without --t-d: as before
        withtd = R.record(JOB, res, **META, t_d=1)
        assert withtd == {**old, "t_d": 1}
    print("(v) ok: records without --t-d equal the records of rollout.py at BASE (normal and timing-only); with "
          "--t-d every record carries t_d")


def test_out_and_run_config():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        raises(lambda: R.check_t_d_out(d / "lp-shard0of16-try1.jsonl", 1), text="must carry 'td1'")
        raises(lambda: R.check_t_d_out(d / "lp-td10-shard0of16-try1.jsonl", 1), text="must carry 'td1'")   # not td10
        raises(lambda: R.check_t_d_out(d / "clean-td1-e41-shard0of4-try1.jsonl", 10), text="must carry 'td10'")
        for bad in ("rollouts/pairings/none-s0", "rollouts/afm/none-s0"):
            raises(lambda: R.check_t_d_out(d / bad / "lp-td1-shard0of16-try1.jsonl", 1), text="another experiment")
        R.check_t_d_out(d / "rollouts/fcd/none-s0/td1/lp-td1-shard0of16-try1.jsonl", 1)      # fresh file: fine
        f = d / "lp-td1-shard0of16-try1.jsonl"
        f.write_text(json.dumps(R.record(JOB, RES, **META, t_d=1)) + "\n")
        R.check_t_d_out(f, 1)                                                                # resume, same t_d
        g = d / "lp-td5-x.jsonl"
        g.write_text(f.read_text())
        raises(lambda: R.check_t_d_out(g, 5), text="one file, one t_d")                      # file of t_d 1
        raises(lambda: R.check_t_d_out(f, None), text="one file, one t_d")                   # run without --t-d
        h = d / "old.jsonl"
        h.write_text(json.dumps(R.record(JOB, RES, **META)) + "\n")
        R.check_t_d_out(h, None)                                                             # as before
        (d / "old-td1.jsonl").write_text(h.read_text())
        raises(lambda: R.check_t_d_out(d / "old-td1.jsonl", 1), text="one file, one t_d")   # records without t_d
        p, text = R.write_run_config(f, {"t_d": 1, "shard": "0/16"})
        assert json.loads(p.read_text()) == {"t_d": 1, "shard": "0/16"} and "RUN CONFIG" not in text
        R.write_run_config(f, {"t_d": 1, "shard": "0/16"})                                    # resume: same settings
        raises(lambda: R.write_run_config(f, {"t_d": 1, "shard": "1/16"}), text="other settings")
    print("(v) ok: --t-d needs 'td<t_d>' in the file name, refuses stage 2's and the mask experiment's folders, a file "
          "of another t_d, and a file with t_d records in a run without --t-d; the run config is written once and a "
          "resume with other settings is refused")


EXPS = HERE.parents[0]
# The reused t_d = K cells of PLAN Part A "Cells" and the Job status files that name their records folders (ROLL=...)
REUSED = {
    "LIBERO-Plus none, dinov3, c-radiov4, pair (stage 2)": [
        EXPS / "2026-11-15-pretrained-start-pairings/results/lp" / f"{c}-s0/job-status-complete.yaml"
        for c in ("none", "dinov3", "c-radiov4", "dinov3-c-radiov4")],
    "clean seed 41 dinov3, c-radiov4, pair (stage 2)": [
        EXPS / "2026-11-15-pretrained-start-pairings/results/clean" / f"{c}-s0/job-status-complete.yaml"
        for c in ("dinov3", "c-radiov4", "dinov3-c-radiov4")],
    "clean seed 41 none (stage 1)": [EXPS / "2026-11-15-pretrained-start-baseline/results/clean-eval/job-status.yaml"],
}


def test_forbidden_dirs_cover_reused_cells():
    """Every records folder a reused cell lives in (read from its Job's ROLL= line) is refused under --t-d, and so is the
    mask experiment's; this experiment's own folder is not."""
    import re
    seen = set()
    for what, files in REUSED.items():
        for f in files:
            m = re.search(r"ROLL=\$R(/rollouts/\S+)", f.read_text())
            assert m, f
            cfgk = f.parent.name if f.parent.name.endswith("-s0") else "none-s0"
            roll = "/mnt/proxy" + m.group(1).replace("$CFGK-s$SEED", cfgk)
            seen.add(m.group(1))
            raises(lambda: R.check_t_d_out(Path(roll) / "x-td1-shard0of4.jsonl", 1), text="another experiment")
    assert seen == {"/rollouts/pairings/$CFGK-s$SEED", "/rollouts/baseline-clean-eval"}, seen
    raises(lambda: R.check_t_d_out(Path("/mnt/proxy/rollouts/afm/none-s0/lp-td1-x.jsonl"), 1), text="another experiment")
    R.check_t_d_out(Path("/nonexistent/mnt/proxy/rollouts/fcd/none-s0/td1/lp-td1-shard0of16-try1.jsonl"), 1)
    print(f"(v) ok: --t-d refuses every records folder of the reused cells ({sorted(seen)}) and the mask experiment's")


def test_main_refuses_before_load():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        tasks = d / "tasks.json"
        tasks.write_text(json.dumps({"clean": {s: [f"task_{s}_{i}" for i in range(10)] for s in R.SUITES}}))
        argv = ["rollout.py", "run", "--run-dir", str(d / "nowhere"), "--t5", str(d), "--vae-path", str(d / "v"),
                "--tasks", str(tasks), "--clean", "1", "--t-d", "1", "--out", str(d / "clean-shard0of4.jsonl")]
        keep = sys.argv
        sys.argv = argv
        try:
            raises(R.main, text="must carry 'td1'")                 # refused before any model or simulator is loaded
        finally:
            sys.argv = keep


class _M(torch.nn.Module):
    def __init__(self, mask):
        super().__init__()
        self.action_mask = mask


def test_policy_refuses_first_frame():
    cfg = {"sources": ["vae"], "action_norm": {"lo": [0.0] * 7, "hi": [1.0] * 7},
           "state_norm": {"lo": [0.0] * 8, "hi": [1.0] * 8}, "feature_stats": {}}
    raises(lambda: R.Policy(_M("first_frame"), cfg, None, None, "cpu", t_d=1), ValueError, "first_frame")
    assert R.Policy(_M("first_frame"), cfg, None, None, "cpu", t_d=10).t_d == 10
    assert R.Policy(_M("all"), cfg, None, None, "cpu", t_d=1).t_d == 1
    assert R.Policy(_M("all"), cfg, None, None, "cpu").t_d is None
    print("(iv) ok (rollout): Policy refuses t_d < 10 for a first_frame checkpoint before any episode")


def test_lp_eval_one_t_d():
    old = [L.result_row(L.LP, "libero_goal", i, "c", "none", 0, 41, "/x", "s", 1) for i in range(3)]
    new1 = [dict(r, t_d=1) for r in old]
    assert L.rows_t_d(old) == old and L.rows_t_d(new1, 1) == new1
    raises(lambda: L.rows_t_d(new1), ValueError, "pass --t-d")
    raises(lambda: L.rows_t_d(new1, 5), ValueError, "one rate never mixes")
    raises(lambda: L.rows_t_d(old + new1, 1), ValueError, "one rate never mixes")
    raises(lambda: L.rows_t_d(new1 + [dict(old[0], t_d=10)], 1), ValueError, "one rate never mixes")
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "r.jsonl"
        f.write_text("".join(json.dumps(r) + "\n" for r in new1))
        sub = {"subset_id": "s", "episodes": []}
        r = subprocess.run([sys.executable, "-c", "import sys; sys.argv=['lp_eval.py','analyze','--subset','x',"
                            "'--results',sys.argv[1]]; import lp_eval; lp_eval.load_subset=lambda p: {}; lp_eval.main()",
                            str(f)], cwd=SRC, capture_output=True, text=True)
        assert r.returncode != 0 and "pass --t-d" in r.stderr, r.stderr[-500:]
    print("(v) ok (lp_eval): rows of one t_d only; rows written before the switch read as before; mixed or other t_d "
          "refused, also by the analyze command without --t-d")


if __name__ == "__main__":
    test_records()
    test_out_and_run_config()
    test_forbidden_dirs_cover_reused_cells()
    test_main_refuses_before_load()
    test_policy_refuses_first_frame()
    test_lp_eval_one_t_d()
    print("all ok")

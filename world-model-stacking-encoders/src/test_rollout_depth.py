"""Checks that rollout.py evaluates a 16-layer checkpoint and leaves an 8-layer evaluation as it was
(experiments/2026-12-10-sixteen-layer-runs, PLAN "Order and stop points" step 4). Tiny random models on the CPU and a
fake simulator: `rollout.py run` goes from its command line to the records file. BASE is the rollout.py before
--expect-layers; on the same 8-layer checkpoint, without the flag, the records and the policy's action chunks of the two
files must be equal.
Not covered here: bf16 autocast (rollout.py turns it on only on a CUDA device), CUDA graphs, memory and time at 16 layers.
Run from src/: python test_rollout_depth.py   (needs FastWAM 7faa711 importable, as test_rollout.py)
"""

import contextlib
import importlib
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import proxy_wam as PW
import rollout as R
import t5_cache
from test_rollout import FakeEnv

BASE = "c2447680"
SRC = Path(__file__).resolve().parent
KW = {"hidden": 48, "action_hidden": 16, "heads": 1, "head_dim": 48}
DIMS = {"vae": 48, "srcA": 6}
TIMES = ("wall_s", "worker_peak_rss_mb")


class ShortEnv(FakeEnv):
    def set_init_state(self, init):
        super().set_init_state(init)
        self.x = init
        return self.obs()

    def step(self, a):
        self.n = getattr(self, "n", 0) + 1
        obs, reward, _, info = super().step(a)
        return obs, reward, self.n >= 45, info


def short_env(job):
    env = ShortEnv(job)
    env.seed(job["eval_seed"])
    k = R.SUITES.index(job["suite"])
    return env, 2.0 * k, f"task {k % 3}", ""


def base_rollout(d):
    top = Path(subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "--show-toplevel"], text=True).strip())
    rel = (SRC / "rollout.py").relative_to(top).as_posix()
    text = subprocess.check_output(["git", "-C", str(SRC), "show", f"{BASE}:{rel}"], text=True)
    assert "expect_layers" not in text, "BASE already has the flag"
    (Path(d) / "rollout_base.py").write_text(text)
    sys.path.insert(0, str(d))
    return importlib.import_module("rollout_base")


def checkpoint(path, layers, mask="all", dtype=torch.float32, claim=None):
    torch.manual_seed(layers)
    kw = {**KW, "layers": layers, **({} if mask == "all" else {"action_mask": mask})}
    model = PW.build_model(sum(DIMS.values()), "cpu", **kw)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.02 * torch.randn_like(p))
    cfg = {"config": "srcA", "seed": 0, "sources": list(DIMS), "in_dim": sum(DIMS.values()), "git_commit": "test",
           "model_kw": {**kw, "layers": claim or layers},
           "action_norm": {"lo": [-1.0] * 6 + [0.0], "hi": [1.0] * 6 + [1.0]},
           "state_norm": {"lo": [-2.0] * 8, "hi": [2.0] * 8}, "feature_stats": {"srcA": [[0.5] * 6, [2.0] * 6]}}
    path.mkdir(parents=True)
    torch.save({"model": {k: v.to(dtype) if v.is_floating_point() else v for k, v in model.state_dict().items()},
                "config": cfg}, path / "model.pt")
    return path


def featurizer(*_):
    def f(agent, wrist):
        n = len(agent)
        m = torch.tensor(agent.reshape(n, -1)[:, :2].astype(np.float32) / 255)
        grid = torch.arange(14 * 28, dtype=torch.float32).reshape(14, 28) / 400
        return [(m[:, :1, None, None, None] + grid).expand(n, 48, 1, 14, 28).contiguous(),
                (m[:, 1:2, None, None] + grid[..., None]).expand(n, 14, 28, 6).contiguous()]
    return f


def evaluate(mod, d, run_dir, out, *flags):
    real = mod.run_jobs

    def jobs(js, act, envs, path, meta, log=print, **_):
        return real(js, act, envs, path, meta, env_spec="test_rollout_depth:short_env", mujoco_gl=None, log=lambda m: None)

    argv, mod.Featurizer, mod.run_jobs = sys.argv, featurizer, jobs
    sys.argv = ["rollout.py", "run", "--run-dir", str(run_dir), "--t5", str(d / "t5"), "--vae-path", "none",
                "--tasks", str(d / "tasks.json"), "--clean", "1", "--clean-seed", "41", "--order-seed", "-1",
                "--envs", "1", "--device", "cpu", "--monitor-s", "0", "--out", str(out), *flags]
    text = io.StringIO()
    try:
        with contextlib.redirect_stdout(text):
            mod.main()
    finally:
        sys.argv, mod.run_jobs = argv, real
    return [json.loads(x) for x in Path(out).read_text().splitlines()], text.getvalue()


def refused(words, fn):
    try:
        fn()
    except SystemExit as e:
        assert all(w in str(e) for w in words), e
        return
    raise AssertionError(f"accepted, expected a refusal with {words}")


def requests():
    rng = np.random.default_rng(0)
    return [{"agent": rng.integers(0, 255, (224, 224, 3), dtype=np.uint8),
             "wrist": rng.integers(0, 255, (224, 224, 3), dtype=np.uint8),
             "state": rng.normal(size=8).astype(np.float32), "instruction": f"task {i}", "eval_seed": 41 + i}
            for i in range(3)]


def same(rows):
    return [{k: v for k, v in r.items() if k not in TIMES} for r in rows]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "t5").mkdir()
        g = torch.Generator().manual_seed(1)
        for i in range(3):
            torch.save({"context": torch.randn(128, 4096, generator=g).to(torch.bfloat16), "mask": torch.arange(128) < 20},
                       t5_cache.cache_path(d / "t5", t5_cache.prompt_of(f"task {i}")))
        (d / "tasks.json").write_text(json.dumps({"clean": {s: [f"{s}_a"] for s in R.SUITES}}))
        c8, c16 = checkpoint(d / "c8", 8), checkpoint(d / "c16", 16)
        f16 = checkpoint(d / "f16", 16, "first_frame")
        B = base_rollout(d)

        old, _ = evaluate(B, d, c8, d / "old.jsonl")
        new, text = evaluate(R, d, c8, d / "new.jsonl")
        assert len(new) == 4 and len({tuple(r["final_state"]) for r in new}) == 4, new
        assert same(old) == same(new) and [list(r) for r in old] == [list(r) for r in new]
        assert "DEPTH" not in text and all("layers" not in r and "action_mask" not in r for r in new)
        acts = [m.Policy.load(c8, d / "t5", None, "cpu").act(requests()) for m in (B, R)]
        assert np.array_equal(*acts)
        print("1 ok: an 8-layer checkpoint without the flag: records and action chunks equal to the rollout.py before it")

        flagged, text = evaluate(R, d, c8, d / "flag8.jsonl", "--expect-layers", "8")
        assert "DEPTH 8 layers" in text and all(r["layers"] == 8 and r["action_mask"] == "all" for r in flagged)
        assert [{k: v for k, v in r.items() if k not in ("layers", "action_mask")} for r in same(flagged)] == same(new)
        print("2 ok: with --expect-layers 8 the same outcomes, plus layers and action_mask in every record")

        for run, mask in ((c16, "all"), (f16, "first_frame")):
            rows, text = evaluate(R, d, run, d / f"{run.name}.jsonl", "--expect-layers", "16")
            assert len(rows) == 4 and all(r["layers"] == 16 and r["action_mask"] == mask for r in rows)
            assert f"DEPTH 16 layers in both experts, fp32 weights, action mask {mask}" in text
            pol = R.Policy.load(run, d / "t5", None, "cpu", expect_layers=16)
            assert len(pol.model.video_expert.blocks) == len(pol.model.action_expert.blocks) == 16
            assert {p.dtype for p in pol.model.parameters()} == {torch.float32} and pol.model.action_mask == mask
            full = pol.act(requests())
            for expert in (pol.model.video_expert, pol.model.action_expert):
                keep = {k: v.clone() for k, v in expert.blocks[15].state_dict().items()}
                with torch.no_grad():
                    for p in expert.blocks[15].parameters():
                        p.zero_()
                assert not np.array_equal(full, pol.act(requests())), (run.name, type(expert).__name__)
                expert.blocks[15].load_state_dict(keep)
            assert np.array_equal(full, pol.act(requests()))
        print("3 ok: 16-layer checkpoints under both masks run to records; both experts have 16 blocks, fp32, and the last "
              "block changes the actions")

        go = lambda run, name, *f: (lambda: evaluate(R, d, run, d / name, *f))
        refused(["--expect-layers 16", "'config': 8"], go(c8, "x1.jsonl", "--expect-layers", "16"))
        refused(["--expect-layers 8", "'config': 16"], go(c16, "x2.jsonl", "--expect-layers", "8"))
        lying = checkpoint(d / "lying", 8, claim=16)
        refused(["'config': 16", "'video_expert': 8"], go(lying, "x3.jsonl", "--expect-layers", "16"))
        half = checkpoint(d / "half", 16, dtype=torch.bfloat16)
        refused(["bfloat16", "fp32 only"], go(half, "x4.jsonl", "--expect-layers", "16"))
        assert not any((d / f"x{i}.jsonl").exists() for i in range(1, 5))
        uneven = checkpoint(d / "uneven", 16)
        ck = torch.load(uneven / "model.pt", weights_only=False)
        ck["model"] = {k: v for k, v in ck["model"].items() if not k.startswith("action_expert.blocks.15.")}
        torch.save(ck, uneven / "model.pt")
        refused(["'video_expert': 16", "'action_expert': 15"], go(uneven, "x5.jsonl", "--expect-layers", "16"))
        assert not (d / "x5.jsonl").exists()
        refused(["layers 16", "one file, one depth"], go(c16, "c16.jsonl"))
        refused(["layers None", "one file, one depth"], go(c8, "new.jsonl", "--expect-layers", "8"))
        again, _ = evaluate(R, d, c16, d / "c16.jsonl", "--expect-layers", "16")
        assert len(again) == 4
        print("4 ok: refused: another depth, a config that disagrees with the weights, experts of different depth, bf16 weights, a records file of "
              "another depth; the same depth resumes")

        seen, real = [], PW.infer_actions

        def spy(*a, **kw):
            seen.append(kw.get("t_d"))
            return real(*a, **kw)

        PW.infer_actions = spy
        try:
            held, _ = evaluate(R, d, c16, d / "c16-td1.jsonl", "--expect-layers", "16", "--t-d", "1")
            assert set(seen) == {1} and all(r["t_d"] == 1 and r["layers"] == 16 for r in held)
            seen.clear()
            evaluate(R, d, c16, d / "c16-again.jsonl", "--expect-layers", "16")
            assert set(seen) == {None}
        finally:
            PW.infer_actions = real
        acts = [R.Policy.load(c16, d / "t5", None, "cpu", t_d=t).act(requests()) for t in (None, 1)]
        assert not np.array_equal(*acts)
        print("5 ok: --t-d reaches every policy call and changes the actions; without it no call carries one")
    print("all checks passed")


if __name__ == "__main__":
    main()

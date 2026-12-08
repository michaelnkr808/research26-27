"""CPU checks for full_depth_infer.py at tiny width (no GPU, no VAE or DINOv3 download: a fake featurizer stands in for
rollout.Featurizer's outputs, as test_rollout.py does; the real one runs only on the GPU). Run: python test_full_depth_infer.py"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import full_depth_infer as FDI
import pretrained_sizing as PS
import proxy_wam as PW
import t5_cache

TINY = {"hidden": 48, "action_hidden": 16, "heads": 1, "head_dim": 48}
DIMS = {"dinov3": 6}
HERE = Path(__file__).resolve().parent


def fake_featurizer(sources, vae_path, device):
    """Same output shapes as rollout.Featurizer: [VAE (B, 48, 1, 14, 28)] + [grid (B, 14, 28, D) per source]."""
    def featurize(agent, wrist):
        B = len(agent)
        base = torch.arange(14 * 28, dtype=torch.float32).reshape(14, 28) / 400
        out = [base.expand(B, 48, 1, 14, 28).contiguous().to(device)]
        for s in sources:
            out.append(base[None, ..., None].expand(B, 14, 28, DIMS[s]).contiguous().to(device))
        return out
    return featurize


def raising_featurizer(sources, vae_path, device):
    raise RuntimeError("planted featurizer failure")


def dying_featurizer(sources, vae_path, device):
    os._exit(9)


def fake_slice(d):
    """meta with two tasks; only 'b task' has a T5 file."""
    (Path(d) / "meta").mkdir(parents=True)
    np.savez(Path(d) / "meta" / "libero_goal.npz", tasks=np.array(["b task", "a task"]))
    (Path(d) / "t5").mkdir()
    g = torch.Generator().manual_seed(1)
    torch.save({"context": torch.randn(128, 4096, generator=g).to(torch.bfloat16), "mask": torch.arange(128) < 20},
               t5_cache.cache_path(Path(d) / "t5", t5_cache.prompt_of("b task")))


def rows(f):
    return [json.loads(x) for x in Path(f).read_text().splitlines()]


def run_launch(d, out, spec, extra=()):
    cmd = [sys.executable, str(HERE / "full_depth_infer.py"), "launch", "--slice", d, "--vae-path", "unused",
           "--out", str(out), "--device", "cpu", "--layers", "1", "--featurizer-spec", spec, "--dims", json.dumps(DIMS),
           "--warmup", "1", "--timed", "2"] + [f"--{k.replace('_', '-')}={v}" for k, v in TINY.items()] + list(extra)
    return subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)


def main():
    with tempfile.TemporaryDirectory() as d:
        fake_slice(d)
        t5 = str(Path(d) / "t5")

        # 1. Placeholder config and instruction choice
        cfg = FDI.placeholder_cfg(["dinov3"], DIMS)
        assert cfg["sources"] == ["vae", "dinov3"] and cfg["in_dim"] == 48 + 6
        assert cfg["feature_stats"]["dinov3"] == [[0.0] * 6, [1.0] * 6]
        assert cfg["action_norm"] == {"lo": [-1.0] * 7, "hi": [1.0] * 7} and len(cfg["state_norm"]["lo"]) == 8
        assert FDI.placeholder_cfg([], DIMS)["in_dim"] == 48
        assert FDI.SOURCE_DIMS == {"dinov3": 1024} and FDI.LAYERS == 30
        assert FDI.pick_instruction(d, t5) == "b task"           # 'a task' sorts first but has no T5 file
        r = FDI.requests(3, "b task")
        assert len(r) == 3 and r[0]["agent"].shape == (224, 224, 3) and r[0]["agent"].dtype == np.uint8
        assert not r[0]["agent"].any() and r[0]["state"].tolist() == [0.0] * 8 and r[0]["eval_seed"] == 41
        print("1 ok: placeholders, instruction from the slice's T5 cache, zero requests")

        # 2. One process in-process, fp32: eager rows ok with a timing and the model's parameter count; the CUDA-graph
        #    path has no CUDA on this machine, so its rows are recorded as errors with the message, not raised.
        f = Path(d, "r2.jsonl")
        rc = FDI.measure_process("dinov3", "fp32", slice_dir=d, t5_dir=t5, vae_path="unused", device="cpu",
                                 rows_file=f, layers=2, model_kw=TINY, batches=[1, 2], paths=["eager", "cuda_graph"],
                                 dims=DIMS, featurizer_spec="test_full_depth_infer:fake_featurizer", timed=3,
                                 log=lambda m: None)
        rs = rows(f)
        assert rc == 0 and [(x["path"], x["batch"]) for x in rs] == [("eager", 1), ("eager", 2), ("cuda_graph", 1),
                                                                      ("cuda_graph", 2)]
        want_params = sum(p.numel() for p in PS.build(54, "cpu", 2, TINY, 0).parameters())
        for x in rs:
            assert x["params"] == want_params and x["param_dtypes"] == ["float32"] and x["in_dim"] == 54
            assert "random" in x["notes"]["values"] and "placeholder" in x["notes"]["placeholders"]
            assert x["instruction"] == "b task" and x["layers"] == 2 and x["model_kw"] == TINY
        for x in rs[:2]:
            assert x["outcome"] == "ok" and x["action_shape"] == [x["batch"], PW.HORIZON, 7] and x["action_finite"]
            s = x["sec_per_call"]
            assert len(s["all"]) == 3 and s["median"] > 0 and len(x["warmup_s"]) == 1
            assert x["peak_reserved_bytes"] is None              # CPU: no CUDA memory figures
        for x in rs[2:]:
            assert x["outcome"] == "error" and x["error_message"] and x["stage"] == "call", x
        assert all("keep_tag" not in x and "blocks" not in x for x in rs), "no --keep-tag: rows as before"
        print(f"2 ok: fp32 process ({want_params} params; eager ok; cuda_graph on CPU recorded as "
              f"{rs[2]['error_type']}, not raised)")

        # 3. bf16 cast: params are bfloat16; each row ends ok or error, and an error carries its message
        f = Path(d, "r3.jsonl")
        FDI.measure_process("none", "bf16", slice_dir=d, t5_dir=t5, vae_path="unused", device="cpu", rows_file=f,
                            layers=1, model_kw=TINY, batches=[1], paths=["eager"], dims=DIMS,
                            featurizer_spec="test_full_depth_infer:fake_featurizer", timed=1, log=lambda m: None)
        (x,) = rows(f)
        assert x["param_dtypes"] == ["bfloat16"] and x["param_bytes"] * 2 == x["params"] * 4
        assert x["outcome"] in ("ok", "error") and (x["outcome"] == "ok" or x["error_message"])
        print(f"3 ok: bf16 cast through Policy on CPU (autocast off there) recorded as {x['outcome']}"
              + (f" ({x['error_type']}: {x['error_message'][:80]})" if x["outcome"] != "ok" else ""))

        # 3b. The bf16-cast model under autocast, as Policy.act runs it on CUDA: proxy_wam.infer_actions under
        #     torch.autocast(bf16) (CPU autocast here) with fp32 inputs as Policy builds them (current, context,
        #     proprio and noise in fp32). It runs, and the actions are finite.
        m = PS.build(54, "cpu", 1, TINY, 0).to(torch.bfloat16).eval()
        assert {p.dtype for p in m.parameters()} == {torch.bfloat16}
        g = torch.Generator().manual_seed(0)
        B = 2
        cur = torch.randn((B, 54, 1) + PW.GRID, generator=g)
        ctx = torch.stack([t5_cache.load_context(t5, "b task")[0]] * B)
        cmask = torch.ones(ctx.shape[:2], dtype=torch.bool)
        prop = torch.zeros(B, 8)
        noise = (torch.randn((B, 54, PW.LATENT_T) + PW.GRID, generator=g), torch.randn((B, PW.HORIZON, 7), generator=g))
        assert all(t.dtype == torch.float32 for t in (cur, ctx, prop, *noise))
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            a = PW.infer_actions(m, cur, ctx, cmask, prop, noise=noise)
        assert a.shape == (B, PW.HORIZON, 7) and torch.isfinite(a).all()
        print(f"3b ok: bf16-cast model runs under bf16 autocast with fp32 inputs (actions {a.dtype}, finite)")

        # 4. Launcher: one process per config x weights, every planned row written once, summary complete; a second
        #    launch into the same folder is refused (never overwrite)
        out = Path(d, "launch1")
        p = run_launch(d, out, "test_full_depth_infer:fake_featurizer", ["--paths", "eager", "--batches", "1,2"])
        assert p.returncode == 0, p.stdout + p.stderr
        rs = rows(out / "rows.jsonl")
        keys = [(x["config"], x["weights"], x["path"], x["batch"]) for x in rs]
        assert keys == [(c, w, "eager", b) for c in ("none", "dinov3") for w in ("fp32", "bf16") for b in (1, 2)], keys
        assert len({x["pid"] for x in rs}) == 4                   # a fresh process per config x weights
        assert all(x["outcome"] == "ok" for x in rs if x["weights"] == "fp32")
        sm = json.loads((out / "summary.json").read_text())
        assert len(sm["rows"]) == 8 and "not run" not in {x["outcome"] for x in sm["rows"]}
        planned = [("none", "fp32", "eager", 1), ("dinov3", "bf16", "eager", 1)]
        part = FDI.summarize([x for x in rs if x["config"] == "none"], planned)
        assert part[0]["outcome"] == "ok" and part[1]["outcome"] == "not run" and "never started" in part[1]["error"]
        p2 = run_launch(d, out, "test_full_depth_infer:fake_featurizer")
        assert p2.returncode != 0 and "FileExistsError" in p2.stderr
        assert rows(out / "rows.jsonl") == rs
        print("4 ok: launcher (4 processes, 8 rows, summary complete, existing results refused)")

        # 5. A setup failure gives an error row per planned row; a process that dies without writing gets
        #    ProcessDied rows from the launcher
        out = Path(d, "launch2")
        p = run_launch(d, out, "test_full_depth_infer:raising_featurizer",
                       ["--configs", "none", "--weights", "fp32", "--paths", "eager,cuda_graph", "--batches", "1"])
        rs = rows(out / "rows.jsonl")
        assert p.returncode == 0 and len(rs) == 2 and all(x["outcome"] == "error" and x["stage"] == "setup"
                                                          and "planted" in x["error_message"] for x in rs), rs
        out = Path(d, "launch3")
        p = run_launch(d, out, "test_full_depth_infer:dying_featurizer",
                       ["--configs", "dinov3", "--weights", "bf16", "--paths", "eager", "--batches", "1,4"])
        rs = rows(out / "rows.jsonl")
        assert p.returncode == 0 and [x["batch"] for x in rs] == [1, 4]
        assert all(x["error_type"] == "ProcessDied" and "exit code 9" in x["error_message"] for x in rs), rs
        print("5 ok: setup failure and a dead process are recorded per planned row")

        # 6. Depth 16 (the 16-layer check): defaults unchanged (30 layers, batches 1, 4, 16, no tag); --layers 16 builds
        #    16 blocks in the video expert, batch 8 runs, and --keep-tag writes the tag and blocks 0-15 into every row,
        #    through the launcher as well
        a = FDI.parser().parse_args(["launch", "--slice", d, "--vae-path", "v"])
        assert a.layers == 30 and a.batches == "1,4,16" and a.keep_tag is None and FDI.BATCHES == (1, 4, 16)
        m16 = PS.build(54, "cpu", 16, TINY, 0)
        assert len(m16.video_expert.blocks) == 16
        f = Path(d, "r6.jsonl")
        rc = FDI.measure_process("dinov3", "fp32", slice_dir=d, t5_dir=t5, vae_path="unused", device="cpu",
                                 rows_file=f, layers=16, model_kw=TINY, batches=[8], paths=["eager"], dims=DIMS,
                                 featurizer_spec="test_full_depth_infer:fake_featurizer", timed=1,
                                 keep_tag="first 16 (mentor 2026-12-07)", log=lambda m: None)
        (x,) = rows(f)
        assert rc == 0 and x["outcome"] == "ok" and x["layers"] == 16 and x["blocks"] == "0-15", x
        assert x["keep_tag"] == "first 16 (mentor 2026-12-07)" and x["action_shape"] == [8, PW.HORIZON, 7]
        assert x["params"] == sum(p.numel() for p in m16.parameters())
        out = Path(d, "launch6")
        p = run_launch(d, out, "test_full_depth_infer:fake_featurizer",
                       ["--configs", "none", "--weights", "fp32", "--paths", "eager", "--batches", "1,4,8,16",
                        "--layers", "16", "--keep-tag", "first 16 (mentor 2026-12-07)"])
        assert p.returncode == 0, p.stdout + p.stderr
        rs = rows(out / "rows.jsonl")
        assert [x["batch"] for x in rs] == [1, 4, 8, 16] and all(x["outcome"] == "ok" and x["layers"] == 16
                                                                 and x["blocks"] == "0-15" for x in rs), rs
        print(f"6 ok: depth 16 ({x['params']} params at tiny width), batches 1, 4, 8, 16, tag in every row; "
              f"defaults unchanged")
    print("all ok")


if __name__ == "__main__":
    main()

"""Mac dry run of fd16_measure.sh end to end with real Python (RUN-vast-16.md section 13, row 12). Not part of the run.

What is real: fd16_measure.sh itself (env.sh checks, measure.pid, TERM trap, the slice MANIFEST check, stage_wan.py
--check-only, the order of the two steps, exit-codes.txt, RESULTS.sha256, MEASURE_DONE), and both launchers with every
option the real command line passes (pretrained_sizing.py launch with --sweep-stop-above-line --optstep-every-ok
--optstep-min-m 2 --long-steps --long-budget-s --ckpt-dir --report-extras; full_depth_infer.py launch at --layers 16,
batches 1 4 8 16, fp32 and bf16, eager and cuda_graph, both configs).
What is not: DEVICE=cpu; a tiny model (TRAIN_EXTRA / INFER_EXTRA set width, --ms 1,2, global batch 4, keep 0-1 of a
4-block fake Wan checkpoint, 3 long steps); a synthetic slice (test_proxy_wam.fake_cache) and the test featurizer
(test_full_depth_infer.fake_featurizer); SKIP_PREFLIGHT=1; a test-only Wan pin table (TEST_PINS, FD16_DRY_RUN=1).
fd16_measure.sh refuses every one of these switches when DEVICE=cuda, and stage_wan.py refuses --test-pins without
FD16_DRY_RUN=1 and --check-only; run B and the refusal checks below confirm it. Mac-only shims on PATH: sha256sum
(shasum -a 256) and timeout (GNU timeout's --signal / --kill-after / exit 124, in Python).
Run B writes $FD/soft_at so the training step gets a time limit of about 75 s with the long run unbounded, to show the
cut: training ends with exit 124 and the inference step still runs.
usage: <venv python> fd16_dryrun_mac.py <scratch dir>     (prints what it checked; exit 0 only if every check holds)
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "src"
sys.path.insert(0, str(SRC))

TIMEOUT_SHIM = '''#!PY
import signal, subprocess, sys, time
a = sys.argv[1:]
sig, kill_after = signal.SIGTERM, None
while a[0].startswith("--"):
    k, v = a.pop(0)[2:].split("=")
    if k == "signal":
        sig = getattr(signal, "SIG" + v)
    elif k == "kill-after":
        kill_after = float(v)
t = float(a.pop(0))
p = subprocess.Popen(a)
try:
    sys.exit(p.wait(timeout=t))
except subprocess.TimeoutExpired:
    p.send_signal(sig)
    try:
        p.wait(timeout=kill_after)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    sys.exit(124)
'''


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(root):
    import numpy as np
    import torch
    import t5_cache
    from test_proxy_wam import fake_cache
    from test_pretrained_sizing import fake_wan
    sl, wan = root / "slice", root / "wan"
    fake_cache(sl, ["libero_goal", "libero_10"], ["dinov3"], np.random.default_rng(0), dims={"dinov3": 6})
    (sl / "t5").mkdir(exist_ok=True)
    g = torch.Generator().manual_seed(1)
    torch.save({"context": torch.randn(128, 4096, generator=g).to(torch.bfloat16), "mask": torch.arange(128) < 20},
               t5_cache.cache_path(sl / "t5", t5_cache.prompt_of("pick it")))
    files = sorted(p for p in sl.rglob("*") if p.is_file())
    (sl / "MANIFEST.sha256").write_text("".join(f"{sha(p)}  {p.relative_to(sl)}\n" for p in files))
    fake_wan(wan, n_blocks=4, split=2)
    pins = {p.name: [p.stat().st_size, sha(p)] for p in sorted(wan.iterdir())}
    (root / "test-pins.json").write_text(json.dumps({"test_only": True, "pins": pins}))
    b = root / "bin"
    b.mkdir()
    (b / "sha256sum").write_text('#!/bin/bash\nexec shasum -a 256 "$@"\n')
    (b / "timeout").write_text(TIMEOUT_SHIM.replace("PY", sys.executable, 1))
    for f in b.iterdir():
        f.chmod(0o755)
    fd = root / "fd"
    shutil.copytree(HERE, fd / "vast", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return sl, wan, fd, b, len(files), len(pins)


def env_for(root, sl, wan, fd, b, **kw):
    e = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "FD": str(fd), "PY": sys.executable, "SRC": str(SRC),
         "SLICE": str(sl), "WAN": str(wan), "DEVICE": "cpu", "FD16_DRY_RUN": "1", "SKIP_PREFLIGHT": "1",
         "TEST_PINS": str(root / "test-pins.json"), "OMP_NUM_THREADS": "2", "THREADS": "2",
         "TRAIN_EXTRA": "--ms 1,2 --global-batch 4 --sanity-batch 4 --keep 0-1 --hidden 48 --action-hidden 16 "
                        "--heads 2 --head-dim 24 --long-steps 3",
         "INFER_EXTRA": "--hidden 48 --action-hidden 16 --heads 1 --head-dim 48 --featurizer-spec "
                        'test_full_depth_infer:fake_featurizer --dims {"dinov3":6} --warmup 1 --timed 1'}
    e.update(kw)
    return e


def run(fd, env, run_id, timeout=1800):
    (fd / "env.sh").write_text(f"RUN_ID={run_id}\nCOMMIT={COMMIT}\n")
    for f in ("MEASURE_DONE", "MEASURE_FAILED"):
        (fd / f).unlink(missing_ok=True)
    t = time.time()
    r = subprocess.run(["bash", str(fd / "vast" / "fd16_measure.sh")], env=env, capture_output=True, text=True,
                       timeout=timeout)
    return r, time.time() - t, fd / "out" / run_id


def main(scratch):
    root = Path(scratch)
    if root.exists():
        raise SystemExit(f"{root} exists; give a new folder")
    root.mkdir(parents=True)
    sl, wan, fd, b, n_slice, n_pins = build(root)
    print(f"built: slice {n_slice} files in MANIFEST, fake Wan {n_pins} files in the test-only pin table")

    # A: full dry run, no soft_at (no time limit on training)
    r, dt, out = run(fd, env_for(root, sl, wan, fd, b), "dry-a")
    codes = (out / "exit-codes.txt").read_text().split()
    assert r.returncode == 0 and (fd / "MEASURE_DONE").exists() and codes == ["train", "0", "infer", "0"], \
        r.stdout[-4000:] + r.stderr[-2000:]
    assert "DRY RUN: checking against the test-only pins" in (out / "wan-check.log").read_text()
    for cfg in ("none", "dinov3"):
        res = json.loads((out / f"measure-{cfg}.json").read_text())
        lr, ex = res["long_run"], res["extras"]
        assert [x["m"] for x in res["rows"]] == [1, 2] and [o["m"] for o in res["optimizer_steps"]] == [2]
        assert lr["outcome"] == "ok" and lr["m"] == 2 and lr["long_steps_run"] == 3 and not lr["stopped_by_budget"]
        assert lr["long_budget_s"] == 600 and lr["checkpoint"]["ckpt_bytes"] > 0 and lr["checkpoint"]["model_bytes"] > 0
        assert ex["slice"]["frames"] > 0 and ex["params"]["total"] > 0 and "line" in ex, ex
        print(f"A {cfg}: sweep m 1, 2 ok; global-batch step at 2; long run {lr['long_steps_run']} steps at m 2 "
              f"(budget {lr['long_budget_s']} s), checkpoint {lr['checkpoint']['ckpt_bytes']} B written in "
              f"{lr['checkpoint']['ckpt_write_s']:.2f} s; extras keys {sorted(ex)}")
    rows = [json.loads(x) for x in (out / "infer" / "rows.jsonl").read_text().splitlines()]
    ok = [x for x in rows if x["outcome"] == "ok"]
    assert {x["batch"] for x in ok} == {1, 4, 8, 16} and all(x["layers"] == 16 and x["blocks"] == "0-15" for x in rows)
    # on a CPU only fp32 eager can run: CUDA graphs need CUDA, and the bf16-cast model meets fp32 inputs because
    # Policy.act turns autocast off on CPU (full_depth_infer.py docstring; on CUDA all 24 fd-run1 rows were ok)
    assert {(x["config"], x["weights"], x["path"]) for x in ok} == {(c, "fp32", "eager") for c in ("none", "dinov3")}
    assert len(rows) == 32 and all(x["outcome"] == "error" for x in rows if x not in ok)
    n_res = len((out / "RESULTS.sha256").read_text().splitlines())
    print(f"A: exit 0, MEASURE_DONE, exit codes {codes}, {dt:.0f} s; inference {len(rows)} rows ({len(ok)} ok: fp32 eager; "
          f"the cuda_graph and bf16 rows are recorded errors on a CPU, as designed), layers 16, blocks 0-15; RESULTS.sha256 {n_res} files")

    # B: the training step's time limit (soft_at), the long run unbounded so the limit is what ends it
    (fd / "soft_at").write_text(f"{int(time.time()) + 5 + 75}\n")
    rB, dtB, outB = run(fd, env_for(root, sl, wan, fd, b, INFER_RESERVE_S="5", LONG_BUDGET_S="0",
                                    TRAIN_EXTRA=env_for(root, sl, wan, fd, b)["TRAIN_EXTRA"].replace(
                                        "--long-steps 3", "--long-steps 100000")), "dry-b")
    codesB = (outB / "exit-codes.txt").read_text().split()
    log = (fd / "logs" / "measure.log").read_text()
    assert codesB[:2] == ["train", "124"] and codesB[2:] == ["infer", "0"], rB.stdout[-4000:]
    assert (fd / "MEASURE_FAILED").exists() and "training limit" in log
    kept = sorted(p.name for p in outB.glob("measure-*.json"))
    print(f"B: training limit about 75 s cut the unbounded long run (train exit 124), inference still ran (exit 0), "
          f"MEASURE_FAILED as designed, {dtB:.0f} s; result files kept: {kept}")
    (fd / "soft_at").unlink()

    # refusals: the real (cuda) path takes none of the dry-run switches; stage_wan's test pins need the dry-run flag
    for k in ("TEST_PINS", "SKIP_PREFLIGHT", "TRAIN_EXTRA", "INFER_EXTRA"):
        e = {kk: v for kk, v in env_for(root, sl, wan, fd, b, DEVICE="cuda").items()
             if kk not in ("FD16_DRY_RUN", "TEST_PINS", "SKIP_PREFLIGHT", "TRAIN_EXTRA", "INFER_EXTRA") or kk == k}
        rr, _, _ = run(fd, e, f"refuse-{k.lower()}", timeout=60)
        assert rr.returncode == 10 and "dry-run switch" in rr.stdout, (k, rr.stdout)
    e = env_for(root, sl, wan, fd, b)
    e.pop("FD16_DRY_RUN")
    rr, _, _ = run(fd, e, "refuse-cpu", timeout=60)
    assert rr.returncode == 10 and "without FD16_DRY_RUN" in rr.stdout
    e = {k: v for k, v in os.environ.items() if k != "FD16_DRY_RUN"}
    rr = subprocess.run([sys.executable, str(HERE / "stage_wan.py"), "--out", str(wan), "--check-only", "--test-pins",
                         str(root / "test-pins.json")], env=e, capture_output=True, text=True)
    assert rr.returncode == 2 and "REFUSED" in rr.stdout
    print("refusals: DEVICE=cuda with any one of TEST_PINS, SKIP_PREFLIGHT, TRAIN_EXTRA, INFER_EXTRA set: exit 10; "
          "DEVICE=cpu without FD16_DRY_RUN=1: exit 10; stage_wan.py --test-pins without FD16_DRY_RUN=1: exit 2")
    print("DRY RUN OK")


COMMIT = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()

if __name__ == "__main__":
    main(sys.argv[1])

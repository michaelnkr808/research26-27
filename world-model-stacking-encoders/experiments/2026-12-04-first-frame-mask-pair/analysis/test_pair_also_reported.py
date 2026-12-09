"""Checks for pair_also_reported.py on synthetic records (no real outcome is read). Run: python3.11 -I test_pair_also_reported.py"""
import contextlib, io, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pair_also_reported as A


def write(root, mask, kind, name, wins, n=10, seeds=A.SEEDS, dup=False, prefix=None):
    """wins[k] successes out of n episodes for pass k; half the episodes in suite a / category X, half in b / Y."""
    cfg = A.NAMES[name]
    prefix = prefix or ("afm-" if mask == "first-frame" else "pairings-")
    d = Path(root) / mask / kind / name; d.mkdir(parents=True)
    with open(d / "r.jsonl", "w") as f, open(d / "r.errors.jsonl", "w") as e:
        e.write("not json, must be skipped\n")
        for s, w in zip(seeds, wins):
            for i in range(n):
                r = {"benchmark": A.BENCH[kind], "suite": "a" if i < n // 2 else "b", "episode_id": i, "config": cfg, "train_seed": 0,
                     "eval_seed": s, "success": int(i < w), "checkpoint": f"/mnt/runs/runs/{prefix}{cfg.replace('+', '-')}-s0",
                     "category": "X" if i < n // 2 else "Y"}
                f.write(json.dumps(r) + "\n")
                if dup and i == 0:
                    f.write(json.dumps(r) + "\n")
    return f"{name}={d}"


def run(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        A.main(args)
    return buf.getvalue()


with tempfile.TemporaryDirectory() as t:
    log = Path(t) / "train.log"
    log.write_text('noise\n[train     10s] {"step": 5, "loss": 9.0, "loss/action": 1.0}\n{"step": 6, "loss": 8.0}\n'
                   '[train     20s] {"step": 7, "loss": 2.5, "loss/vae": 0.5, "loss/action": 0.25, "lr": 0.1}\n')
    out = run(["--clean", write(t, "first-frame", "clean", "pair", (9, 8, 7)),
               "--lp", write(t, "first-frame", "lp", "pair", (6, 4, 2)), "--lp", write(t, "first-frame", "lp", "dinov3", (5, 5, 5)),
               "--joint-clean", write(t, "joint", "clean", "pair", (5,), seeds=(41,)),
               "--joint-lp", write(t, "joint", "lp", "pair", (3, 3, 3)), "--joint-lp", write(t, "joint", "lp", "dinov3", (1, 2, 3)),
               "--train-log", f"x={log}"])
    L = out.splitlines()
    has = lambda s: any(s in l for l in L) or sys.exit(f"missing line: {s}\n{out}")
    assert all(l.endswith(A.TAG) for l in L), "every line carries the tag"
    # pair LIBERO-Plus: 60, 40, 20 -> mean 40, population SD sqrt(800/3) = 16.330, sample SD 20
    has("first-frame lp pair: records 30; pass 41 60.000, 42 40.000, 43 20.000; mean 40.000; SD over passes 16.330 (population), 20.000 (sample), not training-seed noise")
    # suite a holds episodes 0..4: wins 6 -> 5/5; 4 -> 4/5; 2 -> 2/5; suite b: 1/5, 0, 0
    has("  first-frame lp pair suite a: pass 41 100.000, 42 80.000, 43 40.000; mean 73.333; records per pass 5, 5, 5")
    has("  first-frame lp pair category Y: pass 41 20.000, 42 0.000, 43 0.000; mean 6.667; records per pass 5, 5, 5")
    assert not any("category" in l and " clean " in l for l in L), "no category lines for clean LIBERO"
    has("joint clean pair: records 10; pass 41 50.000; mean 50.000; one pass, no SD")
    # clean pair 90, 80, 70 (mean 80) against the one joint pass 50
    has("first-frame minus joint, clean pair: per pass 41 40.000; mean over first-frame passes 80.000 minus mean over joint passes 50.000 (1 joint pass) = 30.000")
    has("first-frame minus joint, lp pair: per pass 41 30.000, 42 10.000, 43 -10.000; mean over first-frame passes 40.000 minus mean over joint passes 30.000 (3 joint passes) = 10.000")
    has("LIBERO-Plus d(pair - dinov3), first-frame mask = -10.000; per pass 41 10.000, 42 -10.000, 43 -30.000")
    has("LIBERO-Plus d(pair - dinov3), joint mask = 10.000; per pass 41 20.000, 42 10.000, 43 0.000")
    assert not any("d(pair - c-radiov4)" in l for l in L), "no line for a member that was not given"
    has("training log x, last [train line: step 7, loss 2.5, loss/vae 0.5, loss/action 0.25 (one logged step, not an average)")

for bad, why in ((dict(dup=True), "recorded twice"), (dict(prefix="pairings-"), "in the folder of pair")):
    with tempfile.TemporaryDirectory() as t:
        try:
            run(["--lp", write(t, "first-frame", "lp", "pair", (1, 1, 1), **bad)])
        except SystemExit as e:
            assert why in str(e), e
        else:
            sys.exit(f"no stop for {bad}")
print("test_pair_also_reported: all checks passed")

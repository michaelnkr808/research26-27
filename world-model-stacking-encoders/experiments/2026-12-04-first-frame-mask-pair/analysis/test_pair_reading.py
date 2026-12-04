"""Checks for pair_reading.py on synthetic records (no real outcome is read). Run: python3.11 -I test_pair_reading.py
Each scenario writes fake records for the four checkpoints with chosen per-pass success counts and checks the printed case
or the reason no case is printed."""
import io, json, sys, tempfile, contextlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pair_reading as R

CK = sorted(R.expected_keys("clean")); LK = sorted(R.expected_keys("lp"))
CFG = R.NAMES


def write(root, kind, name, rates, drop=0):
    keys = CK if kind == "clean" else LK
    d = Path(root) / kind / name; d.mkdir(parents=True)
    with open(d / "r.jsonl", "w") as f:
        for s, rate in zip(R.SEEDS, rates):
            n = len(keys) - (drop if s == 41 else 0)
            w = round(rate / 100 * n)
            for i, (su, ep) in enumerate(keys[:n]):
                f.write(json.dumps({"benchmark": R.BENCH[kind], "suite": su, "episode_id": ep, "config": CFG[name],
                                    "train_seed": 0, "eval_seed": s, "success": int(i < w),
                                    "checkpoint": f"/mnt/runs/runs/afm-{CFG[name].replace('+', '-')}-s0"}) + "\n")
    return f"{name}={d}"


def run(clean, lp, extra=(), drop=None):
    with tempfile.TemporaryDirectory() as t:
        args = []
        for name, rates in clean.items():
            args += ["--clean", write(t, "clean", name, rates, (drop or {}).get(("clean", name), 0))]
        for name, rates in lp.items():
            args += ["--lp", write(t, "lp", name, rates, (drop or {}).get(("lp", name), 0))]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rep = R.main(args + list(extra))
        return rep, buf.getvalue()


CLEAN = {"pair": (90, 91, 92), "dinov3": (92, 92, 92), "c-radiov4": (93, 93, 93), "none": (91, 91, 91)}
def lp(pair, d=(45, 45, 45), c=(46, 46, 46), n=(44, 44, 44)):
    return {"pair": pair, "dinov3": d, "c-radiov4": c, "none": n}

rep, o = run(CLEAN, lp((40, 41, 42)))
assert rep["case"]["case"] == "1" and "DINOv3 alone above" in rep["case"]["dinov3_vs_none"], o
rep, o = run(CLEAN, lp((50, 51, 52)))
assert rep["case"]["case"] == "2", o
rep, o = run(CLEAN, lp((40, 41, 50)))          # pass 43 above dinov3 and c-radiov4: passes disagree
assert rep["case"]["case"] == "3" and rep["comparisons"]["d(pair - dinov3)"]["passes_disagree"], o
rep, o = run(CLEAN, lp((45.5, 45.5, 45.5)))     # above dinov3, below c-radiov4: mixed
assert rep["case"]["case"] == "3", o
rep, o = run(CLEAN, lp((40, 41, 42), n=(46, 46, 46)))
assert rep["case"]["case"] == "1" and "not above" in rep["case"]["dinov3_vs_none"], o
rep, o = run(dict(CLEAN, none=(89, 89, 89)), lp((40, 41, 42)))
assert rep["case"] is None and "validity gate" in o, o
rep, o = run(dict(CLEAN, pair=(30, 91, 92)), lp((40, 41, 42)))
assert rep["case"] is None and "G1" in o, o
rep, o = run(dict(CLEAN, pair=(30, 91, 92)), lp((40, 41, 42)), extra=["--g1-no-fault"])
assert rep["case"]["case"] == "1" and "no fault" in o, o
rep, o = run(CLEAN, lp((40, 41, 42)), drop={("clean", "c-radiov4"): 21})
assert rep["case"] is None and "not available: c-radiov4" in o and rep["comparisons"]["d(pair - c-radiov4)"]["label"] is None, o
rep, o = run(CLEAN, lp((40, 41, 42)), drop={("clean", "c-radiov4"): 20})
assert rep["case"]["case"] == "1", o
rep, o = run(CLEAN, lp((40, 41, 42)), drop={("lp", "none"): 101})
assert rep["case"] is None and rep["comparisons"]["d(dinov3 - none)"]["label"] is None, o
import re
assert all(R.TAG in l for l in o.splitlines() if re.search(r"\d+\.\d{3}", l)), o
print("all ok: cases 1, 2, 3 (passes disagree and mixed), DINOv3-against-none line both ways, validity gate, G1 with and "
      "without --g1-no-fault, clean and LIBERO-Plus coverage at the 21 and 101 lines, tag on every number line")

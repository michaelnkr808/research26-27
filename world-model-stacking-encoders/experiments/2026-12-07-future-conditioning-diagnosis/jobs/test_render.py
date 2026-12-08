"""Test of jobs/render.py: the (checkpoint, benchmark, t_d, evaluation seed) cells it will render are exactly the PLAN's
(experiments/2026-12-07-future-conditioning-diagnosis/PLAN.md, Part A "Cells", written out below from the PLAN text, not
from render.py), and every derivation still matches its template. Renders into a temporary folder only.
Run (Mac): python jobs/test_render.py   (from the experiment folder)
"""
import contextlib
import io
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render as R  # noqa: E402

WAVE1 = ("none", "dinov3", "c-radiov4")
PAIR = "dinov3+c-radiov4"
S3 = (41, 42, 43)
# PLAN Part A "Cells": 1. LIBERO-Plus t_d 1, seeds 41-43 (one Job holds the three passes), wave 1; 2. clean t_d 1 seeds
# 41-43 and clean t_d K seeds 42 and 43, wave 1; 3. clean t_d 5 and 8 seeds 41-43, wave 1; 4. the pair: LIBERO-Plus t_d 1
# (3 passes), clean t_d 1 (3 passes), clean t_d K seeds 42 and 43.
PLAN_CELLS = set()
for c in WAVE1:
    PLAN_CELLS |= {(c, "lp", 1, s) for s in S3}
    PLAN_CELLS |= {(c, "clean", t, s) for t in (1, 5, 8) for s in S3} | {(c, "clean", 10, s) for s in (42, 43)}
PLAN_CELLS |= {(PAIR, "lp", 1, s) for s in S3} | {(PAIR, "clean", 1, s) for s in S3} | \
    {(PAIR, "clean", 10, s) for s in (42, 43)}


def run(args, out):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            return R.render(args + ["--out-dir", out])
    except SystemExit as e:
        return 1 if e.code not in (0, None) else 0


def test_accepted_cells_equal_plan():
    accepted = set()
    with tempfile.TemporaryDirectory() as t:
        for c in R.CONFIGS:
            for td in range(0, 12):
                if run(["lp", c, "--t-d", str(td)], t) == 0:                     # one Job, passes 41-43
                    accepted |= {(c, "lp", td, s) for s in S3}
                for s in (40, 41, 42, 43, 44):
                    if run(["lp", c, str(s), "--t-d", str(td)], t) == 0:
                        accepted.add((c, "lp-with-seed", td, s))
                    if run(["clean", c, str(s), "--t-d", str(td)], t) == 0:
                        accepted.add((c, "clean", td, s))
                if run(["clean", c, "41"], t) == 0:
                    accepted.add((c, "clean", None, 41))
        assert run(["lp", "siglip2", "--t-d", "1"], t) != 0 and run(["clean", "siglip2", "41", "--t-d", "1"], t) != 0
    extra, missing = accepted - PLAN_CELLS, PLAN_CELLS - accepted
    assert not extra and not missing, (sorted(extra, key=str), sorted(missing, key=str))
    print(f"render.py accepts exactly the PLAN's {len(PLAN_CELLS)} (checkpoint, benchmark, t_d, seed) cells")


def test_derivations_match():
    with tempfile.TemporaryDirectory() as t:
        assert run(["derive"], t) == 0
        assert run(["smoke", "dinov3"], t) == 0 and run(["partb"], t) == 0 and run(["partb", "--mode", "dryrun"], t) == 0


if __name__ == "__main__":
    test_accepted_cells_equal_plan()
    test_derivations_match()
    print("all ok")

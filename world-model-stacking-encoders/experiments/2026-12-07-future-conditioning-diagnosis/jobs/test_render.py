"""Test of jobs/render.py: the (checkpoint, benchmark, t_d, evaluation seed) cells it will render are exactly the PLAN's
(experiments/2026-12-07-future-conditioning-diagnosis/PLAN.md, Part A "Cells", written out below from the PLAN text, not
from render.py), and every derivation still matches its template. The clean Job: against the Job rendered at CLEAN_COMMIT (what the
finished clean shards ran) only the way the code arrives and the TTL differ; its init script and hash check run here
against a local clone; NRP's preflight and compute/code_from_git.py check pass on every cell. The tests that read
clean_pod.sh from a commit use the last commit that changed it, so run them after committing it. Renders into a temporary
folder only.
Run (Mac): python jobs/test_render.py   (from the experiment folder)
"""
import contextlib
import io
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render as R  # noqa: E402
import test_code_from_git as TG  # noqa: E402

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


def clean_cells():
    return sorted((c, t, s) for c, kind, t, s in PLAN_CELLS if kind == "clean")


def script_commit():
    return subprocess.check_output(["git", "-C", str(R.REPO), "log", "-1", "--format=%H", "--", R.POD_SCRIPT_PATH],
                                   text=True).strip()


def rendered(c, t, s, out, *more):
    assert run(["clean", c, str(s), "--t-d", str(t), *more], out) == 0, (c, t, s, more)
    return Path(out) / f"job-clean-{R.cfgk(c)}-s0-td{t}-e{s}.yaml"


def test_code_is_the_finished_shards_code():
    assert R.CLEAN_COMMIT == "3d2a1cb5ba7b7c33ea3a84526ba980be4d37d178" and len(R.EVAL_KEYS) == 11
    template = (R.MASK_JOBS / "job-clean-eval.template.yaml").read_text()
    assert (HERE / R.POD_SCRIPT).read_text() == R.derive_clean(template)[1]
    folders = [f"{R.DIR}/experiments/{e}/jobs" for e in ("2026-12-07-future-conditioning-diagnosis",
                                                         "2026-11-30-action-first-frame-mask",
                                                         "2026-11-15-pretrained-start-pairings")]
    commit = script_commit()
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        subprocess.check_call(["git", "init", "-q", str(t / "old")])
        tar = subprocess.run(["git", "-C", str(R.REPO), "archive", R.CLEAN_COMMIT, *folders], capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", str(t / "old")], input=tar.stdout, check=True)
        for c, td, s in clean_cells():
            r = subprocess.run([sys.executable, str(t / "old" / folders[0] / "render.py"), "clean", c, str(s), "--t-d", str(td),
                                "--out-dir", str(t / "before")], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            now = rendered(c, td, s, str(t / "now"), "--script-commit", commit)
            old, new = (yaml.safe_load(p.read_text()) for p in (t / "before" / now.name, now))
            assert old["spec"].pop("ttlSecondsAfterFinished") == 86400
            assert new["spec"].pop("ttlSecondsAfterFinished") == 604800
            po, pn = old["spec"]["template"]["spec"], new["spec"]["template"]["spec"]
            pn.pop("initContainers")
            mo, mn = po["containers"][0], pn["containers"][0]
            before, after = mo.pop("args")[0].splitlines(), (HERE / R.POD_SCRIPT).read_text().splitlines()
            assert mn.pop("args")[0].splitlines()[-1] == f"exec bash /src/{R.POD_SCRIPT}"
            i = next(k for k, l in enumerate(before) if l.startswith('echo "/src = ConfigMap'))
            j = next(k for k, l in enumerate(before) if l.startswith(') || { echo "ABORT: a /src key differs'))
            assert before[:i] == after[:i] and before[j + 1:] == after[i + 2:]
            assert mo["env"].pop(0) == {"name": "SRC_GIT_COMMIT", "value": "FILL_AT_SUBMIT"}
            head = [mn["env"].pop(0) for _ in range(3)]
            assert [e["name"] for e in head] == ["SRC_GIT_COMMIT", "SCRIPT_GIT_COMMIT", "CODE_SHA256"]
            assert head[0]["value"] == R.CLEAN_COMMIT and head[1]["value"] == commit
            mo["volumeMounts"].remove({"name": "src", "mountPath": "/src", "readOnly": True})
            mn["volumeMounts"].remove({"name": "code", "mountPath": "/src", "subPath": "src", "readOnly": True})
            po["volumes"].remove({"name": "src", "configMap": {"name": "stacking-encoders-fcd-eval-src"}})
            pn["volumes"].remove({"name": "code", "emptyDir": {"sizeLimit": "1Gi"}})
            assert old == new, (c, td, s)
    print(f"{len(clean_cells())} clean Jobs: against the render of {R.CLEAN_COMMIT[:8]} only the init container, the /src mount, the "
          f"/src hash lines of the script (its lines {i + 1} to {j + 1}), three env values and the TTL differ")


def test_checkout_and_hash_check():
    commit = script_commit()
    with tempfile.TemporaryDirectory() as t:
        doc = yaml.safe_load(rendered("dinov3", 1, 41, t, "--script-commit", commit).read_text())
    expect = {k: R.G.git_show(R.CLEAN_COMMIT, f"{R.SRC}/{k}") for k in R.EVAL_KEYS}
    expect[R.POD_SCRIPT] = (HERE / R.POD_SCRIPT).read_bytes()
    TG.exercise(doc, R.POD_SCRIPT, expect)
    print("the init script puts the 11 files of the code commit and clean_pod.sh into /src; an unknown commit fails; a changed, "
          "an extra or a missing file exits 19 before the pod script")


def test_refusals():
    commit = script_commit()
    with tempfile.TemporaryDirectory() as t:
        for args in (["lp", "none", "--t-d", "1"], ["smoke", "dinov3"], ["partb"], ["clean", "none", "41", "--t-d", "1"]):
            assert run(args + ["--commit", commit], t) != 0, args
            if args[0] != "clean":
                assert run(args + ["--script-commit", commit], t) != 0, args
        for bad in (commit[:39], "0" * 40, R.CLEAN_COMMIT):
            assert run(["clean", "none", "41", "--t-d", "1", "--script-commit", bad], t) != 0, bad
        for args in (["lp", "none", "--t-d", "1"], ["smoke", "dinov3"], ["partb"], ["clean", "none", "41", "--t-d", "1"]):
            assert run(args, t) == 0
        for p in Path(t).glob("*.yaml"):
            assert R.G.problems(p.read_text()), p.name
    print("--commit is refused for every kind and --script-commit for all but clean; what lp, smoke, partb and an unpinned clean "
          "render is refused by compute/code_from_git.py check")


def test_nrp_preflight():
    found = sorted((Path.home() / ".claude/plugins/cache/sdsc-marketplace/nrp-nautilus").glob(
        "*/skills/nrp/scripts/nrp_preflight.py"))
    assert found, "NRP's preflight is not installed: claude plugin install nrp-nautilus@sdsc-marketplace"
    with tempfile.TemporaryDirectory() as t:
        for c, td, s in clean_cells():
            p = rendered(c, td, s, t, "--script-commit", script_commit())
            assert R.G.problems(p.read_text()) == [], p.name
            r = subprocess.run([sys.executable, str(found[-1]), str(p)], capture_output=True, text=True)
            assert r.returncode == 0 and r.stdout.splitlines()[-1] == "RESULT=ok", (r.stdout, r.stderr)
            print(f"nrp_preflight {found[-1].parents[3].name} {p.name}: {' | '.join(r.stdout.splitlines())}")


if __name__ == "__main__":
    test_accepted_cells_equal_plan()
    test_derivations_match()
    test_code_is_the_finished_shards_code()
    test_checkout_and_hash_check()
    test_refusals()
    test_nrp_preflight()
    print("all ok")

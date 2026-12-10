"""Mac dry run of split_check.sh (the two-card check's in-pod driver) on cpu,cpu, through the real src scripts.

Run with the training venv (torch, Fast-WAM 7faa711):
  <venv>/bin/python test_split_check_mac.py

What it does: copies the 11 ConfigMap keys (render_split_check.KEYS, from the working tree) into a /src stand-in, builds
a tiny made-up cache in the slice's layout (meta, vae, dinov3, t5, MANIFEST.sha256; test_proxy_wam.fake_cache) and a
tiny Wan folder (test_pretrained_sizing.fake_wan, 4 blocks), and runs the driver under /bin/bash with
SPLIT_CHECK_DRY_RUN=1: 4 layers split 2 | 2 in both parts, micro-batch 4 of a global batch of 8, the model sizes of
test_pretrained_sizing.TINY. Every part 1 command line runs (the state, A1 A2 A3 S1 S2, the four resume runs, the
model.pt check, the verdict, the straight trainer run and both resume legs with their compares) and part 2's launcher
in split mode (sweep 1,2, the global-batch step, 2 timed steps, checkpoint written and deleted).

  1. the full dry run: exit 0, every check line passes, every expected check is there, each command's log exists, the
     FILE blocks' sha256 equal the files, SUMMARY and the exit line printed, pod-local work deleted
  2. a broken copy of the driver (one wrong trainer flag, one wrong path) fails those checks, still runs part 2, and the
     SUMMARY names the part 1 failure first
  3. the guards: dry-run settings refused on a real run, CUDA devices refused on a dry run, an existing results folder
     (exit 11), a slice file that differs from its MANIFEST (exit 13), a Wan file that differs from its pin (exit 13)
"""

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=HERE, text=True).strip())
SRCDIR = ROOT / "world-model-stacking-encoders" / "src"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SRCDIR))
import render_split_check as R  # noqa: E402
from test_pretrained_sizing import fake_wan  # noqa: E402
from test_proxy_wam import fake_cache  # noqa: E402

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
TINY = "--hidden 48 --action-hidden 16 --heads 2 --head-dim 24"
COMMIT = "0" * 40


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_inputs(td):
    src = td / "src"
    src.mkdir()
    for k, p in R.KEYS.items():
        shutil.copy(ROOT / p, src / k)
    slice_ = td / "slice"
    fake_cache(slice_, SUITES, ["dinov3"], np.random.default_rng(0))
    lines = [f"{sha(f)}  {f.relative_to(slice_)}" for f in sorted(slice_.rglob("*")) if f.is_file()]
    (slice_ / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    wan = td / "wan"
    fake_wan(wan, n_blocks=4, split=2)
    pins = td / "wan-pins.txt"
    pins.write_text("\n".join(f"{sha(f)}  {f.name}" for f in sorted(wan.iterdir()) if f.is_file()) + "\n")
    return src, slice_, wan, pins


def env_for(td, src, slice_, wan, pins, res, **over):
    e = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "TMPDIR", "LANG")}
    e["PATH"] = str(Path(sys.executable).parent) + ":" + e.get("PATH", "/usr/bin:/bin")
    e.update(SPLIT_CHECK_DRY_RUN="1", DEVICES="cpu,cpu", KEEP8="0-3", SPLIT8="2", KEEP16="0-3", SPLIT16="2",
             MS16="1,2", M8="4", LONG_STEPS8="4", LONG_STEPS16="2", BUDGET16="600",
             HARNESS_EXTRA=f"{TINY} --global-batch 8 --sanity-batch 4",
             TRAIN_EXTRA=f"{TINY} --global-batch 8 --buffer-episodes 4 --read-threads 2 --assemble-threads 1 --epochs 1",
             WAN_PINS_FILE=str(pins), SKIP_PIP="1", SKIP_CARDS="1", NEED_WORK_GB="0", CONFIGS="dinov3 none",
             PY=sys.executable, SRC=str(src), WORK=str(td / "work"), RES=str(res), SLICE_SRC=str(slice_),
             WAN_SRC=str(wan), SRC_GIT_COMMIT=COMMIT, EXPECT_CARD="cpu", PYTHONPATH=str(src), OMP_NUM_THREADS="1",
             TZ="UTC", PYTHONUNBUFFERED="1")
    e.update(over)
    return e


def run_driver(script, env, timeout=1800):
    p = subprocess.run(["/bin/bash", str(script)], env=env, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def checks_of(res):
    out = {}
    for ln in (Path(res) / "checks.txt").read_text().splitlines():
        name, status = ln.split(" ", 2)[:2]
        out[name] = status
    return out


def expected_checks(configs):
    names = ["pre-cards", "pre-disk", "pre-wan", "pre-slice"]
    for c in configs:
        names += [f"p1-{c}-{x}" for x in ("state", "A1", "S1", "model-check", "RA1split", "RA1one", "RS1split",
                                           "RS1one", "A2", "A3", "S2", "verdict", "resume-compare-A1",
                                           "resume-compare-S1", "train-straight", "train-a-1", "train-a-2",
                                           "trainer-compare-a", "train-b-1", "train-b-2", "trainer-compare-b",
                                           "complete")]
    for c in configs:
        names += [f"p2-{c}-{x}" for x in ("launch", "ckpt-deleted", "complete", "placement", "checkpoint")]
    return names


def file_blocks(log):
    return re.findall(r"^=== FILE (\S+) sha256 ([0-9a-f]{64}) bytes (\d+)$", log, re.M)


def main():
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as t:
        td = Path(t)
        src, slice_, wan, pins = build_inputs(td)
        script = src / "split_check.sh"

        res = td / "results" / "try1"
        rc, log = run_driver(script, env_for(td, src, slice_, wan, pins, res))
        if os.environ.get("KEEP_DRY_LOG"):
            Path(os.environ["KEEP_DRY_LOG"]).write_text(log)
        assert rc == 0, log[-6000:]
        ch = checks_of(res)
        bad = {k: v for k, v in ch.items() if v != "pass"}
        assert not bad, bad
        missing = [n for n in expected_checks(["dinov3", "none"]) if n not in ch]
        assert not missing, missing
        for n in expected_checks(["dinov3", "none"]):
            if n.startswith("p1-") and not n.endswith(("-complete", "-compare-A1", "-compare-S1")):
                assert (res / "logs" / f"{n}.log").exists(), n
            if n.startswith("p1-") and "-compare-" in n:
                assert (res / "logs" / f"{n}.log").exists(), n
        for c in ("dinov3", "none"):
            assert (res / "logs" / f"p2-{c}-launch.log").exists()
            for leg, wanted in (("a", f"resuming from {td}/work/p1/{c}/tr/a/ckpt.pt at step 2"),
                                ("b", f"resuming from {td}/work/p1/{c}/tr/b/ckpt.pt at step 2 on the split layout "
                                      f"cpu,cpu at layer 2")):
                assert wanted in (res / "logs" / f"p1-{c}-train-{leg}-2.log").read_text(), (c, leg)
            recs = sorted(p.name for p in (res / "p1" / c / "records").iterdir())
            assert recs == sorted(f"{n}-record.json" for n in ("A1", "A2", "A3", "S1", "S2", "RA1split", "RA1one",
                                                                "RS1split", "RS1one")), recs
            for f in (f"verdict-{c}.json", f"verdict-table-{c}.txt", "model-check-S1.json", "resume-compare-A1.json",
                      "resume-compare-S1.json", "trainer-compare-a.json", "trainer-compare-b.json"):
                assert (res / "p1" / c / f).exists(), (c, f)
            for f in (f"measure-{c}.json", f"p2-report-{c}.json", f"sanity-{c}.json"):
                assert (res / "p2" / c / f).exists(), (c, f)
            assert not (res / "p2" / c / "ckpt").exists()
        blocks = file_blocks(log)
        assert len(blocks) >= 40, len(blocks)
        for rel, h, n in blocks:
            assert sha(res / rel) == h and (res / rel).stat().st_size == int(n), rel
        names = {b[0] for b in blocks}
        assert {"p1/dinov3/verdict-dinov3.json", "p2/none/p2-report-none.json", "checks.txt"} <= names, names
        s = log.index("=== SUMMARY")
        assert log.index("=== END SUMMARY") > s and "PART 1 FAILED" not in log[s:]
        assert re.search(r"=== exit 0\s*$", log), log[-500:]
        for ph in ("preflight", "setup", "disk", "stage-wan", "stage-slice", "p1-dinov3-state", "p1-none-trainer",
                   "p2-dinov3", "p2-none", "done", "end"):
            assert f"=== PHASE {ph} " in log, ph
        assert (res / "disk-peak.txt").read_text().strip()
        assert not any((td / "work").iterdir()), list((td / "work").iterdir())
        print(f"1. full dry run: exit 0, {len(ch)} checks all pass, {len(blocks)} FILE blocks match their files, "
              f"both resume lines printed, work folder emptied")

        broken = td / "broken"
        broken.mkdir()
        for k in R.KEYS:
            shutil.copy(src / k, broken / k)
        text = script.read_text()
        assert text.count("--stop-after 2") == 1 and text.count("--t5 $SLICE/t5 ") == 1
        text = text.replace("--stop-after 2", "--stop-at 2").replace("--t5 $SLICE/t5 ", "--t5 $SLICE/t5x ")
        (broken / "split_check.sh").write_text(text)
        res2 = td / "results" / "try2"
        rc, log2 = run_driver(broken / "split_check.sh",
                              env_for(td, broken, slice_, wan, pins, res2, CONFIGS="none", MS16="1"))
        assert rc == 1, (rc, log2[-3000:])
        ch2 = checks_of(res2)
        assert ch2["p1-none-train-straight"] == "fail" and ch2["p1-none-train-a-1"] == "fail", ch2
        assert ch2["p1-none-complete"] == "fail" and ch2["p2-none-launch"] == "pass", ch2
        s = log2.index("=== SUMMARY")
        assert log2[s:].splitlines()[1].startswith("PART 1 FAILED"), log2[s:s + 400]
        print("2. broken driver (wrong trainer flag, wrong T5 path): both caught, part 2 still ran, SUMMARY leads "
              "with the part 1 failure, exit 1")

        base = env_for(td, src, slice_, wan, pins, td / "results" / "g")
        real = dict(base, SPLIT_CHECK_DRY_RUN="0")
        rc, out = run_driver(script, real)
        assert rc == 10 and "is set; it is a dry-run setting" in out, (rc, out[-800:])
        rc, out = run_driver(script, dict(base, DEVICES="cuda:0,cuda:1"))
        assert rc == 10 and "non-CUDA" in out, (rc, out[-800:])
        rc, out = run_driver(script, dict(base, RES=str(res)))
        assert rc == 11 and "exists" in out, (rc, out[-800:])
        bad_slice = td / "slice-bad"
        shutil.copytree(slice_, bad_slice)
        victim = sorted((bad_slice / "vae").rglob("*.npy"))[0]
        victim.write_bytes(victim.read_bytes()[:-1] + b"\x00")
        rc, out = run_driver(script, dict(base, RES=str(td / "results" / "g2"), SLICE_SRC=str(bad_slice)))
        assert rc == 13 and "differs from its MANIFEST" in out, (rc, out[-800:])
        bad_pins = td / "pins-bad.txt"
        lines = pins.read_text().splitlines()
        lines[0] = ("0" if lines[0][0] != "0" else "1") + lines[0][1:]
        bad_pins.write_text("\n".join(lines) + "\n")
        rc, out = run_driver(script, dict(base, RES=str(td / "results" / "g3"), WAN_PINS_FILE=str(bad_pins)))
        assert rc == 13 and "differs from its pinned sha256" in out, (rc, out[-800:])
        print("3. guards: dry-run settings on a real run (10), CUDA on a dry run (10), existing results (11), a slice "
              "byte changed (13), a Wan pin changed (13)")

    print("""What this dry run cannot show:
  - anything on CUDA: the two cards, their names and torch totals (pre-cards is skipped), bf16 autocast, the per-card
    memory peaks and fit_per_card (on CPU the launcher has no memory figures, so part 2's fit lines are empty), the
    nvidia-smi sampler and the GPU-use summary, the card-to-card copy check beyond its cpu,cpu no-op
  - the real sizes: 8 and 16 layers of Wan, records of about 14 GB, a 39 GB state, the disk peak, host memory, and
    every time in RUN-two-card-check.md
  - the real inputs: the slice on /mnt/runs, the Wan files and their pins (a made-up pins file is used), setup_env.sh
    and its pip installs (skipped), the image's tools (GNU coreutils there, BSD here)
  - the cluster: the manifest, the ConfigMap mount and its hash check, the deadlines, a TERM from the pod deadline
  - whether the trainer's start, rebuilt by trainer-compare on the straight run's device, equals the real start on
    CUDA (on CPU it is rebuilt on CPU, as the runs were)
ALL MAC DRY-RUN CHECKS PASSED""")
    return 0


if __name__ == "__main__":
    sys.exit(main())

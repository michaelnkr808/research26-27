"""Mac dry run of split_check.sh (the two-card check's in-pod driver) on cpu,cpu, through the real src scripts.

Run with the training venv (torch, Fast-WAM 7faa711):
  <venv>/bin/python test_split_check_mac.py

What it does: copies the 11 ConfigMap keys (render_split_check.KEYS, from the working tree) into a /src stand-in, builds
a tiny made-up cache in the slice's layout (meta, vae, dinov3, t5, MANIFEST.sha256; test_proxy_wam.fake_cache) and a
tiny Wan folder (test_pretrained_sizing.fake_wan, 4 blocks), and runs the driver under /bin/bash with
SPLIT_CHECK_DRY_RUN=1, once per Job (PART=1, PART=2): 4 layers split 2 | 2, micro-batch 4 of a global batch of 8, the
model sizes of test_pretrained_sizing.TINY. Job 1 issues every part 1 command line (the state, A1 A2 A3 S1 S2, the four
resume runs, the model.pt check, the verdict, the straight trainer run and both resume legs with their compares); Job 2
issues part 2's (the launcher in split mode: sweep 1,2, the global-batch step, 2 timed steps, checkpoint written and
deleted; the report and its checks).

  1. Job 1 (PART=1): exit 0, exactly the part 1 checks, all pass, each command's log exists, the FILE blocks' sha256
     equal the files, its own SUMMARY and exit line, no part 2 folder, pod-local work deleted
  2. Job 2 (PART=2): the same for part 2, no part 1 folder
  3. a broken copy of the driver (a wrong trainer flag, a wrong T5 path, a wrong launcher flag): Job 1 fails the trainer
     checks, runs nothing of part 2 and leads its SUMMARY with PART 1 FAILED; Job 2 fails its launcher check
  4. the guards: no PART or PART=3 (exit 10), dry-run settings on a real run (10), CUDA on a dry run (10), an existing
     results folder (11), a slice file that differs from its MANIFEST (13), a Wan file that differs from its pin (13)
"""

import hashlib
import json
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


def expected_checks(part, configs):
    names = ["pre-cards", "pre-disk", "pre-wan", "pre-slice"]
    for c in configs:
        if part == 1:
            names += [f"p1-{c}-{x}" for x in ("state", "A1", "S1", "model-check", "RA1split", "RA1one", "RS1split",
                                               "RS1one", "A2", "A3", "S2", "verdict", "resume-compare-A1",
                                               "resume-compare-S1", "train-straight", "train-a-1", "train-a-2",
                                               "trainer-compare-a", "train-b-1", "train-b-2", "trainer-compare-b",
                                               "complete")]
        else:
            names += [f"p2-{c}-{x}" for x in ("launch", "ckpt-deleted", "complete", "placement", "checkpoint")]
    return names


def file_blocks(log):
    return re.findall(r"^=== FILE (\S+) sha256 ([0-9a-f]{64}) bytes (\d+)$", log, re.M)


def check_common(td, res, log, rc, part):
    assert rc == 0, log[-6000:]
    ch = checks_of(res)
    bad = {k: v for k, v in ch.items() if v != "pass"}
    assert not bad, bad
    want = expected_checks(part, ["dinov3", "none"])
    missing = [n for n in want if n not in ch]
    assert not missing, missing
    assert set(ch) == set(want), sorted(set(ch) ^ set(want))
    assert not (res / f"p{3 - part}").exists(), f"part {part} wrote the other part's folder"
    blocks = file_blocks(log)
    for rel, h, n in blocks:
        assert sha(res / rel) == h and (res / rel).stat().st_size == int(n), rel
    s = log.index("=== SUMMARY")
    assert log.index("=== END SUMMARY") > s and "FAILED" not in log[s:log.index("=== END SUMMARY")]
    assert log[s:].splitlines()[1] == f"Job {part} (part {part}) of the two-card check", log[s:s + 200]
    assert re.search(r"=== exit 0\s*$", log), log[-500:]
    for ph in ("preflight", "setup", "disk", "stage-wan", "stage-slice", "done", "end"):
        assert f"=== PHASE {ph} " in log, ph
    assert (res / "disk-peak.txt").read_text().strip()
    assert not any((td / "work").iterdir()), list((td / "work").iterdir())
    return ch, blocks


def main():
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as t:
        td = Path(t)
        src, slice_, wan, pins = build_inputs(td)
        script = src / "split_check.sh"

        res = td / "results" / "p1"
        rc, log = run_driver(script, env_for(td, src, slice_, wan, pins, res, PART="1"))
        if os.environ.get("KEEP_DRY_LOG"):
            Path(os.environ["KEEP_DRY_LOG"] + ".p1").write_text(log)
        ch, blocks = check_common(td, res, log, rc, 1)
        for n in expected_checks(1, ["dinov3", "none"]):
            if n.startswith("p1-") and not n.endswith("-complete"):
                assert (res / "logs" / f"{n}.log").exists(), n
        for c in ("dinov3", "none"):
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
            assert json.loads((res / "p1" / c / f"verdict-{c}.json").read_text())["steps"] == 5
        assert {"p1/dinov3/verdict-dinov3.json", "p1/none/trainer-compare-b.json", "checks.txt"} <= {b[0] for b in blocks}
        for ph in ("p1-dinov3-state", "p1-dinov3-S1", "p1-none-verdict", "p1-none-trainer"):
            assert f"=== PHASE {ph} " in log, ph
        print(f"1. Job 1 dry run (PART=1): exit 0, {len(ch)} checks all pass (state, A1 A2 A3 S1 S2 with 5 recorded "
              f"steps, four resume runs and their compares, model.pt check, verdict, straight trainer run, both "
              f"resume legs printing their resume line, both trainer compares), {len(blocks)} FILE blocks match, "
              f"no part 2 folder, work folder emptied")

        res = td / "results" / "p2"
        rc, log = run_driver(script, env_for(td, src, slice_, wan, pins, res, PART="2"))
        if os.environ.get("KEEP_DRY_LOG"):
            Path(os.environ["KEEP_DRY_LOG"] + ".p2").write_text(log)
        ch, blocks = check_common(td, res, log, rc, 2)
        for c in ("dinov3", "none"):
            assert (res / "logs" / f"p2-{c}-launch.log").exists()
            for f in (f"measure-{c}.json", f"p2-report-{c}.json", f"sanity-{c}.json", "timed-start.txt"):
                assert (res / "p2" / c / f).exists(), (c, f)
            assert not (res / "p2" / c / "ckpt").exists()
            r = json.loads((res / "p2" / c / f"p2-report-{c}.json").read_text())
            assert r["split"] == {"layer": 2, "devices": ["cpu", "cpu"]}, r["split"]
            assert r["long_run"]["long_steps_run"] == 2 and r["long_run"]["checkpoint"]["kept"] is False
        assert {"p2/dinov3/p2-report-dinov3.json", "p2/none/measure-none.json"} <= {b[0] for b in blocks}
        for ph in ("p2-dinov3", "p2-none"):
            assert f"=== PHASE {ph} " in log, ph
        print(f"2. Job 2 dry run (PART=2): exit 0, {len(ch)} checks all pass (the launcher in split mode for both "
              f"configurations: sweep 1,2, the global-batch step, 2 timed steps, checkpoint written and deleted, "
              f"placement; the report and its checks), {len(blocks)} FILE blocks match, no part 1 folder")

        broken = td / "broken"
        broken.mkdir()
        for k in R.KEYS:
            shutil.copy(src / k, broken / k)
        text = script.read_text()
        assert text.count("--stop-after 2") == 1 and text.count("--t5 $SLICE/t5 ") == 1
        assert text.count("--optstep-every-ok ") == 1
        text = (text.replace("--stop-after 2", "--stop-at 2").replace("--t5 $SLICE/t5 ", "--t5 $SLICE/t5x ")
                .replace("--optstep-every-ok ", "--optstep-every-okay "))
        (broken / "split_check.sh").write_text(text)
        res2 = td / "results" / "broken-p1"
        rc, log2 = run_driver(broken / "split_check.sh",
                              env_for(td, broken, slice_, wan, pins, res2, PART="1", CONFIGS="none"))
        assert rc == 1, (rc, log2[-3000:])
        ch2 = checks_of(res2)
        assert ch2["p1-none-train-straight"] == "fail" and ch2["p1-none-train-a-1"] == "fail", ch2
        assert ch2["p1-none-complete"] == "fail" and not any(k.startswith("p2-") for k in ch2), ch2
        s = log2.index("=== SUMMARY")
        assert log2[s:].splitlines()[1].startswith("PART 1 FAILED (decision item 1; Job 2 is not asked for)"), \
            log2[s:s + 400]
        assert "=== PHASE p2-" not in log2
        res3 = td / "results" / "broken-p2"
        rc, log3 = run_driver(broken / "split_check.sh",
                              env_for(td, broken, slice_, wan, pins, res3, PART="2", CONFIGS="none", MS16="1"))
        assert rc == 1, (rc, log3[-3000:])
        ch3 = checks_of(res3)
        assert ch3["p2-none-launch"] == "fail" and ch3["p2-none-report"] == "fail", ch3
        assert not any(k.startswith("p1-") for k in ch3), ch3
        s = log3.index("=== SUMMARY")
        assert "part 2 none: FAILED" in log3[s:], log3[s:s + 400]
        print("3. broken driver copy (wrong trainer flag and T5 path, wrong launcher flag): Job 1 catches both trainer "
              "faults, runs no part 2, and its SUMMARY leads with PART 1 FAILED; Job 2 catches the launcher flag and "
              "reports part 2 failed; both exit 1")

        base = env_for(td, src, slice_, wan, pins, td / "results" / "g", PART="1")
        rc, out = run_driver(script, {k: v for k, v in base.items() if k != "PART"})
        assert rc == 10 and "PART must be 1 or 2" in out, (rc, out[-800:])
        rc, out = run_driver(script, dict(base, PART="3"))
        assert rc == 10 and "PART must be 1 or 2" in out, (rc, out[-800:])
        rc, out = run_driver(script, dict(base, SPLIT_CHECK_DRY_RUN="0"))
        assert rc == 10 and "is set; it is a dry-run setting" in out, (rc, out[-800:])
        rc, out = run_driver(script, dict(base, DEVICES="cuda:0,cuda:1"))
        assert rc == 10 and "non-CUDA" in out, (rc, out[-800:])
        rc, out = run_driver(script, dict(base, RES=str(td / "results" / "p1")))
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
        rc, out = run_driver(script, dict(base, PART="2", RES=str(td / "results" / "g3"), WAN_PINS_FILE=str(bad_pins)))
        assert rc == 13 and "differs from its pinned sha256" in out, (rc, out[-800:])
        print("4. guards: no PART (10), PART=3 (10), dry-run settings on a real run (10), CUDA on a dry run (10), "
              "existing results (11), a slice byte changed (13), a Wan pin changed (13)")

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

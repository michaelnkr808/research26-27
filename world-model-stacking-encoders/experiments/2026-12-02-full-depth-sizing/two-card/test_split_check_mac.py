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
     results folder (11), a slice file that differs from its MANIFEST (13), a Wan file that differs from its pin (13),
     nvidia-smi hanging past its time limit (22), a malformed EXPECT_PPC (10)
  5. TERM while Job 2's launcher runs: exit 143, its process group stopped, a half-written checkpoint under RES removed

nvidia-smi is a stand-in script (FAKE_NVSMI below: two cards named "cpu", a sampler loop, or a hang) so that the card
check's nvidia-smi path, its time limit and the GPU sampler run here; the torch card read needs CUDA and is skipped.
Job 2's parameter check runs against the tiny model's own counts (tiny_params_per_card), as the pod runs it against
the PLAN's 16-layer counts; p2-report's per-card fit path runs on the dry run's measure file with fit_per_card filled.
"""

import datetime
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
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
FAKE_NVSMI = r'''#!/bin/bash
if [ -n "${FAKE_NVSMI_HANG:-}" ]; then exec sleep 600; fi
case " $* " in
  *" -l "*) while :; do t=$(date -u +"%Y/%m/%d %H:%M:%S.000"); echo "$t, 0, 50 %, 100 MiB"; echo "$t, 1, 40 %, 90 MiB"
            sleep 5; done ;;
  *"--query-gpu=index,name,memory.total,pci.bus_id "*) echo "0, cpu, 0 MiB, 00000000:00:00.0"
                                                     echo "1, cpu, 0 MiB, 00000000:00:01.0" ;;
  *) echo "fake nvidia-smi: unknown arguments $*" >&2; exit 2 ;;
esac
'''
TINY_PPC = []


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
    nvsmi = td / "bin" / "nvidia-smi"
    nvsmi.parent.mkdir()
    nvsmi.write_text(FAKE_NVSMI)
    nvsmi.chmod(0o755)
    TINY_PPC[:] = tiny_params_per_card(slice_)
    return src, slice_, wan, pins


def tiny_params_per_card(slice_, split_layer=2, layers=4):
    """The tiny dinov3 model's parameter elements per card by the PLAN's plan (layer pairs from the split layer on and
    both heads on card 1, the rest on card 0), counted here from the model's own parameter names."""
    import torch
    import proxy_wam as PW
    data = PW.Data(str(slice_), SUITES, PW.config_sources("dinov3"), str(slice_ / "t5"))
    torch.manual_seed(0)
    model = PW.build_model(data.in_dim, "cpu", layers=layers, hidden=48, action_hidden=16, heads=2, head_dim=24)
    n = [0, 0]
    for name, p in model.named_parameters():
        parts = name.split(".")
        second = parts[0] in ("video_expert", "action_expert") and (
            parts[1] == "head" or (parts[1] == "blocks" and int(parts[2]) >= split_layer))
        n[1 if second else 0] += p.numel()
    assert n[0] > 0 and n[1] > 0, n
    return n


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
             TZ="UTC", PYTHONUNBUFFERED="1", NVSMI=str(td / "bin" / "nvidia-smi"),
             EXPECT_PPC=f"dinov3={TINY_PPC[0]},{TINY_PPC[1]}")
    e.update(over)
    return e


def run_driver(script, env, timeout=1800):
    p = subprocess.run(["/bin/bash", str(script)], env=env, capture_output=True, text=True, timeout=timeout,
                       stdin=subprocess.DEVNULL)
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
                                               "model-check-trainer-b", "layouts", "verdict-steps", "trainer-layouts",
                                               "complete")]
        else:
            names += [f"p2-{c}-{x}" for x in ("launch", "ckpt-deleted", "complete", "placement", "checkpoint")]
            if c == "dinov3":
                names.append("p2-dinov3-params-per-card")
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


def p2_report_filled(td, res):
    """p2-report and p2-checks on the dry run's own measure-dinov3.json, with fit_per_card filled as a CUDA run fills
    it (on CPU the harness has no memory figures) and nvidia-smi samples inside and outside the timed window."""
    tools = [sys.executable, str(td / "src" / "split_check_tools.py")]
    d = td / "p2-filled"
    d.mkdir()
    r2 = res / "p2" / "dinov3"
    m = json.loads((r2 / "measure-dinov3.json").read_text())
    assert not (m.get("fit_per_card") or {}).get("by_m"), "the CPU run filled fit_per_card"
    line = 0.9 * 48e9

    def point(p0, p1):
        return {"peak_reserved_bytes": [p0, p1], "line_bytes": [line, line], "margin_bytes": [line - p0, line - p1],
                "above_line": [False, False], "global_batch_oom": False, "fits": True}
    m["fit_per_card"] = {"largest_m_that_fits": 2, "by_m": {"1": point(30e9, 28e9), "2": point(42e9, 36e9)}}
    (d / "measure.json").write_text(json.dumps(m))
    t0 = float((r2 / "timed-start.txt").read_text().split()[0])
    mid = t0 + sum(m["long_run"]["sec_per_opt_step"]["timed"]) / 2

    def stamp(t):
        return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]
    rows = [f"{stamp(mid + i * 0.001)}, {k}, {60 + k} %, 1000 MiB" for i in range(3) for k in (0, 1)]
    rows.append(f"{stamp(t0 - 100)}, 0, 0 %, 0 MiB")
    (d / "gpu.csv").write_text("\n".join(rows) + "\n")
    reports = {}
    for tag, counts in (("right", TINY_PPC), ("wrong", [TINY_PPC[0] + 1, TINY_PPC[1]])):
        out = subprocess.run(tools + ["p2-report", "--measure", str(d / "measure.json"), "--config", "dinov3",
                                      "--gpu-csv", str(d / "gpu.csv"), "--timed-start", str(r2 / "timed-start.txt"),
                                      "--sanity", str(r2 / "sanity-dinov3.json"), "--out", str(d / f"report-{tag}.json"),
                                      "--expect-params-per-card", f"{counts[0]},{counts[1]}"],
                             capture_output=True, text=True)
        assert out.returncode == 0, out.stdout + out.stderr
        out = subprocess.run(tools + ["p2-checks", "--report", str(d / f"report-{tag}.json"), "--config", "dinov3",
                                      "--checks", str(d / f"checks-{tag}.txt")], capture_output=True, text=True)
        assert out.returncode == 0, out.stdout + out.stderr
        reports[tag] = json.loads((d / f"report-{tag}.json").read_text())
    r = reports["right"]
    assert r["fit_per_card"]["2"]["at_risk_under_1_5_gb"] == [True, False], r["fit_per_card"]
    assert abs(r["fit_per_card"]["2"]["margin_gb"][0] - 1.2) < 1e-9 and r["largest_m_that_fits_both_cards"] == 2
    g = r["gpu_utilization_timed_steps"]["per_card"]
    assert g["0"]["samples"] == 3 and g["0"]["mean_percent"] == 60 and g["1"]["mean_percent"] == 61, g
    assert r["params_per_card_equal_expected"] is True and reports["wrong"]["params_per_card_equal_expected"] is False
    assert "p2-dinov3-params-per-card pass" in (d / "checks-right.txt").read_text()
    assert "p2-dinov3-params-per-card fail" in (d / "checks-wrong.txt").read_text()
    print("   p2-report on the dry run's measure-dinov3.json with fit_per_card filled: margins, the under-1.5 GB flag, "
          "the GPU window (samples outside it left out), the parameter check passing on the right counts and failing "
          "on wrong ones")


def term_test(td, script, env):
    """TERM to the driver while Job 2's launcher runs, with a half-written checkpoint under RES: the launcher's
    process group stops, the exit lines print, the checkpoint folder is removed, nothing of the run is left."""
    res = Path(env["RES"])
    log = res / "split-check.log"
    ck = res / "p2" / "none" / "ckpt"
    t_start = time.time()
    with open(td / "term.out", "w") as fo:
        p = subprocess.Popen(["/bin/bash", str(script)], env=env, stdout=fo, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL)
        while True:
            assert time.time() - t_start < 120, "the launcher did not start within 120 s"
            assert p.poll() is None, (td / "term.out").read_text()[-2000:]
            if log.exists() and "=== launcher: " in log.read_text():
                break
            time.sleep(0.2)
        ck.mkdir(parents=True, exist_ok=True)
        (ck / "ckpt-none.pt.tmp").write_bytes(b"\0" * 4096)
        t_term = time.time()
        p.send_signal(signal.SIGTERM)
        rc = p.wait(timeout=150)
        stop_s = time.time() - t_term
    text = log.read_text()
    left = [ln for ln in subprocess.check_output(["ps", "-axo", "pid,command"], text=True).splitlines()
            if str(td) in ln]
    assert rc == 143, (rc, text[-3000:])
    for s in ("=== SIGNAL received", "[stop] stopping the running step, process group", "[stop] the running step ended",
              f"[cleanup] removed {ck}", "=== SUMMARY"):
        assert s in text, (s, text[-3000:])
    assert re.search(r"=== exit 143\s*$", text), text[-500:]
    assert not ck.exists() and not left and not any((td / "work").iterdir()), (ck.exists(), left)
    return time.time() - t_start, stop_s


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
            if n.startswith("p1-") and not n.endswith(("-complete", "-layouts", "-verdict-steps")):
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
                      "resume-compare-S1.json", "trainer-compare-a.json", "trainer-compare-b.json",
                      "model-check-trainer-b.json", "layout-checks.json"):
                assert (res / "p1" / c / f).exists(), (c, f)
            assert json.loads((res / "p1" / c / f"verdict-{c}.json").read_text())["steps"] == 5
            lc = json.loads((res / "p1" / c / "layout-checks.json").read_text())
            assert lc["pass"] and lc["verdict_steps"] == 5 and len(lc["records"]) == 9 and len(lc["trainer"]) == 5, lc
            assert {r["run"]: r["layout_recorded"] for r in lc["records"]}["S2"] == "split", lc
            mc = json.loads((res / "p1" / c / "model-check-trainer-b.json").read_text())
            assert mc["pass"] and mc["strict_load_ok"] and mc["model_pt"].endswith("/tr/b/model.pt"), mc
        assert {"p1/dinov3/verdict-dinov3.json", "p1/none/trainer-compare-b.json", "checks.txt"} <= {b[0] for b in blocks}
        for ph in ("p1-dinov3-state", "p1-dinov3-S1", "p1-none-verdict", "p1-none-trainer"):
            assert f"=== PHASE {ph} " in log, ph
        print(f"1. Job 1 dry run (PART=1): exit 0, {len(ch)} checks all pass (state, A1 A2 A3 S1 S2 with 5 recorded "
              f"steps, four resume runs and their compares, model.pt check, verdict, straight trainer run, both "
              f"resume legs printing their resume line, both trainer compares, the one-card load of leg b's model.pt, "
              f"each run's recorded layout and the verdict's 5 steps), {len(blocks)} FILE blocks match, "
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
            assert f"=== launcher: sweep config={c} m=1 (from Wan)" in log, c
            if c == "dinov3":
                assert r["params_per_card_expected"] == TINY_PPC and r["params_per_card_equal_expected"] is True, r
                assert r["long_run"]["params_per_card"] == TINY_PPC, r["long_run"]
            else:
                assert r["params_per_card_expected"] is None and r["params_per_card_equal_expected"] is None, r
        assert len(re.findall(r"^\[longrun \S+ m=\d+ .*\[longrun\] step 1/", log, re.M)) == 2, \
            "the launcher's lines are not in the driver's log"
        assert {"p2/dinov3/p2-report-dinov3.json", "p2/none/measure-none.json"} <= {b[0] for b in blocks}
        for ph in ("p2-dinov3", "p2-none"):
            assert f"=== PHASE {ph} " in log, ph
        print(f"2. Job 2 dry run (PART=2): exit 0, {len(ch)} checks all pass (the launcher in split mode for both "
              f"configurations: sweep 1,2, the global-batch step, 2 timed steps, checkpoint written and deleted, "
              f"placement; the report and its checks, dinov3's parameters per card against the tiny model's "
              f"{TINY_PPC}), the launcher's lines in the driver's log, {len(blocks)} FILE blocks match, no part 1 folder")
        p2_report_filled(td, res)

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
        t = time.time()
        rc, out = run_driver(script, dict(base, RES=str(td / "results" / "g4"), CARD_TIMEOUT_S="2", FAKE_NVSMI_HANG="1"))
        assert rc == 22 and "nvidia-smi did not answer within 2 s" in out and time.time() - t < 30, (rc, out[-800:])
        rc, out = run_driver(script, dict(base, RES=str(td / "results" / "g5"), EXPECT_PPC="dinov3=12"))
        assert rc == 10 and "EXPECT_PPC must read" in out, (rc, out[-800:])
        print("4. guards: no PART (10), PART=3 (10), dry-run settings on a real run (10), CUDA on a dry run (10), "
              "existing results (11), a slice byte changed (13), a Wan pin changed (13), nvidia-smi hanging past its "
              "time limit (22), a malformed EXPECT_PPC (10)")

        total_s, stop_s = term_test(td, script, env_for(td, src, slice_, wan, pins, td / "results" / "term", PART="2",
                                                         CONFIGS="none", MS16="1"))
        print(f"5. TERM during Job 2's launcher (as the pod deadline sends it): exit 143 {stop_s:.1f} s after the "
              f"signal, the launcher's process group stopped, the exit lines and SUMMARY printed, a half-written "
              f"checkpoint under RES removed, no process of the run left, work folder emptied ({total_s:.0f} s in all)")

    print("""What this dry run cannot show:
  - anything on CUDA: the real nvidia-smi (a stand-in script answers here), the torch card read and EXPECT_CARD
    (skipped), bf16 autocast, the per-card memory peaks the harness writes into fit_per_card (empty on CPU; the
    report's fit path runs on a filled copy), real GPU use, the card-to-card copy check beyond its cpu,cpu no-op
  - the real sizes: 8 and 16 layers of Wan, records of about 14 GB, a 39 GB state, the disk peak, host memory, and
    every time in RUN-two-card-check.md
  - the real inputs: the slice on /mnt/runs, the Wan files and their pins (a made-up pins file is used), setup_env.sh
    and its pip installs (skipped), the image's tools (GNU coreutils there, BSD here)
  - the cluster: the manifest, the ConfigMap mount and its hash check, the deadlines (a TERM is sent here by hand,
    under macOS bash 3.2; the pod runs bash 5), an out-of-memory kill
  - whether the trainer's start, rebuilt by trainer-compare on the straight run's device, equals the real start on
    CUDA (on CPU it is rebuilt on CPU, as the runs were)
ALL MAC DRY-RUN CHECKS PASSED""")
    return 0


if __name__ == "__main__":
    sys.exit(main())

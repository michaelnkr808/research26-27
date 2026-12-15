"""Mac dry run of split_check.sh (the two-card check's in-pod driver) on cpu,cpu, through the real src scripts.

Run with the training venv (torch, Fast-WAM 7faa711):
  <venv>/bin/python test_split_check_mac.py

What it does: copies the 12 ConfigMap keys (render_split_check.KEYS, from the working tree) into a /src stand-in, builds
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
  6 to 18. the re-check (PART=recheck; PLAN.md amendment 2026-12-14), at 8 layers split 4 | 4 (a tiny 8-block Wan folder,
     build_wan8, so that pairs_rule.py's 56 groups exist): 6 both configurations through the primary arm, with P2 failing
     alone on dinov3 (a pass by Sign-off 12 option (ii), the differing tensor listed); 7 a gate failure leading to the
     repeats arm and its trainer item, the nine runs' start hashes equal to the rebuilt start's; 8 a strict run failing after the gate (Outcomes (a)) and the remaining-time check
     before the repeats arm stopping the Job (decision item 8); 9 the trainer fallback, with a hard item (P1) failing;
     10 a remaining-time stop at the first check; 11 the re-check's guards; 12 a non-strict run exiting nonzero
     (decision item 8, no partial verdict, the finished configuration's tables descriptive); 13 S2 raising after S1,
     the primary arm's files moved aside and the repeats arm run to its verdict; 14 the log's worst case (both
     configurations in the repeats arm, gates failing by unequal records, a failing repeats rule, a start-hash
     mismatch), FILEGZ blocks decoded; 15 a state process with no state file; 16 W past its guard (descriptive) and
     the gate tool exiting nonzero; 17 a strict A1 with no checkpoint; 18 a trainer leg's first half with no ckpt.pt

Dry-run-only fault hooks of the re-check (DRY_FAULTS, refused on a real run with exit 10): guard:<cfg>:<run>=<s> sets one
strict run's guard to s seconds; notime:<check> makes one remaining-time check see 0 s left; p2:<cfg> moves one gradient
element of S2's record by one unit in the last place and rewrites its sha256 (split_check_tools.py dry-fault, which also
refuses unless SPLIT_CHECK_DRY_RUN=1); hard:<cfg> changes S1's step-1 batch hash; exit:<run> skips one command the
driver's run() would start and gives it exit 7; raise:<run> skips one strict run in run_g with exit 1; gate:<cfg> moves
one gradient element of A2's record; rule:<cfg> scales one gradient tensor of each repeats S run by 1.01;
starthash:<cfg> changes T3's recorded start hash; nostate:<cfg> and nockpt:<cfg>:<run or leg> remove the state file
or a checkpoint after its process. POD_DEADLINE_S (dry run only) sets the pod limit the remaining-time
checks count against (less the fixed 300 s pod-start allowance).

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


def build_wan8(td):
    """The re-check's Wan folder: 8 blocks, as the 8-layer model pairs_rule.py's groups need (16 block groups of 27)."""
    wan = td / "wan8"
    fake_wan(wan, n_blocks=8, split=4)
    pins = td / "wan8-pins.txt"
    pins.write_text("\n".join(f"{sha(f)}  {f.name}" for f in sorted(wan.iterdir()) if f.is_file()) + "\n")
    return wan, pins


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


def gz_blocks(log):
    """The FILEGZ blocks of a re-check log, decoded: (name, sha256 of the raw bytes, raw size, raw bytes)."""
    import base64
    import gzip
    out = []
    for m in re.finditer(r"^=== FILEGZ (\S+) sha256 ([0-9a-f]{64}) bytes (\d+)\n(.*?)^=== END \1$", log, re.M | re.S):
        out.append((m.group(1), m.group(2), m.group(3), gzip.decompress(base64.b64decode(m.group(4)))))
    return out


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


RC_ENV = dict(PART="recheck", KEEP8="0-7", SPLIT8="4")


def rc_driver(td, src, slice_, wan8, pins8, tag, **over):
    res = td / "results" / tag
    env = env_for(td, src, slice_, wan8, pins8, res, **dict(RC_ENV, **over))
    rc, log = run_driver(src / "split_check.sh", env, timeout=3000)
    if os.environ.get("KEEP_DRY_LOG"):
        Path(os.environ["KEEP_DRY_LOG"] + f".{tag}").write_text(log)
    return res, rc, log


def rc_common(td, res, log, rc, want_rc, head):
    assert rc == want_rc, (rc, log[-6000:])
    blocks = file_blocks(log)
    for rel, h, n in blocks:
        assert sha(res / rel) == h and (res / rel).stat().st_size == int(n), rel
    gz = gz_blocks(log)
    for rel, h, n, raw in gz:
        assert hashlib.sha256(raw).hexdigest() == h == sha(res / rel) and len(raw) == int(n), rel
    names = [b[0] for b in blocks] + [b[0] for b in gz]
    assert len(names) == len(set(names)), "a file printed twice"
    for b in blocks:
        assert int(b[2]) <= 102400 and "/records/" not in b[0] and "pairs-" not in b[0], b
    want = {str(p.relative_to(res)) for p in res.rglob("*") if p.is_file() and p.suffix in (".json", ".txt", ".csv")
            and "/ckpt/" not in str(p)}
    assert want == set(names), sorted(want ^ set(names))
    s = log.index("=== SUMMARY")
    e = log.index("=== END SUMMARY")
    summary = log[s:e]
    assert re.search(r"^driver log: \d+ bytes when this line was printed", summary, re.M), summary[-300:]
    assert summary.splitlines()[1].startswith(head), summary[:400]
    assert re.search(rf"=== exit {want_rc}\s*$", log), log[-500:]
    assert not (res / "p1").exists() and not (res / "p2").exists()
    assert not any((td / "work").iterdir()), list((td / "work").iterdir())
    v = json.loads((res / "recheck-verdict.json").read_text())
    assert {b[0] for b in blocks} >= {"recheck-verdict.json", "summary.txt", "checks.txt", "phases.txt"}, blocks
    return checks_of(res), summary, v, set(names)


def det_mode(rec):
    d = json.loads(Path(rec).read_text())["meta"].get("deterministic")
    return None if d is None else (d["mode"], d["CUBLAS_WORKSPACE_CONFIG"])


def resume_compare_non_finite(td, src):
    def rec(gn, loss=1.0):
        return {"meta": {"layout": "one", "start_params_sha256": "s", "state_file": "f"},
                "steps": [{"step": 1, "loss": loss, "grad_norm_pre_clip": gn, "clip_coef": 1.0, "clip_active": False,
                           "parts": {"action": 0.5}, "batch_sha256": "b", "draws_sha256": "d"}]}
    d = td / "rcnf"
    d.mkdir()
    for n, r in (("fin", rec(2.0)), ("fin2", rec(2.0)), ("inf", rec(float("inf"))), ("nan", rec(float("nan"))),
                 ("nan2", rec(float("nan"))), ("lossnan", rec(2.0, float("nan")))):
        (d / f"{n}.json").write_text(json.dumps(r))

    def call(a, b, out):
        return subprocess.run([sys.executable, str(src / "split_check_tools.py"), "resume-compare", "--resumed",
                               str(d / f"{a}.json"), "--reference", str(d / f"{b}.json"), "--out", str(d / out)],
                              capture_output=True, text=True)
    p = call("fin", "fin2", "ok.json")
    assert p.returncode == 0 and json.loads((d / "ok.json").read_text())["pass"] is True, p.stderr[-800:]
    for i, (a, b, bad, good) in enumerate((("fin", "inf", ["inf"], ["fin"]), ("inf", "fin", ["inf"], ["fin"]),
                                           ("nan", "nan2", ["nan", "nan2"], []), ("lossnan", "fin", ["lossnan"], ["fin"]))):
        p = call(a, b, f"bad{i}.json")
        assert p.returncode != 0 and not (d / f"bad{i}.json").exists(), (a, b, p.returncode, p.stdout[-300:])
        held, clean = p.stderr.split("Runs with none:")
        assert "non-finite" in held and all(str(d / f"{n}.json") in held for n in bad), p.stderr[-800:]
        assert all(str(d / f"{n}.json") in clean and str(d / f"{n}.json") not in held for n in good), p.stderr[-800:]
        assert good or "none" in clean, p.stderr[-800:]
    print("19. resume-compare (the harness item's tool, both arms) refuses a NaN or inf loss, part, gradient norm or clip "
          "coefficient on either side: nonzero exit, nothing written, every run holding one named and the run "
          "holding none listed (an infinite one-card gradient norm used to pass)")


def recheck_more_cases(td, src, slice_, wan8, pins8):
    t0 = time.time()
    res, rc, log = rc_driver(td, src, slice_, wan8, pins8, "rc-m1", CONFIGS="none", DRY_FAULTS="raise:rc-none-S2")
    ch, summ, v, blocks = rc_common(td, res, log, rc, 0, "PART 1 PASSES (Outcomes (d))")
    r = res / "rc" / "none"
    assert "[dry-fault] DRY RUN ONLY: rc-none-S2 is not run and ends with exit 1" in log
    assert v["configs"]["none"]["arm"] == "repeats: Outcomes (a), S2 raised (exit 1)", v["configs"]["none"]
    assert ch["rc-none-pri-model-check-S1"] == "pass" and ch["rc-none-rep-model-check-S1"] == "pass", ch
    assert v["configs"]["none"]["repeats_arm_pass"] is True and ch["rc-none-complete"] == "pass", ch
    for f in ("model-check-S1.json", "records/A1-record.json", "records/S1-record.json", "records/RS1one-record.json"):
        assert (r / "abandoned-primary" / f).exists(), f
    assert (r / "model-check-S1.json").exists() and (r / "rule-none.json").exists()
    assert (r / "gate-none.json").exists() and not (r / "abandoned-primary" / "gate-none.json").exists()
    print("13. re-check, Outcomes (a) after S1: S2 raises (dry-run fault raise:rc-none-S2, a strict run in run_g); "
          "the primary arm's files (records, S1's model.pt check) move to abandoned-primary/ and the repeats arm runs "
          "to its end: exit 0, a pass under the repeats arm")

    res, rc, log = rc_driver(td, src, slice_, wan8, pins8, "rc-worst", CONFIGS="dinov3 none",
                             DRY_FAULTS="gate:dinov3 gate:none rule:dinov3 starthash:none")
    ch, summ, v, blocks = rc_common(td, res, log, rc, 1, "PART 1 FAILED (Outcomes (e)")
    for c in ("dinov3", "none"):
        assert v["configs"][c]["arm"] == "repeats: the gate failed (the three strict record sets differ (gate-%s.json))" % c, v
        assert json.loads((res / "rc" / c / f"gate-{c}.json").read_text())["pass"] is False
    assert v["configs"]["dinov3"]["failing"] == ["rc-dinov3-rep-rule"], v["configs"]["dinov3"]
    assert json.loads((res / "rc" / "dinov3" / "rule-dinov3.json").read_text())["fail"] is True
    assert v["configs"]["none"]["failing"] == ["rc-none-trr-start-hash"], v["configs"]["none"]
    st = json.loads((res / "rc" / "none" / "trainer-start-none.json").read_text())
    assert [Path(x["run"]).name for x in st["runs"] if x["state"] != "equal"] == ["T3"], st["runs"]
    assert "none trainer start T3: mismatch" in summ
    size = (res / "split-check.log").stat().st_size
    assert size < 10 * 2 ** 20, size
    gz = [b for b in gz_blocks(log)]
    assert any(b[0] == "rc/none/pairs-none.json" for b in gz) and any(b[0].endswith("/records/S5-record.json") for b in gz)
    print(f"14. re-check, worst case for the log (both configurations in the repeats arm): both gates fail by unequal "
          f"records (dry-run fault gate:<cfg> moves one gradient element of A2), dinov3's repeats rule fails (rule:dinov3 "
          f"scales one gradient tensor of S1..S5 by 1.01), none's start hash mismatches on T3 (starthash:none): exit 1, "
          f"PART 1 FAILED naming the two; driver log {size} bytes (under 10 MiB), pairs tables and record copies as "
          f"FILEGZ blocks, each decoded and equal to its file")

    res, rc, log = rc_driver(td, src, slice_, wan8, pins8, "rc-nostate", CONFIGS="none", DRY_FAULTS="nostate:none")
    ch, summ, v, blocks = rc_common(td, res, log, rc, 30, "NO VERDICT: decision item 8")
    assert ch["rc-none-state-exit"] == "stop" and "rc-none-state" not in ch, ch
    assert ("rc-none-state ended with exit 0 but wrote no state file, which the next step needs; nothing was compared; "
            "a harness fault to find before any rerun") in summ, summ
    print("15. re-check, a state process that exits 0 and writes no state file (dry-run fault nostate:none): decision "
          "item 8, exit 30, the stop line says it is a harness fault to find before any rerun")

    res, rc, log = rc_driver(td, src, slice_, wan8, pins8, "rc-gatetool", CONFIGS="none",
                             DRY_FAULTS="guard:none:W=1 exit:rc-none-gate")
    ch, summ, v, blocks = rc_common(td, res, log, rc, 30, "NO VERDICT: decision item 8")
    assert ch["rc-none-warnonly"] == "info" and ch["rc-none-gate-exit"] == "stop", ch
    assert "rc-none-warnonly info passed its run guard of 1 s;" in (res / "checks.txt").read_text()
    assert "rc-none-gate" not in ch and "rc-none-arm" not in ch, ch
    print("16. re-check, the warn-only pass past its guard (guard:none:W=1) stays descriptive and the gate runs; the "
          "gate tool exiting nonzero (exit:rc-none-gate) is decision item 8, not a gate failure: exit 30, no arm chosen")

    res, rc, log = rc_driver(td, src, slice_, wan8, pins8, "rc-nockpt-a1", CONFIGS="none", DRY_FAULTS="nockpt:none:A1")
    ch, summ, v, blocks = rc_common(td, res, log, rc, 30, "NO VERDICT: decision item 8")
    assert ch["rc-none-A1-exit"] == "stop" and "rc-none-outcome-a" not in ch, ch
    assert "rc-none-A1 ended with exit 0 but wrote no checkpoint ckpt-none.pt" in summ, summ
    print("17. re-check, strict A1 exits 0 inside its guard but leaves no checkpoint (nockpt:none:A1): decision item 8 "
          "with that cause named, not Outcomes (a)")

    res, rc, log = rc_driver(td, src, slice_, wan8, pins8, "rc-nockpt-leg", CONFIGS="none", DRY_FAULTS="nockpt:none:a")
    ch, summ, v, blocks = rc_common(td, res, log, rc, 30, "NO VERDICT: decision item 8")
    assert ch["rc-none-train-a-1-exit"] == "stop" and "rc-none-outcome-a" not in ch, ch
    assert "rc-none-train-a-1 ended with exit 3 but wrote no ckpt.pt" in summ, summ
    assert ch["rc-none-pri-P1"] == "pass" and v["configs"]["none"].get("descriptive") is True
    print("18. re-check, a trainer leg's first half exits 3 but leaves no ckpt.pt (nockpt:none:a): decision item 8, "
          "exit 30, the configuration's finished tables descriptive")
    print(f"    (cases 13 to 18: {time.time() - t0:.0f} s)")



def recheck_cases(td, src, slice_):
    wan8, pins8 = build_wan8(td)

    res, rc, log = rc_driver(td, src, slice_, wan8, pins8, "rc-primary", CONFIGS="dinov3 none", DRY_FAULTS="p2:dinov3")
    ch, summ, v, blocks = rc_common(td, res, log, rc, 0, "PART 1 PASSES (Outcomes (d))")
    assert v["overall"] == "pass" and all(x["verdict"] == "pass" for x in v["configs"].values()), v
    for c in ("dinov3", "none"):
        r = res / "rc" / c
        assert ch[f"rc-{c}-gate"] == "info" and ch[f"rc-{c}-arm"] == "info", ch
        assert v["configs"][c]["arm"] == "primary: the gate passed", v["configs"][c]
        assert v["configs"][c]["trainer_design"].startswith("primary"), v["configs"][c]
        for n in ("time-arm", "pri-P1", "pri-P3", "pri-harness-A1", "pri-harness-S1", "pri-model-check-S1",
                  "trp-compare-a", "trp-compare-b", "trp-b-steps12", "trp-model-check-b", "trp-resume-line-a",
                  "trp-resume-line-b", "layouts", "trainer-layouts", "complete"):
            assert ch[f"rc-{c}-{n}"] == "pass", (c, n, ch.get(f"rc-{c}-{n}"))
        for f in (f"gate-{c}.json", f"p1-{c}.json", f"p2-{c}.json", f"p3-{c}.json", f"det-warnings-{c}.txt",
                  "resume-compare-A1.json", "resume-compare-S1.json", "trainer-compare-a.json", "trainer-compare-b.json",
                  f"trainer-bitequal-{c}.json", f"trainer-b-steps12-{c}.json", "model-check-S1.json",
                  "model-check-trainer-b.json", "layout-checks.json"):
            assert (r / f).exists(), (c, f)
            assert f"rc/{c}/{f}" in blocks, (c, f)
        assert det_mode(r / "records" / "W-record.json") == ("warn-only", ":4096:8")
        for n in ("A1", "A2", "A3", "S1", "S2", "RA1split", "RS1one"):
            assert det_mode(r / "records" / f"{n}-record.json") == ("strict", ":4096:8"), n
            assert "attention_backend" in json.loads((r / "records" / f"{n}-record.json").read_text())["meta"], n
        assert json.loads((r / "trainer" / "T1-attention-backend-step0.json").read_text())["split"] is False
        assert json.loads((r / "trainer" / "b-attention-backend-step2.json").read_text())["split"] is True
        ab = f"{c} attention backend (inferred from torch's selection rule, not observed): "
        assert ab + "S1 " in summ and ab + "b (step 2) " in summ
    assert ch["rc-dinov3-pri-P2"] == "info" and ch["rc-none-pri-P2"] == "pass", ch
    assert v["configs"]["dinov3"]["p2_failed_alone"] is True and v["configs"]["none"]["p2_failed_alone"] is False
    assert re.search(r"^dinov3 P2 differs: grads \S+: rel L2 \S+, P3 floor 1\.0e-05, within$", summ, re.M), summ
    assert "dinov3: P2 failed alone: a PASS by Sign-off 12 option (ii)" in summ
    assert "[dry-fault] DRY RUN ONLY: gradient" in log
    assert "time: rc-dinov3-A1 " in summ and "disk peak: " in summ and "memory: memory.peak" in summ
    print(f"6. re-check, both configurations through the primary arm (gate, S1 S2 strict, P1 to P3, the harness item, "
          f"the strict trainer item): exit 0, PART 1 PASSES; dinov3 with one S2 gradient moved by one unit in the last "
          f"place (dry-run fault p2:dinov3): P2 fails alone, a pass by Sign-off 12 (ii) with the tensor listed against "
          f"P3's floor; warn-only and strict runs carry their settings and CUBLAS_WORKSPACE_CONFIG; every run's attention "
          f"backend in the SUMMARY; {len(blocks)} FILE blocks match")

    res, rc, log = rc_driver(td, src, slice_, wan8, pins8, "rc-gate", CONFIGS="none", DRY_FAULTS="guard:none:A2=1")
    ch, summ, v, blocks = rc_common(td, res, log, rc, 0, "PART 1 PASSES (Outcomes (d))")
    r = res / "rc" / "none"
    assert v["configs"]["none"]["arm"] == "repeats: the gate failed (A2 passed its run guard of 1 s)", v
    assert "[guard] rc-none-A2 passed its run guard of 1 s" in log
    for n in ("rep-hard", "rep-rule", "rep-harness-A1", "rep-harness-S1", "rep-model-check-S1", "trr-rule",
              "trr-alias", "trr-start-hash", "trr-model-check-b1", "trr-model-check-b2", "trr-resume-line-b2", "layouts",
              "trainer-layouts", "time-repeats", "complete"):
        assert ch[f"rc-none-{n}"] == "pass", (n, ch.get(f"rc-none-{n}"))
    for f in ("hard-none.json", "pairs-none.json", "rule-none.json", "trainer-pairs-none.json", "trainer-rule-none.json",
              "trainer-start-none.json"):
        assert f"rc/none/{f}" in blocks, f
    for n in ("A1", "A5", "S1", "S5", "RA1split", "RS1one"):
        assert det_mode(r / "records" / f"{n}-record.json") is None, n
    assert det_mode(r / "records" / "GA1-record.json") == ("strict", ":4096:8")
    assert not (r / "records" / "GA2-record.json").exists()
    rule = json.loads((r / "rule-none.json").read_text())
    assert rule["n_labellings"] == 252 and rule["n_groups"] == 56, rule["n_labellings"]
    assert "none repeats rule: pass; T_obs" in summ and "section 5 step-1 gradient norm, cross pairs (25)" in summ
    assert v["configs"]["none"]["failing"] == [] and v["configs"]["none"]["repeats_arm_pass"] is True, v["configs"]
    st = json.loads((r / "trainer-start-none.json").read_text())
    assert st["n_tensors"] == 463 and st["start_match_shown"] is True and len(st["runs"]) == 9, st["runs"]
    assert all(x["state"] == "equal" for x in st["runs"]), st["runs"]
    for n in ("T1", "T5", "a1", "b2"):
        assert f"none trainer start {n}: equal" in summ, n
        run_line = re.search(rf"^=== RUN rc-none-train-{n if n.startswith('T') else n + '-1'} .*$", log, re.M)
        assert run_line and " --start-hash " in run_line.group(0) + " ", n
    assert "none: passed under the repeats arm; by Sign-off 13" in summ
    print("7. re-check, gate failure (dry-run fault guard:none:A2=1, A2 stopped at a 1 s guard): the repeats arm with "
          "Job 1's settings (no deterministic flag, no CUBLAS variable): A1 S1 .. A5 S5, the harness item after A1 and "
          "S1, the hard items, pairs_rule.py harness (252 labellings, 56 groups), the harness item with F from the "
          "one-card pairs, five straight trainer runs and legs a and b twice (each with --start-hash), the rebuilt start's "
          "hash equal to the start_params_sha256 in all nine runs' load.json, pairs_rule.py trainer and its alias "
          "item: every item passes, exit 0, a pass under the repeats arm (Sign-off 13)")

    res, rc, log = rc_driver(td, src, slice_, wan8, pins8, "rc-outcome-a", CONFIGS="none",
                             DRY_FAULTS="guard:none:S1=1 notime:rc-none-time-repeats")
    ch, summ, v, blocks = rc_common(td, res, log, rc, 30, "NO VERDICT: decision item 8")
    assert ch["rc-none-outcome-a"] == "info" and ch["rc-none-time-repeats"] == "stop", ch
    assert v["overall"] == "item8" and v["configs"]["none"]["verdict"] == "incomplete", v
    assert "a strict run after the gate: S1 passed its run guard of 1 s" in summ
    assert not any(k.startswith("rc-none-rep-") for k in ch), ch
    assert (res / "rc" / "none" / "abandoned-primary" / "records" / "A1-record.json").exists()
    print("8. re-check, Outcomes (a): S1 stopped at its run guard after the gate passed (dry-run fault guard:none:S1=1); "
          "the primary arm is abandoned, and with the remaining-time check before the repeats arm failing (dry-run "
          "fault notime:rc-none-time-repeats) the Job ends as decision item 8: exit 30, NO VERDICT, no repeats run")

    res, rc, log = rc_driver(td, src, slice_, wan8, pins8, "rc-fallback", CONFIGS="none",
                             DRY_FAULTS="guard:none:T2=1 hard:none")
    ch, summ, v, blocks = rc_common(td, res, log, rc, 1, "PART 1 FAILED (Outcomes (e)")
    r = res / "rc" / "none"
    assert v["configs"]["none"]["failing"] == ["rc-none-pri-P1", "rc-none-pri-P3"], v["configs"]["none"]
    assert ch["rc-none-trr-start-hash"] == "pass", ch
    assert json.loads((r / "p1-none.json").read_text())["failing"] == ["batch"]
    assert v["configs"]["none"]["arm"] == "primary: the gate passed"
    assert v["configs"]["none"]["trainer_design"].startswith("repeats"), v["configs"]["none"]
    assert "strict trainer run T2 passed its run guard of 1 s: only the trainer item falls" in summ
    assert ch["rc-none-time-trainer-fallback"] == "pass" and ch["rc-none-trr-rule"] == "pass", ch
    assert (r / "trainer-rule-none.json").exists() and "[dry-fault] DRY RUN ONLY: step-1 batch hash" in log
    print("9. re-check, trainer fallback: T2 stopped at its run guard (dry-run fault guard:none:T2=1), so only the "
          "trainer item falls to the repeats-arm design after its remaining-time check; with S1's step-1 batch hash "
          "changed (dry-run fault hard:none) P1, a hard item, fails, and P3 with it (p3 fails on a hash mismatch): "
          "PART 1 FAILED naming P1 and P3 (the fallback's start hash passes)")

    res, rc, log = rc_driver(td, src, slice_, wan8, pins8, "rc-time", CONFIGS="dinov3 none", POD_DEADLINE_S="100")
    ch, summ, v, blocks = rc_common(td, res, log, rc, 30, "NO VERDICT: decision item 8")
    assert ch["rc-dinov3-time-arm"] == "stop" and not any(k.startswith("rc-none-") for k in ch), ch
    assert [k for k in ch if k.startswith("rc-dinov3-")] == ["rc-dinov3-state", "rc-dinov3-time-arm"], ch
    assert "=== PHASE rc-dinov3-W " not in log
    assert "s left of the pod's 100 s less 300 s for the pod's start, 3975 needed" in summ + log
    print("10. re-check, remaining-time stop: with a 100 s pod limit (dry run) less the 300 s pod-start allowance, the "
          "check before dinov3's arm finds under 3,975 s left: the driver stops, saves what it has, exit 30, NO VERDICT "
          "(decision item 8)")

    res, rc, log = rc_driver(td, src, slice_, wan8, pins8, "rc-exit", CONFIGS="dinov3 none",
                             DRY_FAULTS="guard:none:A2=1 exit:rc-none-S3")
    ch, summ, v, blocks = rc_common(td, res, log, rc, 30, "NO VERDICT: decision item 8")
    assert v["overall"] == "item8" and ch["rc-none-S3-exit"] == "stop", ch
    assert "stopped: rc-none-S3-exit: rc-none-S3 ended with exit 7" in summ, summ
    assert ch["rc-dinov3-complete"] == "pass" and v["configs"]["dinov3"]["descriptive"] is True, v["configs"]["dinov3"]
    assert summ.splitlines()[3].startswith("no partial verdict"), summ
    assert "dinov3: DESCRIPTIVE (no verdict, item 8); arm: primary" in summ and "PART 1 PASSES" not in summ
    assert not any(s == "fail" for s in ch.values()), ch
    assert ch["rc-none-rep-run-S2"] == "pass" and "rc-none-rep-run-S3" not in ch, ch
    assert "[dry-fault] DRY RUN ONLY: rc-none-S3 is not run" in (res / "stop-rc-none-S3-log-tail.txt").read_text()
    for f in ("rc/dinov3/p1-dinov3.json", "rc/dinov3/p3-dinov3.json", "rc/dinov3/trainer-compare-b.json",
              "rc/none/records/GA1-record.json", "rc/none/model-check-S1.json",
              "stop-rc-none-S3-log-tail.txt"):
        assert f in blocks, f
    print("12. re-check, a non-strict run that exits nonzero: dinov3 finishes the primary arm, then none's gate fails "
          "(guard:none:A2=1) and its repeats run S3 ends with exit 7 (dry-run fault exit:rc-none-S3): decision item 8, "
          "not a fail: exit 30, NO VERDICT, no partial verdict even for dinov3, every table kept and marked "
          "descriptive, the run's name, exit code and last log lines saved")

    resume_compare_non_finite(td, src)
    recheck_more_cases(td, src, slice_, wan8, pins8)

    base = env_for(td, src, slice_, wan8, pins8, td / "results" / "rc-g", **RC_ENV)
    dry_vars = ("DEVICES KEEP8 SPLIT8 KEEP16 SPLIT16 MS16 M8 LONG_STEPS8 LONG_STEPS16 BUDGET16 HARNESS_EXTRA TRAIN_EXTRA "
                "WAN_PINS_FILE SKIP_PIP SKIP_CARDS NEED_WORK_GB CONFIGS NVSMI CARD_TIMEOUT_S TORCH_CARD_TIMEOUT_S "
                "EXPECT_PPC POD_DEADLINE_S DRY_FAULTS").split()
    real = {k: v for k, v in base.items() if k not in dry_vars}
    for k, val in (("DRY_FAULTS", "p2:none"), ("POD_DEADLINE_S", "100")):
        rc, out = run_driver(src / "split_check.sh", dict(real, SPLIT_CHECK_DRY_RUN="0", **{k: val}))
        assert rc == 10 and f"{k} is set; it is a dry-run setting" in out, (k, rc, out[-800:])
    rc, out = run_driver(src / "split_check.sh", dict(base, CUBLAS_WORKSPACE_CONFIG=":4096:8"))
    assert rc == 10 and "CUBLAS_WORKSPACE_CONFIG is set in the driver's environment" in out, (rc, out[-800:])
    p = subprocess.run([sys.executable, str(src / "split_check_tools.py"), "dry-fault", "--kind", "p2", "--record",
                        str(td)], env={k: v for k, v in base.items() if k != "SPLIT_CHECK_DRY_RUN"},
                       capture_output=True, text=True)
    assert p.returncode == 10 and "refused" in p.stdout, (p.returncode, p.stdout, p.stderr)
    print("11. re-check guards: DRY_FAULTS or POD_DEADLINE_S on a real run (10), CUBLAS_WORKSPACE_CONFIG "
          "set for the whole driver (10), the dry-fault tool outside a dry run (10)")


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
        p1s, p2s = text.index("\npart1() {"), text.index("\npart2() {")
        assert text[p1s:p2s].count("--stop-after 2") == 1 and text[p1s:p2s].count("--t5 $SLICE/t5 ") == 1
        assert text.count("--optstep-every-ok ") == 1
        assert text.index("--stop-after 2") > p1s and text.index("--t5 $SLICE/t5 ") > p1s
        text = (text[:p1s] + text[p1s:p2s].replace("--stop-after 2", "--stop-at 2").replace("--t5 $SLICE/t5 ",
                                                                                          "--t5 $SLICE/t5x ")
                + text[p2s:].replace("--optstep-every-ok ", "--optstep-every-okay "))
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

        recheck_cases(td, src, slice_)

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
  - for the re-check: whether strict mode raises on a CUDA op, whether the strict runs repeat bit for bit on the card
    (on CPU they do, so the gate passes unless a fault is injected), the warn-only warnings on CUDA (none on CPU), the
    attention backend (named only on CUDA), the run guards and remaining-time checks against real times (faults and a
    100 s pod limit stand in for them here), the real gap between the pod's start and the container's start (a fixed
    300 s is assumed), whether the start the repeats-arm runs record on CUDA equals the one rebuilt there, a TERM
    during the re-check (the TERM path is tested on Job 2 only), and the kubelet's log rotation
ALL MAC DRY-RUN CHECKS PASSED""")
    return 0


if __name__ == "__main__":
    sys.exit(main())

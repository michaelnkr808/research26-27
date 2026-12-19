"""Mac checks for fit_watch.py (experiments/2026-12-10-sixteen-layer-runs/RUN.md, the FIT stop) against a fake trainer
process that writes step lines in pretrained_train.py's format ('[train %7.0fs] ' + json.dumps of the step record).
Cases: (1) a step line over the line: the trainer is terminated, the stop file exists, the stop line is printed; (2) all
first five at or under it: the trainer runs to its end, the pass line is printed once; (3) the trainer exits before five
step lines: the no-verdict line says the trainer is gone; (4) the watcher is killed mid-run: the trainer runs on to its
end; (5) the log file does not exist yet when the watcher starts; (6) --max-wait-s passes with the trainer alive: the
no-verdict line says it is still alive; (7) an unreadable step record: a watcher-error line, the trainer runs on.
Run from src/: python -m pytest -q test_fit_watch.py   (or python test_fit_watch.py)
"""

import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WATCH = HERE / "fit_watch.py"
TOTAL = 85118156800
LINE = TOTAL * 9 // 10
OK = [74480000000, 74530000000, 74590000000, 74590000000, 74590000000, 74590000000, 74590000000]

FAKE_TRAINER = """import argparse, json, sys, time
p = argparse.ArgumentParser()
p.add_argument("--peaks", default="")
p.add_argument("--delay", type=float, default=0.05)
p.add_argument("--start-delay", type=float, default=0.0)
p.add_argument("--pause-after", type=int, default=-1)
p.add_argument("--pause-s", type=float, default=0.0)
p.add_argument("--tail-s", type=float, default=0.0)
p.add_argument("--bad-record", action="store_true")
p.add_argument("--log", default=None)
a, _ = p.parse_known_args()
time.sleep(a.start_delay)
out = open(a.log, "a") if a.log else sys.stdout
t0 = time.time()
def log(m):
    print(f"[train {time.time() - t0:7.0f}s] {m}", file=out, flush=True)
log("3 episodes, 600 frames, 2 tasks, in_dim 48; plan 21696 optimizer steps of 128, micro-batch 4 x 32")
if a.bad_record:
    log('{"step": 0, "lr": 1e-06, "peak_reserved_bytes": "x"}')
for i, pk in enumerate(int(x) for x in a.peaks.split(",") if x):
    time.sleep(a.delay)
    rec = {"step": i, "lr": 1e-06, "loss": 1.23457, "loss/vae": 1.0, "loss/action": 0.23457, "grad_norm": 0.5,
           "s_step": 8.25, "data_wait_s": 0.001, "peak_reserved_bytes": pk, "micro_batch": 4}
    log(json.dumps(rec))
    if i + 1 == a.pause_after:
        time.sleep(a.pause_s)
time.sleep(a.tail_s)
print("TRAINER DONE", file=out, flush=True)
"""


def write_fake(d):
    p = Path(d) / "fake_trainer.py"
    p.write_text(FAKE_TRAINER)
    return p


def start_trainer(d, log, peaks, *extra):
    proc = subprocess.Popen([sys.executable, str(write_fake(d)), "--log", str(log),
                             "--peaks", ",".join(str(x) for x in peaks), *extra])
    threading.Thread(target=proc.wait, daemon=True).start()
    return proc


def watcher(d, log, pid, *extra):
    return subprocess.Popen([sys.executable, str(WATCH), "--pid", str(pid), "--log", str(log), "--total", str(TOTAL),
                             "--fraction", "0.9", "--count", "5", "--stop-file", str(Path(d) / "fit-stop"),
                             "--verdict-file", str(Path(d) / "fit-verdict"), "--poll-s", "0.05", *extra],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def finish(proc, timeout=30):
    end = time.time() + timeout
    while proc.returncode is None and time.time() < end:
        time.sleep(0.05)
    assert proc.returncode is not None, "process did not end"
    return proc.returncode


def test_1_over_the_line_stops_the_trainer():
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "pod.log"
        tr = start_trainer(d, log, [74480000000, 74530000000, LINE + 1, 74590000000, 74590000000], "--tail-s", "30")
        out = watcher(d, log, tr.pid).communicate(timeout=30)[0]
        assert finish(tr) == -15, tr.returncode
        assert (Path(d) / "fit-stop").exists() and "step line 3" in (Path(d) / "fit-stop").read_text()
        lines = [x for x in out.splitlines() if x.startswith("FIT:")]
        assert len(lines) == 1 and lines[0].startswith("FIT: STOP: step line 3 (step 2)"), out
        assert f"over the line {LINE} B" in lines[0] and "TRAINER DONE" not in log.read_text()


def test_2_pass_trainer_runs_to_its_end():
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "pod.log"
        tr = start_trainer(d, log, OK, "--tail-s", "0.5")
        out = watcher(d, log, tr.pid).communicate(timeout=30)[0]
        assert finish(tr) == 0 and "TRAINER DONE" in log.read_text()
        assert out.count("FIT: pass:") == 1 and len([x for x in out.splitlines() if x.startswith("FIT:")]) == 1, out
        assert "the first 5 step lines" in out and not (Path(d) / "fit-stop").exists()
        assert (Path(d) / "fit-verdict").read_text().startswith("FIT: pass:")


def test_3_trainer_ends_before_five_lines():
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "pod.log"
        tr = start_trainer(d, log, OK[:3])
        out = watcher(d, log, tr.pid).communicate(timeout=30)[0]
        assert finish(tr) == 0
        assert out.strip().startswith("FIT: no verdict: trainer pid") and "is gone (ended) after 3 of 5" in out, out
        assert not (Path(d) / "fit-stop").exists()


def test_4_watcher_killed_mid_run_trainer_runs_on():
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "pod.log"
        tr = start_trainer(d, log, OK, "--pause-after", "2", "--pause-s", "1.5")
        w = watcher(d, log, tr.pid)
        end = time.time() + 20
        while log.read_text().count('"step":') < 2 if log.exists() else True:
            assert time.time() < end
            time.sleep(0.05)
        w.kill()
        w.communicate(timeout=10)
        assert finish(tr) == 0 and "TRAINER DONE" in log.read_text()
        assert not (Path(d) / "fit-stop").exists() and not (Path(d) / "fit-verdict").exists()


def test_5_log_does_not_exist_yet():
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "pod.log"
        tr = start_trainer(d, log, OK, "--start-delay", "1.0")
        w = watcher(d, log, tr.pid)
        time.sleep(0.3)
        assert not log.exists() and w.poll() is None
        out = w.communicate(timeout=30)[0]
        assert finish(tr) == 0 and out.count("FIT: pass:") == 1, out


def test_6_max_wait_with_trainer_alive():
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "pod.log"
        tr = start_trainer(d, log, OK[:2], "--tail-s", "5")
        out = watcher(d, log, tr.pid, "--max-wait-s", "1").communicate(timeout=30)[0]
        assert "FIT: no verdict:" in out and "is still alive" in out and "2 of 5" in out, out
        assert finish(tr) == 0


def test_7_watcher_error_leaves_trainer_running():
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "pod.log"
        tr = start_trainer(d, log, OK, "--bad-record", "--tail-s", "0.5")
        out = watcher(d, log, tr.pid).communicate(timeout=30)[0]
        assert out.strip().startswith("FIT: watcher error: ValueError") and "left running" in out, out
        assert finish(tr) == 0 and "TRAINER DONE" in log.read_text()
        assert not (Path(d) / "fit-verdict").exists()


if __name__ == "__main__":
    for name, f in sorted(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print(f"{name} ok")
    print("all checks passed")

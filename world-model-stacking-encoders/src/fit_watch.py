"""FIT watcher for the sixteen-layer training Jobs (experiments/2026-12-10-sixteen-layer-runs/RUN.md, PLAN difference 2 and
step 6). Started by the Job script beside the trainer; reads the pod's own log file and decides from the first --count
optimizer-step lines the trainer writes there ('[train  Ns] {"step": ..., "peak_reserved_bytes": B, ...}').

Line: floor(--total x --fraction) bytes, --total being torch's total memory of the card (read by the Job script).
Prints exactly one verdict line, also written to --verdict-file when given, and exits 0:
  FIT: pass: ...          the first --count step lines all peak at or under the line;
  FIT: STOP: ...          the first step line over the line: --stop-file is written, then --pid gets SIGTERM;
  FIT: no verdict: ...    the trainer pid ended before --count step lines, or --max-wait-s passed (says whether the pid
                          is still alive);
  FIT: watcher error: ... any exception; the trainer is left running.
"""

import argparse
import json
import os
import re
import signal
import sys
import time
from fractions import Fraction
from pathlib import Path

STEP = re.compile(r"^\[train +[0-9]+s\] (\{\"step\": .*\})\s*$")


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--pid", type=int, required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--total", type=int, required=True)
    p.add_argument("--fraction", default="0.9")
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--stop-file", required=True)
    p.add_argument("--verdict-file", default=None)
    p.add_argument("--poll-s", type=float, default=2.0)
    p.add_argument("--max-wait-s", type=float, default=7200.0)
    return p


def say(line, verdict_file):
    print(line, flush=True)
    if verdict_file:
        Path(verdict_file).write_text(line + "\n")


def watch(a):
    line = int(Fraction(a.total) * Fraction(a.fraction))
    log, pos, rest, n, t0 = Path(a.log), 0, "", 0, time.monotonic()
    while True:
        up = alive(a.pid)
        if log.exists():
            with open(log, "r", errors="replace") as f:
                f.seek(pos)
                chunk = f.read()
                pos = f.tell()
            parts = (rest + chunk).split("\n")
            rest = parts.pop()
            for s in parts:
                m = STEP.match(s)
                if not m:
                    continue
                rec = json.loads(m.group(1))
                peak = int(rec["peak_reserved_bytes"])
                n += 1
                if peak > line:
                    Path(a.stop_file).write_text(f"step line {n} (step {rec['step']}) peak {peak} B > line {line} B\n")
                    os.kill(a.pid, signal.SIGTERM)
                    return say(f"FIT: STOP: step line {n} (step {rec['step']}) peaked at {peak} B, over the line {line} B "
                               f"({a.fraction} x {a.total} B); {a.stop_file} written, SIGTERM sent to pid {a.pid}",
                               a.verdict_file)
                if n >= a.count:
                    return say(f"FIT: pass: the first {n} step lines peaked at or under the line {line} B "
                               f"({a.fraction} x {a.total} B); last: step {rec['step']} at {peak} B", a.verdict_file)
        if not up:
            return say(f"FIT: no verdict: trainer pid {a.pid} is gone (ended) after {n} of {a.count} step lines",
                       a.verdict_file)
        if time.monotonic() - t0 > a.max_wait_s:
            return say(f"FIT: no verdict: {a.max_wait_s:.0f} s passed with {n} of {a.count} step lines; trainer pid "
                       f"{a.pid} is {'still alive' if alive(a.pid) else 'gone'}", a.verdict_file)
        time.sleep(a.poll_s)


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        watch(a)
    except Exception as e:
        print(f"FIT: watcher error: {type(e).__name__}: {e}; the trainer (pid {a.pid}) is left running", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Mac check of proxy_wam.save_ckpt (the checkpoint write pretrained_train.py calls) against SIGTERM
(experiments/2026-12-10-sixteen-layer-runs/RUN.md, opportunistic variant, e). A child process calls the real save_ckpt in
a loop on a state of about 200 MB whose every value equals the step, and records the step of its last completed write in
a marker file. The parent waits until a write is in progress (ckpt.pt.tmp exists), sends SIGTERM after a random short
delay, and checks that ckpt.pt loads and holds one complete write: the marker's step or the one after it, every value of
the model and the AdamW state equal to that step. A leftover ckpt.pt.tmp is allowed. Five fresh children, each killed once.
This is a local disk and a signal to the process, not a pod and not CephFS.
Run from src/: python -m pytest -q test_ckpt_sigterm.py   (or python test_ckpt_sigterm.py)
"""

import os
import random
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

import proxy_wam as P

HERE = Path(__file__).resolve().parent
KILLS = 5
WIDTH = 4096


def child(d):
    d = Path(d)
    torch.manual_seed(0)
    model = torch.nn.Linear(WIDTH, WIDTH, bias=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model(torch.zeros(1, WIDTH)).sum().backward()
    opt.step()
    step = 0
    while True:
        step += 1
        with torch.no_grad():
            model.weight.fill_(float(step))
            for st in opt.state.values():
                st["exp_avg"].fill_(float(step))
                st["exp_avg_sq"].fill_(float(step))
        P.save_ckpt(d / "ckpt.pt", model, opt, step)
        (d / "marker.tmp").write_text(str(step))
        os.replace(d / "marker.tmp", d / "marker")


def marker(d):
    try:
        return int((d / "marker").read_text())
    except (FileNotFoundError, ValueError):
        return 0


def kill_once(d, rng, wait_for):
    proc = subprocess.Popen([sys.executable, str(HERE / "test_ckpt_sigterm.py"), "--child", str(d)])
    try:
        end = time.time() + 60
        while marker(d) < wait_for:
            assert proc.poll() is None and time.time() < end, "child did not complete a write"
            time.sleep(0.005)
        while not (d / "ckpt.pt.tmp").exists():
            assert proc.poll() is None and time.time() < end, "no write seen in progress"
            time.sleep(0.001)
        time.sleep(rng.random() * 0.15)
        in_progress = (d / "ckpt.pt.tmp").exists()
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=30) == -signal.SIGTERM
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    return in_progress


def check(d):
    last = marker(d)
    assert (d / "ckpt.pt").exists()
    state = torch.load(d / "ckpt.pt", map_location="cpu", weights_only=False)
    step = state["step"]
    assert step in (last, last + 1), (step, last)
    assert torch.all(state["model"]["weight"] == float(step))
    for st in state["opt"]["state"].values():
        assert torch.all(st["exp_avg"] == float(step)) and torch.all(st["exp_avg_sq"] == float(step))
    return step, last


def test_sigterm_during_write_keeps_a_complete_checkpoint():
    rng = random.Random(7)
    seen = []
    in_progress = 0
    for i in range(KILLS):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            in_progress += kill_once(d, rng, 1 + i % 3)
            seen.append((check(d), (d / "ckpt.pt.tmp").exists()))
    print(f"{KILLS} kills: (checkpoint step, last marker step, ckpt.pt.tmp left): "
          f"{[(s, m, tmp) for (s, m), tmp in seen]}; tmp file present at the kill in {in_progress}")
    assert in_progress >= 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        child(sys.argv[2])
    else:
        test_sigterm_during_write_keeps_a_complete_checkpoint()
        print("all ok")

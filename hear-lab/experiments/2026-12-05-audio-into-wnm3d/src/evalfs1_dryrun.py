from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent.parent.parent
PY = sys.executable
CFG = EXP / "config-eval-fs1.yaml"
ARCHIVE = ["hear-lab/src", "hear-lab/experiments/2026-12-05-audio-into-wnm3d",
           "hear-lab/experiments/2026-11-21-rung1-wnm3d-baseline", "hear-lab/experiments/2026-11-26-step2-audio-check",
           "hear-lab/experiments/2026-12-03-encoder-check", "hear-lab/experiments/2026-11-29-midasheng-spatial-bringup"]


class Transcript:
    def __init__(self):
        self.lines = []
        self.failures = []

    def say(self, text=""):
        self.lines.append(text)

    def run(self, label, argv, expect, cwd=HERE, keep=12):
        t0 = time.time()
        r = subprocess.run([str(a) for a in argv], cwd=cwd, capture_output=True, text=True)
        out = (r.stdout + r.stderr).strip().splitlines()
        ok = expect(r.returncode, "\n".join(out))
        self.say(f"$ {label}")
        self.say(f"  exit {r.returncode} in {time.time() - t0:.1f} s; {'as expected' if ok else 'NOT AS EXPECTED'}")
        for x in out[-keep:]:
            self.say(f"  | {x}")
        if not ok:
            self.failures.append(label)
        return r


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def confirmed_copy(scratch: Path) -> Path:
    c = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    c["plan_confirmed"] = "2026-12-14"
    c["rental"].update({"machine": "dry-run", "disk_gb": 200, "quote_usd": 0.0, "stop_after_create_h": 0.0})
    p = scratch / "config-eval-fs1-dryrun.yaml"
    p.write_text(yaml.safe_dump(c, sort_keys=False), encoding="utf-8")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="RUN-eval-fs1.md section 0: the Mac dry run")
    ap.add_argument("--main", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scenes-root", type=Path, required=True)
    ap.add_argument("--rlr-root", type=Path, required=True)
    a = ap.parse_args(argv)
    t = Transcript()
    scratch = Path(tempfile.mkdtemp(prefix="evalfs1-dryrun-"))
    me = a.main / "hear-lab/experiments/2026-12-05-audio-into-wnm3d"
    cfg0 = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    dev = me / cfg0["episodes"]["candidates_file"]
    n = int(cfg0["episodes"]["n"])
    mat = a.rlr_root / "RLRAudioPropagationPkg/data/mp3d_material_config.json"
    weights = me / "results/train-fs1/runs/train/model.safetensors"
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=EXP, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", str(EXP)], cwd=EXP, capture_output=True, text=True).stdout
    t.say("RUN-eval-fs1.md section 0, Mac dry run")
    t.say(f"time {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; python {sys.version.split()[0]} ({PY})")
    t.say(f"code: {head} {'with uncommitted changes in the experiment folder' if dirty.strip() else '(clean)'}")
    t.say(f"inputs read from the main checkout (local, gitignored): {cfg0['episodes']['candidates_file']} and train-fs1's final weights")
    t.say("scene files: each scene's structure.json and labels.json (fetch_scene_json.py, InteriorGS at Step 1's pinned revision)")
    t.say("")
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    got = sha256(weights) if weights.exists() else "absent"
    want = cfg["server"]["trained_weights"]["sha256"]
    t.say(f"$ sha256 of {cfg['server']['trained_weights']['file']} in the main checkout")
    t.say(f"  {got}; config {want}; {'equal' if got == want else 'DIFFERENT'}")
    if got != want:
        t.failures.append("weights sha256")
    t.say(f"$ sha256 of the development set file: {sha256(dev)}; config {cfg['episodes']['candidates_sha256']}")
    if sha256(dev) != cfg["episodes"]["candidates_sha256"]:
        t.failures.append("development set sha256")
    got_mat = sha256(mat) if mat.exists() else "absent"
    t.say(f"$ sha256 of the material table: {got_mat}; RUN-stope.md setup pins 77cc3b16f45843b1138020837d4f78aeaf0abda2427f658291b632d84afbb1f4")
    if got_mat != "77cc3b16f45843b1138020837d4f78aeaf0abda2427f658291b632d84afbb1f4":
        t.failures.append("material table sha256")
    t.say("")
    t.run("stope_instruction.py config-diff --config ../config-eval-fs1.yaml --base ../config-eval.yaml",
          [PY, "stope_instruction.py", "config-diff", "--config", CFG, "--base", EXP / "config-eval.yaml"],
          lambda rc, o: rc == 0)
    t.run("stope_instruction.py training-instruction --config ../config-eval-fs1.yaml --train-config ../config-train-fs1.yaml",
          [PY, "stope_instruction.py", "training-instruction", "--config", CFG, "--train-config", EXP / "config-train-fs1.yaml"],
          lambda rc, o: rc == 0)
    t.run("stope_analyze.py --config ../config-eval-fs1.yaml check-config --ids <dev set>   (committed config: refuses while pending)",
          [PY, "stope_analyze.py", "--config", CFG, "check-config", "--ids", dev], lambda rc, o: rc != 0 and ("pending" in o or "not a date" in o))
    t.say("")
    t.say("A temporary copy with plan_confirmed and the rental values filled in (dry-run placeholders, never committed):")
    p = confirmed_copy(scratch)
    t.run(f"stope_analyze.py --config <copy> check-config --ids <dev set> --candidates <dev set>   (the evaluation, {n})",
          [PY, "stope_analyze.py", "--config", p, "check-config", "--ids", dev, "--candidates", dev],
          lambda rc, o: rc == 0 and f"ok: {n} ids" in o)
    ids = [x for x in dev.read_text(encoding="utf-8").split() if x]
    ten = scratch / "recheck_ids.txt"
    ten.write_text("".join(i + "\n" for i in ids[:10]), encoding="utf-8")
    t.run("stope_analyze.py --config <copy> check-config --ids <first 10> --candidates <dev set>   (R-E (a))",
          [PY, "stope_analyze.py", "--config", p, "check-config", "--ids", ten, "--candidates", dev],
          lambda rc, o: rc == 0 and "ok: 10 ids" in o)
    two = scratch / "resume_ids.txt"
    two.write_text("".join(i + "\n" for i in ids[100:102]), encoding="utf-8")
    t.run("stope_analyze.py --config <copy> check-config --ids <2 of them> --subset-of <dev set>   (a resume, rule (b))",
          [PY, "stope_analyze.py", "--config", p, "check-config", "--ids", two, "--subset-of", dev],
          lambda rc, o: rc == 0 and "ok: 2 ids" in o)
    bad = scratch / "short_ids.txt"
    bad.write_text("".join(i + "\n" for i in ids[: n - 1]), encoding="utf-8")
    t.run(f"stope_analyze.py --config <copy> check-config --ids <{n - 1} ids>   (refused)",
          [PY, "stope_analyze.py", "--config", p, "check-config", "--ids", bad], lambda rc, o: rc != 0 and f"{n - 1} ids" in o)
    checked = scratch / "scenes_checked.json"
    t.run(f"stope_audio_service.py --config <copy> check-scenes --ids <dev set> --scenes-root <scene files> --rlr-root <material table>   (the machine's command; every scene must build)",
          [PY, "stope_audio_service.py", "--config", p, "check-scenes", "--ids", dev, "--scenes-root", a.scenes_root,
           "--rlr-root", a.rlr_root, "--out", checked],
          lambda rc, o: rc == 0 and f"{n} of {n} build" in o, keep=2)
    t.run("stope_analyze.py --config <copy> pick --checked <the check above> --out <scratch>/ids.txt",
          [PY, "stope_analyze.py", "--config", p, "pick", "--checked", checked, "--out", scratch / "ids.txt"],
          lambda rc, o: rc == 0 and f"[pick] {n} ids, 0 skipped (ear clipping), 0 other failures; pass True" in o)
    if checked.exists():
        rows = json.loads(checked.read_text(encoding="utf-8"))
        rows[n // 2] = dict(rows[n // 2], ok=False, error="ValueError('ear clipping failed (polygon not simple?)')")
        one_bad = scratch / "scenes_checked_one_bad.json"
        one_bad.write_text(json.dumps(rows), encoding="utf-8")
        t.run("stope_analyze.py --config <copy> pick --checked <the check above, one row marked as failing>   (refused)",
              [PY, "stope_analyze.py", "--config", p, "pick", "--checked", one_bad, "--out", scratch / "ids_bad.txt"],
              lambda rc, o: rc != 0 and "pass False" in o)
    for root in ("recheck", "intact", "swapped", "off"):
        t.run(f"stope_analyze.py --config <copy> init-run <run>/{root}",
              [PY, "stope_analyze.py", "--config", p, "init-run", scratch / "run" / root], lambda rc, o: rc == 0, keep=1)
    t.say("")
    t.say("stope_run.sh, each line of section 5 with the Mac's paths: the arguments pass every check before the machine")
    t.say("check ('run mode needs the rented Linux machine'), and the bad ones are refused:")
    aud = ["--scenes-root", "S", "--rlr-root", "R", "--hrtf", "H", "--sound", "W", "--e1-model-dir", "M", "--gain-file", "G"]
    base = lambda root, f: ["--run-root", scratch / "run" / root, "--ids", f, "--repo-commit", head, "--config", p]
    linux = lambda rc, o: rc == 1 and "run mode needs the rented Linux machine" in o
    t.run("stope_run.sh --variant R  (recheck, 10 ids)", ["bash", "stope_run.sh", "--variant", "R", *base("recheck", ten)], linux, keep=1)
    t.run("stope_run.sh --variant Z0 (recheck, 10 ids) + audio",
          ["bash", "stope_run.sh", "--variant", "Z0", *base("recheck", ten), *aud], linux, keep=1)
    for cond in ("intact", "swapped", "off"):
        t.run(f"stope_run.sh --variant T --condition {cond} ({n} ids) + audio",
              ["bash", "stope_run.sh", "--variant", "T", "--condition", cond, *base(cond, dev), *aud], linux, keep=1)
    t.run(f"stope_run.sh --variant T --condition off --subset-of <{n} ids> (a resume) + audio",
          ["bash", "stope_run.sh", "--variant", "T", "--condition", "off", "--subset-of", dev, *base("off-resume1", two), *aud],
          linux, keep=1)
    t.run("stope_run.sh --variant T --condition loud   (refused)",
          ["bash", "stope_run.sh", "--variant", "T", "--condition", "loud", *base("x", dev), *aud],
          lambda rc, o: rc == 1 and "--condition must be" in o, keep=1)
    t.run("stope_run.sh --variant R --condition swapped   (refused)",
          ["bash", "stope_run.sh", "--variant", "R", "--condition", "swapped", *base("x", dev)],
          lambda rc, o: rc == 1 and "--condition is for the audio variants" in o, keep=1)
    t.run("bash -n stope_run.sh", ["bash", "-n", "stope_run.sh"], lambda rc, o: rc == 0, keep=1)
    t.run("stope_probe.py --config <copy> --variant Z0 ...   (check (v) applies to T only: nothing is sent)",
          [PY, "stope_probe.py", "--config", p, "--variant", "Z0", "--run-dir", scratch / "probe-z0", "--port", "8000",
           "--out", scratch / "probe-z0.json"], lambda rc, o: rc == 0 and "nothing sent" in o, keep=2)
    t.run("stope_probe.py --help", [PY, "stope_probe.py", "--help"], lambda rc, o: rc == 0, keep=2)
    t.say("")
    missing = [x for x in ARCHIVE + ["hear-lab/experiments/2026-12-05-audio-into-wnm3d/config-eval-fs1.yaml"]
               if not (REPO / x).exists()]
    t.say(f"$ the git archive paths of section 3 exist in this checkout: {'yes' if not missing else 'MISSING ' + str(missing)}")
    if missing:
        t.failures.append("archive paths")
    t.say("")
    t.say("Hook behaviour with a stub transform, and check (v) against a stub server (unit tests, verbose):")
    t.run("python -m unittest -v test_eval_fs1.StubHook test_eval_fs1.Probe",
          [PY, "-m", "unittest", "-v", "test_eval_fs1.StubHook", "test_eval_fs1.Probe"],
          lambda rc, o: rc == 0 and o.rstrip().endswith("OK"), keep=40)
    t.run("python -m unittest test_stope test_train_closedloop test_eval_fs1",
          [PY, "-m", "unittest", "test_stope", "test_train_closedloop", "test_eval_fs1"],
          lambda rc, o: rc == 0 and o.rstrip().endswith("OK"), keep=3)
    t.say("")
    t.say("Not reachable on the Mac: the real server and policy (WNM-3D), GN0, RLR, E1, the GPU; check (v) itself runs on the machine.")
    t.say("Not checked here: each episode's target box (the episode's label_info ins_id in labels.json, RLRBackend.scene_mesh),")
    t.say("which needs GN-Matrix's pinned test_unseen parquet; on the machine a missing box raises when that episode starts.")
    t.say(f"RESULT: {'all steps as expected' if not t.failures else 'NOT AS EXPECTED: ' + ', '.join(t.failures)}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(t.lines) + "\n"
    for x in ids:
        if x in text:
            raise SystemExit("an episode id would be written to the transcript; nothing written")
    a.out.write_text(text, encoding="utf-8")
    print(text)
    return 0 if not t.failures else 1


if __name__ == "__main__":
    sys.exit(main())

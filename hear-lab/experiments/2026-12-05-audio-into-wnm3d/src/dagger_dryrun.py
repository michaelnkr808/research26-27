"""RUN-dagger.md section 0: the Mac dry run. Ours.

  dagger_dryrun.py --main CHECKOUT --out F [--only LABEL]     every scenario on a scratch machine; the transcript goes to F

A scratch folder stands for /workspace and holds the commit's files and the uploads the sheet names. timer.sh and the whole of
dagger_blocks/main.sh run there in the training blocks' dry mode: what needs the machine is logged, every logged python line is
parsed by the called script's own argparse, and our checks, guards and readers run for real on made-up outputs (the "fake"
commands below, called by the blocks in dry mode only). One scenario per way the run can go. No number in it is a result."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dagger_read as DR
import sampler_dryrun as SD
import stopa_common as C

UPLOADS = [u for u in SD.UPLOADS if u != "train-fs1/actions/actions.jsonl"] + ["evalfs1-inputs", "dagger-inputs-v1", "stopd-v1/export/poses"]
RUN, HOURS = "train-dagger-r2", 39
ALL = ["setup", "setup_check", "loopenv", "dcheck", "data", "recheck", "instr_pre", "collect_guard", "collect", "train_guard", "train",
       "instr_post", "trained", "aside", "tdata", "gate", "a1", "openloop", "finish"]


def upto(block: str, ended: bool = False) -> list:
    return ALL[:ALL.index(block) + 1] + (["finish"] if ended else [])


MAY, NOT = "OUTCOME: A closed-loop run may be asked for.", "OUTCOME: No closed-loop run is asked for."
SCENARIOS = {
    "every check passes": ("", ALL, [MAY, "OUTCOME b: B PASS", "so A1 allows at most 6", "DRIVE PASS", "A1, reported with no bar: own stops more than 3 m from the goal: 11 of 30, 19 before"]),
    "A0's saved reading is another file": ("a0_other", upto("dcheck"), ["REFUSED: A0's saved reading is not the one the config names"]),
    "a scene that does not build": ("scene", upto("dcheck"), []),
    "no time left for the collection": ("late_collect", upto("collect_guard", True), [NOT, "TIME: SKIP collection"]),
    "the collection driven with other statistics": ("drive", upto("collect"), ["DRIVE BROKEN: 16 of the 16 steps the model drove are above 0.25 m, more than 1%"]),
    "too few windows": ("few", upto("collect", True), [NOT, "COLLECTION MISS"]),
    "a window's video cut short": ("video", upto("collect"), ["COLLECTION BROKEN: window 7: 65 readable video frames"]),
    "the collection's client crashed late": ("crash", ALL, [MAY, '"ended_by": "neither the cap nor the last route: the pass exited 1"']),
    "the training no longer fits": ("late_train", upto("train_guard", True), [NOT, "TIME: SKIP after_training"]),
    "the timed run is missing": ("no_fits", upto("collect_guard"), []),
    "the training drew from the old data alone": ("draw", upto("trained"), []),
    "the loader kept its workers": ("workers", upto("trained"), []),
    "check B's measurement crashes": ("b_crash", ALL, [MAY, "check B NOT READ", "OUTCOME b: not run"]),
    "the gate misses": ("gate", ALL, [NOT, "GATE MISS: the use of the sound is not shown"]),
    "the gate read other weights": ("gate_old", upto("gate"), ["GATE BROKEN: targeted: not measured with the weights named"]),
    "A1: still stops early": ("a1_early", ALL, [NOT, "A1 MISS: the retraining did not fix the early stop (7 of 30 premature, 13 before, at most 6 allowed)"]),
    "A1: does not stop where it should": ("a1_stops", ALL, [NOT, "A1 MISS: it is not shown to stop where it should"]),
    "A1 with an episode missing": ("a1_broken", upto("a1"), ["A1 BROKEN: the pass or its audio is not whole ([T] finished 29 of 30; queries 30, audio problems 0)"]),
    "A1 driven with the ears exchanged": ("a1_swapped", upto("a1"), ["A1 BROKEN: the pass is not one with the audio intact"]),
    "A1 decoded with other statistics": ("a1_decode", upto("a1"), ["A1 BROKEN: more than 1% of the steps are beyond the plumbing gate's limits"]),
    "check B misses": ("b", ALL, [MAY, "B MISS"]),
    "no time left for check B": ("late_b", ALL, [MAY, "check B SKIPPED", "OUTCOME b: not run"]),
}


def opt(argv, key, default=None):
    return argv[argv.index(key) + 1] if key in argv else default


def put_stop(minutes: float) -> None:
    (Path(os.environ["TRAIN_DRY_ROOT"]) / "tr/stop_at").write_text(f"{int(time.time() + 60 * minutes)}\n", encoding="utf-8")


def frames(d: Path, ids: list, step: float, n: int) -> None:
    (d / "stope_client_frames.jsonl").write_text("".join(json.dumps({"episode_id": e, "frame": k, "eye": [step * k, 0.0, 1.3], "forward": [1.0, 0.0, 0.0]}) + "\n"
                                                         for e in ids for k in range(n)), encoding="utf-8")


def fake_pass(argv, scene: str) -> int:
    import teacher_turns as TT
    import yaml
    r = subprocess.run(["bash", str(HERE / "stope_run.sh"), *argv], capture_output=True, text=True)
    if r.returncode != 1 or SD.LINUX not in r.stdout + r.stderr:
        print("DRY FAILED: stope_run.sh did not accept its arguments: " + (r.stdout + r.stderr).strip()[-300:])
        return 9
    config, ids_file, root = Path(opt(argv, "--config")), Path(opt(argv, "--ids")), Path(opt(argv, "--run-root"))
    if subprocess.run([sys.executable, str(HERE / "stope_analyze.py"), "--config", str(config), "check-config", "--ids", str(ids_file)]).returncode:
        return 9
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    ids, windows = ids_file.read_text(encoding="utf-8").split(), opt(argv, "--dagger-root")
    d = root / "runs/T"
    d.mkdir(parents=True)
    w = cfg["server"]["trained_weights"]
    if C.sha256_file(C.exp_path(w["file"])) != w["sha256"]:
        print("DRY FAILED: the served weights are not at the config's sha256")
        return 9
    if windows:
        if scene == "late_train":
            put_stop(1000)
        frames(d, ids[:1], 0.35 if scene == "drive" else 0.14, 17)
        (d / DR.TEACHER_STEPS).write_text("", encoding="utf-8")
        cache = Path(os.environ["DAGGER_DRY_CACHE"])
        if scene == "few":
            from test_dagger import write_windows
            write_windows(Path(windows), ids * 3)
        elif scene == "video":
            from test_dagger import video
            shutil.copytree(cache, windows)
            next(Path(windows).glob("videos/*/*/episode_000007.mp4")).write_bytes(video(65))
        else:
            Path(windows).symlink_to(cache)
        return 1 if scene == "crash" else 0
    early, good, late = {"a1_early": (7, 18, 5), "a1_stops": (6, 5, 19)}.get(scene, (6, 19, 5))
    gn = TT.gn_matrix_rows(Path(os.environ["DAGGER_DRY_PARQUET"]))
    rows = []
    for i, e in enumerate(ids):
        route = TT.raster_length(gn[e])
        kind = "early" if i < early else "good" if i < early + good else "late"
        rows.append({"id": e, "stop": "chunk_low_translation", "path_length": route * (0.2 if kind == "early" else 0.9),
                     "distance_to_goal": 1.0 if kind == "good" else 6.0, "success": float(kind == "good"), "oracle_success": float(kind == "good"), "wall_s": 1.0})
    if scene == "a1_broken":
        rows.pop()
    frames(d, ids, 0.35 if scene == "a1_decode" else 0.14, 3)
    condition = "swapped" if scene == "a1_swapped" else "intact"
    (d / "rung1_episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
    at = {"query_index": 0, "frame_index": 0}
    client = [dict(at, episode_id=e, condition=condition, tokens_sha256=e, feats_sha256=e, frame_is_step=True, frames_match=True,
                   t_window_s=1.0, t_encode_call_s=1.0, t_request_s=1.0, t_ref_s=1.0) for e in ids]
    server = [dict(at, session_id=e, consumed=True, sha_sent=e, sha_received=e, feats_sha_sent=e, feats_sha_received=e) for e in ids]
    for f, r in (("stope_client_queries.jsonl", client), ("stope_server_queries.jsonl", server)):
        (d / f).write_text("".join(json.dumps(x) + "\n" for x in r), encoding="utf-8")
    (d / "stope_server_install.json").write_text(json.dumps({"install": {"trained_weights": {"sha256": w["sha256"]}}}), encoding="utf-8")
    if scene == "late_b":
        put_stop(120)
    return 0


def fake_trained(argv, scene: str) -> int:
    out, fs1 = Path(opt(argv, "--out")), Path(opt(argv, "--fs1"))
    (out / "experiment_cfg").mkdir(parents=True)
    for f in ("config.json", "action_normalization.json", "experiment_cfg/metadata.json"):
        shutil.copy(fs1 / f, out / f)
    keep = "true" if scene == "workers" else os.environ.get("DATALOADER_PERSISTENT_WORKERS", "true")
    conf = (fs1 / "experiment_cfg/conf.yaml").read_text(encoding="utf-8")
    (out / "experiment_cfg/conf.yaml").write_text(re.sub(r"(dataloader_persistent_workers: )\w+", r"\g<1>" + keep, conf), encoding="utf-8")
    (out / "model.safetensors").write_text("the retraining's weights, made up", encoding="utf-8")
    n = json.loads(Path(opt(argv, "--collection")).read_text(encoding="utf-8"))["windows"]
    rep = [{"dataset": "made up"}]
    if os.environ.get("STOPA_WINDOWS_DIR") and scene != "draw":
        rep.append({"base_starts": 13168, "windows": n, "windows_share_of_draws": n / (n + 13168)})
    C.write_json(out / "stopa_sampling.json", rep)
    return 0


def fake_targeted(argv, scene: str) -> int:
    out, fs1 = Path(opt(argv, "--out")), Path(opt(argv, "--fs1"))
    out.mkdir(parents=True, exist_ok=True)
    other = {"intact": "swapped", "swapped": "intact"} if scene == "gate" else {}
    rows = [r for r in C.read_jsonl(fs1 / "losses.jsonl") if r["condition"] in opt(argv, "--conditions").split(",")]
    (out / "losses.jsonl").write_text("".join(json.dumps(dict(r, condition=other.get(r["condition"], r["condition"]))) + "\n" for r in rows), encoding="utf-8")
    s = json.loads((fs1 / "losses_summary.json").read_text(encoding="utf-8"))
    if scene != "gate_old":
        s["weights"]["sha256"] = C.sha256_file(Path(opt(argv, "--run")) / "model.safetensors")
    C.write_json(out / "losses_summary.json", s)
    return 0


def fake_blocks(argv, scene: str) -> int:
    out, after = Path(opt(argv, "--out")), opt(argv, "--name") == "after"
    if scene == "b_crash" and after:
        return 1
    ends = {"teacher_stop": 150, "on_the_way": 40 if after and scene == "b" else 8}
    out.mkdir(parents=True)
    rows = []
    for i, s in enumerate(C.read_jsonl(opt(argv, "--starts"))):
        stop = ends[s["kind"]] > 0
        ends[s["kind"]] -= stop
        rows.append({"episode": s["episode"], "step": s["step"], "condition": "intact", "input_sha256": str(i), "actions": [[0.0 if stop else 0.14, 0.0, 0.0]] * 8})
    (out / "actions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    C.write_json(out / "actions_summary.json", {"sampler": {"name": "S2"}, "weights": {"sha256": C.sha256_file(Path(opt(argv, "--run")) / "model.safetensors")}})
    return 0


def fake_scenes(argv, scene: str) -> int:
    if scene == "late_collect":
        put_stop(1500)
    ids = Path(opt(argv, "--ids")).read_text(encoding="utf-8").split()
    C.write_json(opt(argv, "--out"), [{"episode_id": e, "ok": not (scene == "scene" and i == 3), "error": "made up" if scene == "scene" and i == 3 else None}
                                      for i, e in enumerate(ids)])
    return 0


def fake_fits(argv, scene: str) -> int:
    if scene != "no_fits":
        C.write_json(opt(argv, "--out"), {"runs": [{"run": "timed", "result": "FITS", "timed_median_s": 22.0}]})
    return 0


FAKES = {"pass": fake_pass, "trained": fake_trained, "targeted": fake_targeted, "blocks": fake_blocks, "scenes": fake_scenes, "fits": fake_fits}


def machine(base: Path, main: Path, parquet: Path, hours) -> Path:
    ws = base / "workspace"
    repo = ws / "tr/repo"
    files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "--", *SD.ARCHIVE], cwd=SD.REPO, capture_output=True, text=True, check=True).stdout.splitlines()
    for f in files:
        if (SD.REPO / f).is_file():
            (repo / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(SD.REPO / f, repo / f)
    x = repo / "hear-lab/experiments" / SD.NAME
    for u in UPLOADS + ["train-fs1/targeted"]:
        src, dst = main / "results" / u, x / "results" / u
        if not src.exists():
            raise SystemExit(f"not on this Mac: results/{u}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_dir():
            for f in src.iterdir():
                if not (dst / f.name).exists():
                    (dst / f.name).symlink_to(f)
        elif not dst.exists():
            dst.symlink_to(src)
    c = x / "config-train-dagger.yaml"
    c.write_text(re.sub(r"(?m)^(  stop_hours: ).*$", rf"\g<1>{hours}", c.read_text(encoding="utf-8")), encoding="utf-8")
    gn0 = ws / "gn0/GN0"
    SD.put(gn0 / "configs/gn_bench/interiorgs/test_unseen.yaml", "TASK_CONFIG:\n  DATASET: {DATA_PATH: x}\n  ENVIRONMENT: {ITERATOR_OPTIONS: {SHUFFLE: true}}\n")
    p = gn0 / "data/datasets/GN_Matrix/InteriorGS/InteriorGS_train_seen.parquet"
    p.parent.mkdir(parents=True)
    p.symlink_to(parquet)
    tr = ws / "tr"
    (tr / "dry_environ").write_bytes(b"CONTAINER_ID=123\0CONTAINER_API_KEY=not-a-key\0")
    for f in ("dry_hft", "dry_hft2"):
        (tr / f).write_text("not-a-token", encoding="utf-8")
    (tr / "UPLOAD_DONE").touch()
    (tr / "commit").write_text("0" * 40 + "\n", encoding="utf-8")
    (base / "home").mkdir()
    return ws


def shell(ws: Path, args: list, scene: str, parquet: Path, cache: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in ("TARGETED_DRY_CFG", "TRAIN_DRY_CFG", "WNM_OVERRIDES_FILE", "TRAIN_CFG_NAME", "FS1_CFG_NAME")}
    src = ws / "tr/repo/hear-lab/experiments" / SD.NAME / "src"
    env.update(HOME=str(ws.parent / "home"), TRAIN_DRY="1", TRAIN_DRY_ROOT=str(ws), TRAIN_DRY_PY=sys.executable, DAGGER_DRY_FAKE=str(src / "dagger_dryrun.py"),
               DAGGER_DRY_SCENE=scene, DAGGER_DRY_PARQUET=str(parquet), DAGGER_DRY_CACHE=str(cache), PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(["bash", str(src / args[0]), *map(str, args[1:])], cwd=ws, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=1800)


def python_lines(ws: Path) -> tuple:
    from test_train_blocks import parse_with_real_parser
    n, bad = 0, []
    for line in (ws / "tr/dry.log").read_text(encoding="utf-8").splitlines():
        f = line.split("\t")
        if f[0] != "DRY" or f[3] not in ("python", "python3") or len(f) < 5 or f[4].startswith("-") or Path(f[4]).name in SD.NOT_ON_MAC:
            continue
        script = Path(f[4]) if Path(f[4]).is_absolute() else Path(f[2]) / f[4]
        try:
            parse_with_real_parser(HERE / script.name if (HERE / script.name).exists() else script, f[5:])
            n += 1
        except Exception as exc:
            bad.append(f"{f[1]}: {script.name}: {exc}"[:300])
    return n, bad


def main_run(a) -> int:
    from test_dagger import write_windows
    main = a.main / "hear-lab/experiments" / SD.NAME
    parquet = main / "results/gn-matrix-50a68253/InteriorGS/InteriorGS_train_seen.parquet"
    lines, failures = [], []
    say = lines.append
    say("RUN-dagger.md section 0, Mac dry run (dagger_dryrun.py)")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", str(SD.EXP)], cwd=HERE, capture_output=True, text=True).stdout.strip()
    say(f"time {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}; code {head} {'with uncommitted changes in the experiment folder' if dirty else '(clean)'}")
    say("every episode, window, loss and block here is made up: no number below is a result")
    scratch = Path(tempfile.mkdtemp(prefix="dagger-dryrun-"))
    collect = (main / "results/dagger-inputs-v1/collect_ids.txt").read_text(encoding="utf-8").split()
    cache = scratch / "windows"
    write_windows(cache, collect * 6)

    def start(label, scene, hours=HOURS, given=HOURS):
        base = scratch / re.sub(r"\W+", "-", label)
        base.mkdir()
        ws = machine(base, main, parquet, hours)
        t = shell(ws, ["train_blocks/timer.sh", RUN, int(time.time()), given, 2700], scene, parquet, cache)
        return ws, ws / "tr/out" / RUN, t

    def report(label, ok, detail, out, text):
        say("")
        say(f"$ {label}: {detail}; {'as expected' if ok else 'NOT AS EXPECTED'}")
        if not ok:
            failures.append(label)
            lines.extend("  | " + x[:300] for x in text.splitlines()[-25:])
            for f in sorted((out / "blocks").glob("*.log"), key=lambda p: p.stat().st_mtime)[-2:]:
                lines.extend(f"  | {f.name}: " + x[:300] for x in f.read_text(encoding="utf-8").splitlines()[-12:])

    def walk(label):
        ws, out, t = start(label, SCENARIOS[label][0])
        if SCENARIOS[label][0] == "a0_other":
            shutil.copy(HERE.parent / "results/train-dagger/a0.json", ws / "tr/repo/hear-lab/experiments" / SD.NAME / "results/train-dagger/a0_saved.json")
        return ws, out, t, shell(ws, ["dagger_blocks/main.sh"], SCENARIOS[label][0], parquet, cache)

    chosen = [x for x in SCENARIOS if a.only in (None, x)]
    with ThreadPoolExecutor(5) as pool:
        walked = dict(zip(chosen, pool.map(walk, chosen)))
    for label in chosen:
        (scene, want, texts), (ws, out, t, m) = SCENARIOS[label], walked[label]
        steps = (out / "steps.log").read_text(encoding="utf-8")
        ran = re.findall(r"main block (\w+)$", steps, re.M)
        said = steps + "".join(p.read_text(encoding="utf-8") for p in sorted((out / "blocks").glob("*.log")))
        done = want[-1] == "finish"
        failed = [p.name for p in out.glob("*_FAILED")]
        n, bad = python_lines(ws)
        ok = (t.returncode == 0 and ran == want and (m.returncode == 0) == done == (out / "WORK_DONE").exists() == (not failed) and not bad
              and all(x in said for x in texts) and not list((ws / "tr").glob("dry_hf*")))
        report(label, ok, f"ran to {ran[-1] if ran else 'nothing'} ({len(ran)} blocks), {'WORK_DONE' if done else 'stopped by ' + str(failed)}; {n} python lines parsed, {len(bad)} refused",
               out, "\n".join(bad) + "\n" + m.stdout)
        for x in steps.splitlines():
            if re.search(r"PASS|MISS|BROKEN|OUTCOME|TIME|SKIP|FAILED|REFUSED", x) and "RULE" not in x:
                say("  | " + re.sub(r"^\d{4}-\S+Z ", "", x)[:230])
        if (out / "ENDED").exists():
            again = shell(ws, ["dagger_blocks/main.sh", "data"], scene, parquet, cache)
            report(f"{label}, started again", again.returncode == 2, "refused" if again.returncode == 2 else "NOT REFUSED", out, again.stdout)
    if not a.only:
        ws, out, t = start("the stop time left pending", "", "pending", "pending")
        report("the stop time left pending: timer.sh", t.returncode != 0 and "REFUSED" in t.stdout, "refused, so the instance is destroyed", out, t.stdout)
        ws, out, t = start("the config left pending", "", "pending")
        m = shell(ws, ["dagger_blocks/main.sh", "dcheck"], "", parquet, cache)
        report("the config left pending: the blocks", m.returncode == 1 and bool(list(out.glob("*_FAILED"))), "refused", out, m.stdout)
        ws, out, t = start("a token file left on the disk", "")
        (ws / "tr/dry_hf_token").write_text("not-a-token", encoding="utf-8")
        m = shell(ws, ["dagger_blocks/main.sh"], "", parquet, cache)
        report("a token file left on the disk", m.returncode == 1 and (out / "SETUP_FAILED").exists() and not (ws / "tr/dry_hft2").exists(),
               "refused, the second token deleted", out, m.stdout)
        ws, out, t = walked["a window's video cut short"][:3]
        (out / "RUN_FAILED").unlink()
        m = shell(ws, ["dagger_blocks/main.sh", "train"], "", parquet, cache)
        report("the training started by hand after a broken collection", m.returncode == 1 and "no training" in (out / "steps.log").read_text(encoding="utf-8")
               and not (out / "runs/train").exists(), "refused", out, m.stdout)
    say("")
    say("not reachable on the Mac: the installs and downloads, the server, GN0 and its collector, the renderer, the encoder, the GPU, the trainer, stopa_measure.py's losses and blocks, the pose export and converter")
    say(f"DRY RUN {'PASSED' if not failures else 'FAILED: ' + '; '.join(failures)}")
    text = "\n".join(lines).replace(str(scratch), "<scratch>").replace(str(a.main), "<REPO>").replace(str(SD.REPO), "<WORKTREE>") + "\n"
    for i in sorted(set((main / "results/train-inputs-v2/available_ids.txt").read_text(encoding="utf-8").split()) - {SD.HOST_CHECK_ID}):
        text = text.replace(i, "<id>")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text, encoding="utf-8")
    print(text)
    shutil.rmtree(scratch)
    return 0 if not failures else 1


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in FAKES:
        return FAKES[argv[0]](argv[1:], os.environ["DAGGER_DRY_SCENE"])
    ap = argparse.ArgumentParser(description="RUN-dagger.md section 0: the Mac dry run")
    ap.add_argument("--main", type=Path, required=True, help="the main checkout, with the local results")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", help="one scenario")
    return main_run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())

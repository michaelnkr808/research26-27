from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import stopa_common as C  # noqa: E402
import train_data as TD  # noqa: E402
from stopb_lib import scene_of  # noqa: E402

RENDER = Path("windows/repaired-r500-d1")
SETS = {"train": ("routes-train", "walks-train"), "heldout": ("routes-heldout", "walks-heldout"), "development": ("walks-development",)}
KNOWN_N = 60
COLUMNS = ("scene", "trajectory_id", "instruction", "grounded_instruction", "path_raster_world_x", "path_raster_world_y", "start_facing_heading_degrees")


def config() -> dict:
    import yaml
    return yaml.safe_load((EXP / "config-side-data.yaml").read_text(encoding="utf-8"))


def report(p: Path, out: dict) -> int:
    p.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0 if out["passes"] else 5


def all_ids(inputs: Path) -> list:
    return [e for names in SETS.values() for n in names for e in TD.read_ids(inputs / "lists" / f"{n}.txt")]


def pick_look(starts: list, asked: list) -> list:
    out, used = [], set()
    for angle, side in asked:
        r = next((r for r in starts if r["set"] == "train" and abs(r["azimuth"]) == angle and r["side"] == side and r["scene"] not in used), None)
        if r is None:
            raise SystemExit(f"no training walk at {angle} degrees on side {side} in a scene of its own")
        used.add(r["scene"])
        name = f"{len(out) + 1:02d}-{r['part'].split()[0]}-{angle}-{'left' if side > 0 else 'right'}"
        out.append({"name": name, "episode_id": r["episode_id"], "video": f"{r['scene']}/{r['episode_id'].rsplit('_', 1)[1]}.mp4", "frames": r["frames"]})
    return out


def annotations(table, routes: list, walks: list, poses: Path, out: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from export_walks import write_annotations
    from side_loop import donor_row
    rows = [{c: r[c] for c in COLUMNS} for r in (donor_row(table, e) for e in routes)]
    if walks:
        write_annotations(walks, poses, out)
        rows += pq.read_table(out).to_pylist()
    pq.write_table(pa.Table.from_pylist(rows), out)


def pick_known(windows: list, ids: list, want: dict) -> list:
    out, by = [], {}
    for r in windows:
        by.setdefault(r["episode_id"], []).append(r["level_dbfs"])
    for e in ids:
        if len(out) < want["episodes"] and len(by[e]) >= want["least_windows"] and min(by[e]) >= want["least_dbfs"] and scene_of(e) not in {scene_of(x) for x in out}:
            out.append(e)
    if len(out) != want["episodes"]:
        raise SystemExit("too few of stop D's episodes are loud and long enough for the encoder's check")
    return out


def cmd_inputs(a) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import side_starts as S
    from side_loop import donor_row
    cfg, res, out = config(), a.results, a.out_dir
    TD.refuse_existing(out)
    (out / "lists").mkdir(parents=True)
    walks_in, saved = res / "side-probe-inputs", res / "side-probe-v1"
    starts = C.read_jsonl(walks_in / "starts.jsonl")
    lists = {f"walks-{s}": [r["episode_id"] for r in starts if r["set"] == s] for s in ("train", "heldout", "development")}
    for name, f in (("routes-train", "train_ids"), ("routes-heldout", "heldout_ids")):
        lists[name] = TD.read_ids(res / "train-split-v2-h20" / f"{f}.txt")
    got = {k: len(v) for k, v in lists.items()}
    if got != cfg["expected"]["ids"]:
        raise SystemExit(f"the lists hold {got}, the config expects {cfg['expected']['ids']}")
    for k, v in lists.items():
        TD.write_ids(out / "lists" / f"{k}.txt", v)
    for k, names in SETS.items():
        TD.write_ids(out / "lists" / f"{k}.txt", [e for n in names for e in lists[n]])
    routes = lists["routes-train"] + lists["routes-heldout"]
    TD.write_ids(out / "lists" / "routes.txt", routes)
    known = [e for e in TD.read_ids(walks_in / "ids.txt") if e not in {r["episode_id"] for r in starts}]
    if len(known) != KNOWN_N:
        raise SystemExit(f"{len(known)} known episodes, not {KNOWN_N}")
    render = known + [e for e in routes if e not in set(known)]
    TD.write_ids(out / "ids.txt", render)
    folder = {j[1]: Path(j[2]) for j in S.scan_jobs(res, a.check3)}
    (out / "poses" / "poses").mkdir(parents=True)
    for e in render:
        shutil.copyfile(res / "stopd-v1/export/poses" / f"{e}.json", out / "poses/poses" / f"{e}.json")
    for s in sorted({scene_of(e) for e in render}):
        (out / "scenes" / s).mkdir(parents=True)
        for f in ("structure.json", "labels.json"):
            shutil.copyfile(folder[s] / f, out / "scenes" / s / f)
    for f in ("inputs.json", "telephone.wav"):
        shutil.copyfile(walks_in / f, out / f)
    shutil.copytree(walks_in / "saved", out / "saved")
    (out / "walks").mkdir()
    shutil.copyfile(walks_in / "starts.jsonl", out / "walks" / "starts.jsonl")
    (out / "walks/poses/poses").mkdir(parents=True)
    for r in starts:
        shutil.copyfile(walks_in / "poses/poses" / f"{r['episode_id']}.json", out / "walks/poses/poses" / f"{r['episode_id']}.json")
    mine = {r["episode_id"] for r in starts}
    (out / "walks" / "windows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in C.read_jsonl(saved / RENDER / "windows.jsonl") if r["episode_id"] in mine), encoding="utf-8")
    sums = {Path(x[2]).name: x[0] for x in (l.split("  ", 2) for l in (saved / "manifest.sha256").read_text(encoding="utf-8").splitlines()) if x[2].startswith(f"{RENDER}/clips/")}
    clips = [f"{r['episode_id']}.npy" for r in starts]
    TD.write_ids(out / "walks" / "clips.txt", clips)
    (out / "walks" / "clips.sha256").write_text("".join(f"{sums[c]}  {c}\n" for c in clips), encoding="utf-8")
    tables = {s: pq.read_table(res / "gn-matrix-50a68253/InteriorGS" / f"InteriorGS_{s}.parquet") for s in ("train_seen", "test_unseen")}
    split = lambda r: "test_unseen" if r["set"] == "development" else "train_seen"
    donors = {r["donor"]: donor_row(tables[split(r)], r["donor"]) for r in starts}
    (out / "videos").mkdir()
    pq.write_table(pa.Table.from_pylist([donors[d] for d in sorted(donors)], schema=tables["train_seen"].schema), out / "videos" / "donors.parquet")
    for k, names in SETS.items():
        annotations(tables["train_seen"], [e for n in names if n.startswith("routes") for e in lists[n]], [r for r in starts if r["set"] == k], walks_in, out / "videos" / f"annotations-{k}.parquet")
    need = "".join(f"{e}\n" for e in sorted({*routes, *donors}))
    (out / "donors").mkdir()
    (out / "donors" / "available_ids.txt").write_text(need, encoding="utf-8")
    (out / "donors" / "manifest.sha256").write_text(f"{hashlib.sha256(need.encode()).hexdigest()}  available_ids.txt\n", encoding="utf-8")
    (out / "look.json").write_text(json.dumps(pick_look(starts, cfg["look"]["walks"]), indent=1) + "\n", encoding="utf-8")
    (out / "look.txt").write_text("".join(f"{r['video']}\n" for r in json.loads((out / "look.json").read_text(encoding="utf-8"))), encoding="utf-8")
    d, e = out / "encoder", cfg["encoder_check"]
    (d / "windows/main/clips").mkdir(parents=True)
    (d / "kept").mkdir()
    rows = C.read_jsonl(res / "stopd-v1/windows/main/windows.jsonl")
    known = pick_known(rows, lists["routes-train"], e)
    rows = [r for r in rows if r["episode_id"] in known]
    (d / "windows/main/windows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    for x in known:
        shutil.copyfile(res / "stopd-v1/windows/main/clips" / f"{x}.npy", d / "windows/main/clips" / f"{x}.npy")
        shutil.copyfile(res / "stopd-v1/features/main/e1" / f"{x}.npz", d / "kept" / f"{x}.npz")
    for to in (d, out):
        shutil.copyfile(res / "stopd-v1/gain.json", to / "gain.json")
    if abs(float(json.loads((out / "gain.json").read_text())["gain_db"]) - float(json.loads((out / "inputs.json").read_text())["gain_db"])) > 0:
        raise SystemExit("the gain is not the one the walks were read with")
    print(json.dumps({"lists": got, "to_render": len(render), "scenes": len({scene_of(e) for e in need.split()}), "donors": len(donors), "encoder_windows": len(rows)}, indent=1))
    return 0


def cmd_layout(a) -> int:
    ids, to, cfg = all_ids(a.inputs), a.out / "windows" / "main", config()
    (to / "clips").mkdir(parents=True)
    routes = set(TD.read_ids(a.inputs / "lists" / "routes.txt"))
    source = {e: a.routes if e in routes else a.walks for e in ids}
    rows = {e: [] for e in ids}
    for run in (a.walks, a.routes):
        for r in C.read_jsonl(run / RENDER / "windows.jsonl"):
            if source.get(r["episode_id"]) == run:
                rows[r["episode_id"]].append(r)
    with (to / "windows.jsonl").open("w", encoding="utf-8") as fh:
        for e in ids:
            if [r["k"] for r in rows[e]] != list(range(len(rows[e]))) or len(rows[e]) < cfg["expected"]["least_windows"]:
                raise SystemExit("an id's windows are not whole")
            (to / "clips" / f"{e}.npy").symlink_to((source[e] / RENDER / "clips" / f"{e}.npy").resolve(strict=True))
            fh.writelines(json.dumps(r) + "\n" for r in rows[e])
    shutil.copyfile(a.inputs / "gain.json", a.out / "gain.json")
    (to / "clips_meta.json").write_text(json.dumps({"per_episode": {e: {"n_kept": len(rows[e])} for e in ids}}) + "\n", encoding="utf-8")
    n = sum(len(rows[e]) for e in ids)
    print(json.dumps({"ids": len(ids), "windows": n}))
    return 0 if n == cfg["expected"]["windows"] else 5


def gap(new: np.ndarray, kept: np.ndarray) -> float:
    if new.shape != kept.shape:
        return math.inf
    flat = lambda x: np.asarray(x, dtype=np.float64).reshape(len(x), -1)
    return float((np.linalg.norm(flat(new) - flat(kept), axis=1) / np.linalg.norm(flat(kept), axis=1)).max())


def cmd_encoder(a) -> int:
    c, worst = config()["encoder_check"], {}
    files = sorted((a.inputs / "encoder/kept").glob("*.npz"))
    for f in files:
        new, kept = np.load(a.run / "features/main/e1" / f.name), np.load(f)
        for k in ("t1__two_ear", "t1__swapped"):
            worst[k] = max(worst.get(k, 0.0), gap(new[k], kept[k]))
    return report(a.out, {"what": "MiDasheng's tokens on this machine against stop D's, clips without the hiss", "largest_relative_gap": worst, "limit": c["relative_gap_max"],
                          "passes": len(files) == c["episodes"] and all(v <= c["relative_gap_max"] for v in worst.values())})


def cmd_fits(a) -> int:
    c = config()
    per = json.loads(a.meta.read_text(encoding="utf-8"))["timing_s"]["per_window_input_loaded"]
    n = c["expected"]["windows"] * len(c["features"]["inputs"])
    need, left = per * n * c["rental"]["encoder_margin"] / 3600, (a.stop_at - time.time()) / 3600 - c["rental"]["copy_h"]
    return report(a.out, {"seconds_per_window": per, "windows": n, "hours_needed_with_margin": round(need, 2), "hours_left_before_the_copy": round(left, 2), "passes": need <= left})


def cmd_store(a) -> int:
    meta, size, n = TD.write_store(a.run / "store", a.features, all_ids(a.inputs), TD.clips_n_kept(a.features))
    TD.write_json(a.run / "store_meta.json", meta)
    print(json.dumps({"files": len(meta), "windows": n, "bytes": size}))
    return 0


def cmd_check(a) -> int:
    c, out = config()["expected"], {"sets": {}}
    rows = {e: v["n"] for e, v in json.loads((a.run / "store_meta.json").read_text(encoding="utf-8")).items()}
    ids = all_ids(a.inputs)
    whole = set(rows) == set(ids) and {p.stem for p in (a.run / "store").glob("*.npz")} == set(ids)
    for s in SETS:
        want = TD.read_ids(a.inputs / "lists" / f"{s}.txt")
        got = {r["key"]: int(r["length"]) for r in C.converted_episodes(a.run / "lerobot" / s / "meta")}
        videos = len(list((a.run / "lerobot" / s / "videos").rglob("*.mp4")))
        out["sets"][s] = {"asked_for": len(want), "converted": len(got), "videos": videos, "frames": sum(got.values()),
                          "other_length_than_the_store": sum(got.get(e) != rows.get(e) for e in want)}
        whole = whole and set(got) == set(want) and videos == len(want) and all(got[e] == rows[e] for e in want)
    out.update({"ids_in_the_store": len(rows), "windows": sum(rows.values()), "passes": bool(whole and sum(rows.values()) == c["windows"])})
    return report(a.out, out)


def label_gaps(written: np.ndarray, row: dict, poses: int) -> tuple:
    from teacher_turns import build_extrinsics, resample_path
    want = build_extrinsics(resample_path(np.c_[row["path_raster_world_x"], row["path_raster_world_y"]], poses)[::3], row["start_facing_heading_degrees"])
    if written.shape != want.shape:
        return math.inf, math.inf
    turn = np.einsum("nij,nij->n", written[:, :3, :3], want[:, :3, :3])
    return float(np.linalg.norm(written[:, :2, 3] - want[:, :2, 3], axis=1).max()), float(np.degrees(np.arccos(np.clip((turn - 1) / 2, -1, 1))).max())


def cmd_labels(a) -> int:
    import pyarrow.parquet as pq
    from export_walks import converted_files, extrinsics
    limits, gaps, bad = config()["video_check"], {}, []
    for s in SETS:
        files = converted_files([a.run / "lerobot" / s])
        for row in pq.read_table(a.inputs / "videos" / f"annotations-{s}.parquet").to_pylist():
            e = C.episode_key(row["scene"], row["trajectory_id"])
            folder = next(f for f in ("walks/poses/poses", "poses/poses") if (a.inputs / f / f"{e}.json").is_file())
            poses = json.loads((a.inputs / folder / f"{e}.json").read_text(encoding="utf-8"))["n_poses"]
            gaps[e] = label_gaps(extrinsics(files[e][0]), row, poses) if len(files.get(e, [])) == 1 else (math.inf, math.inf)
            if not (gaps[e][0] <= limits["eye_max_m"] and gaps[e][1] <= limits["yaw_max_deg"]):
                bad.append(e)
    known = [g for g in gaps.values() if math.isfinite(g[0])]
    return report(a.out, {"episodes": len(gaps), "bad": len(bad), "missing_or_of_another_length": len(gaps) - len(known), "largest_place_m": max((g[0] for g in known), default=None), "largest_heading_deg": max((g[1] for g in known), default=None),
                          "passes": bool(not bad and set(gaps) == set(all_ids(a.inputs)))})


def heard_sound(clip: np.ndarray, eid: str, frames: int, cfg: dict, gain_db: float) -> np.ndarray:
    import stopd_audio as D
    import stopd_lib as lib
    A = cfg["audio"]
    step = int(round(44100 / A["video_fps"]))
    start = lib.preroll_steps(float(A["window_s"]), float(A["video_fps"])) * step
    x = D.heard(clip, eid, A)[:, start:start + frames * step] * 10.0 ** (gain_db / 20.0)
    if x.shape[1] != frames * step:
        raise SystemExit("a clip is shorter than its video")
    return x


def probe(path: Path) -> dict:
    out = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout)
    by = {s["codec_type"]: s for s in out["streams"]}
    return {"frames": int(by["video"]["nb_read_frames"]), "pixels": by["video"]["pix_fmt"], "video_s": float(by["video"]["duration"]), "sound_s": float(by["audio"]["duration"]) if "audio" in by else 0.0,
            "channels": int(by["audio"]["channels"]) if "audio" in by else 0}


def cmd_look(a) -> int:
    from scipy.io import wavfile
    cfg, gain = config(), float(json.loads((a.inputs / "gain.json").read_text(encoding="utf-8"))["gain_db"])
    walks = json.loads((a.inputs / "look.json").read_text(encoding="utf-8"))
    a.out.mkdir(parents=True)
    rows = []
    for w in walks:
        src, to, wav = a.run / "videos" / w["video"], a.out / f"{w['name']}.mp4", a.out / f"{w['name']}.wav"
        row = {"name": w["name"], "there": src.is_file()}
        if row["there"]:
            x = heard_sound(np.load(a.clips / f"{w['episode_id']}.npy"), w["episode_id"], w["frames"], cfg, gain)
            row["loudest_sample"] = float(np.abs(x).max())
            wavfile.write(wav, 44100, np.round(np.clip(x, -1.0, 1.0).T * 32767).astype(np.int16))
            made = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", str(to)], capture_output=True, text=True)
            read = subprocess.run(["ffmpeg", "-v", "error", "-i", str(to), "-f", "null", "-"], capture_output=True, text=True)
            wav.unlink()
            if made.returncode == 0 and to.is_file():
                row.update(probe(to))
                row["plays"] = bool(read.returncode == 0 and not read.stderr.strip() and row["frames"] == w["frames"] and row["pixels"] == "yuv420p" and row["channels"] == 2
                                    and row["loudest_sample"] <= 1.0 and abs(row["video_s"] - w["frames"] / cfg["audio"]["video_fps"]) < 0.11 and abs(row["sound_s"] - row["video_s"]) < 0.11)
        rows.append({**row, "plays": row.get("plays", False)})
    ok = len(rows) == len(cfg["look"]["walks"]) and all(r["plays"] for r in rows)
    code = report(a.out / "look.json", {"walks": rows, "passes": ok})
    print(f"LOOK OK: {len(rows)} walks play" if ok else "LOOK NOT OK: do not destroy the machine")
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Sound, features and videos for the training with the source beside or behind, made on one small machine (RUN-side-data.md)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c, keys in {"inputs": ("results", "check3", "out-dir"), "layout": ("inputs", "walks", "routes", "out"), "encoder": ("inputs", "run", "out"), "fits": ("meta", "out"), "store": ("inputs", "features", "run"),
                    "check": ("inputs", "run", "out"), "labels": ("inputs", "run", "out"), "look": ("inputs", "run", "clips", "out")}.items():
        s = sub.add_parser(c)
        for k in keys:
            s.add_argument(f"--{k}", required=True, type=Path)
        if c == "fits":
            s.add_argument("--stop-at", required=True, type=int)
    a = ap.parse_args(argv)
    return {"inputs": cmd_inputs, "layout": cmd_layout, "encoder": cmd_encoder, "fits": cmd_fits, "store": cmd_store, "check": cmd_check, "labels": cmd_labels, "look": cmd_look}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())

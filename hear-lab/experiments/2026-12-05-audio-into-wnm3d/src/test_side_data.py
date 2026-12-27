from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_walks as V  # noqa: E402
import side_data as D  # noqa: E402
import side_walks as W  # noqa: E402
from test_train_blocks import dry_lines, parse_with_real_parser  # noqa: E402

CFG = D.config()
SMALL = {"routes-train": ["s1_a_1", "s1_a_2"], "routes-heldout": ["s2_a_3"], "walks-train": ["s1_a_900001"], "walks-heldout": ["s2_a_900002"], "walks-development": ["s3_a_900003"]}
N = 9


def small_config(**look) -> dict:
    c = copy.deepcopy(CFG)
    c["expected"]["windows"] = 6 * N
    c["look"].update(look)
    return c


def put(p: Path, text: str = "") -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


class Folder(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        self.inputs = self.root / "inputs"
        for k, v in SMALL.items():
            put(self.inputs / "lists" / f"{k}.txt", "\n".join(v))
        for s, names in D.SETS.items():
            put(self.inputs / "lists" / f"{s}.txt", "\n".join(e for n in names for e in SMALL[n]))
        put(self.inputs / "lists" / "routes.txt", "\n".join(SMALL["routes-train"] + SMALL["routes-heldout"]))
        put(self.inputs / "gain.json", '{"gain_db": 0.0}')
        patch = mock.patch.object(D, "config", small_config)
        patch.start()
        self.addCleanup(patch.stop)

    def run_cmd(self, *args) -> int:
        with mock.patch("builtins.print"):
            return D.main([str(a) for a in args])


class TheConfig(unittest.TestCase):
    def test_only_the_hiss_and_the_inputs_differ_from_stop_d(self):
        old = yaml.safe_load((D.EXP / "config-stopd.yaml").read_text(encoding="utf-8"))
        audio = dict(CFG["audio"])
        self.assertEqual(audio.pop("ear_noise_dbfs"), -44.0)
        self.assertEqual(audio, {k: old["audio"][k] for k in audio})
        self.assertEqual({k: v for k, v in CFG["features"].items() if k != "inputs"}, {k: v for k, v in old["features"].items() if k != "inputs"})
        self.assertEqual(CFG["features"]["inputs"], ["two_ear", "swapped"])

    def test_the_video_limits_are_the_checked_six_walks_own(self):
        old = yaml.safe_load((D.EXP / "config-side-probe.yaml").read_text(encoding="utf-8"))["video_check"]
        self.assertEqual({k: v for k, v in CFG["video_check"].items() if k != "walks"}, {k: v for k, v in old.items() if k != "walks"})

    def test_the_ten_walks_cover_both_sides_both_parts_and_every_angle(self):
        asked = CFG["look"]["walks"]
        self.assertEqual(len(asked), 10)
        self.assertEqual({a for a, _ in asked}, {60, 75, 90, 105, 120, 135, 150})
        self.assertEqual(sum(s for _, s in asked), 0)
        self.assertEqual(sum(a <= 105 for a, _ in asked), 5)


class TheTenWalks(unittest.TestCase):
    def test_each_is_as_asked_and_in_a_scene_of_its_own(self):
        starts = [{"set": t, "scene": f"s{i}", "episode_id": f"s{i}_{900000 + 100 * abs(a) + 10 * (s > 0) + (t == 'train')}", "azimuth": a * s, "side": s,
                   "part": "beside" if a <= 105 else "behind to one side", "frames": 50} for i in range(12) for t in ("development", "train") for a in range(60, 151, 15) for s in (1, -1)]
        got = D.pick_look(starts, CFG["look"]["walks"])
        by = {r["episode_id"]: r for r in starts}
        self.assertEqual([[abs(by[r["episode_id"]]["azimuth"]), by[r["episode_id"]]["side"]] for r in got], CFG["look"]["walks"])
        self.assertEqual(len({by[r["episode_id"]]["scene"] for r in got}), 10)
        self.assertEqual({by[r["episode_id"]]["set"] for r in got}, {"train"})
        self.assertEqual(got[0]["name"], "01-beside-60-left")
        with self.assertRaises(SystemExit):
            D.pick_look([r for r in starts if r["scene"] in ("s0", "s1")], CFG["look"]["walks"])


class TheLayout(Folder):
    def setUp(self):
        super().setUp()
        self.runs = {"walks": self.root / "walks", "routes": self.root / "routes"}
        for run, names in (("walks", ("walks-train", "walks-heldout", "walks-development")), ("routes", ("routes-train", "routes-heldout"))):
            ids = [e for n in names for e in SMALL[n]] + ["s9_a_9"] + (["s1_a_1"] if run == "walks" else [])
            (self.runs[run] / D.RENDER / "clips").mkdir(parents=True)
            put(self.runs[run] / D.RENDER / "windows.jsonl", "".join(json.dumps({"episode_id": e, "k": k, "run": run}) + "\n" for e in ids for k in range(N)))
            for e in ids:
                np.save(self.runs[run] / D.RENDER / "clips" / f"{e}.npy", np.zeros(1))

    def layout(self) -> int:
        return self.run_cmd("layout", "--inputs", self.inputs, "--walks", self.runs["walks"], "--routes", self.runs["routes"], "--out", self.root / "F")

    def test_every_id_once_and_a_route_from_its_new_render(self):
        self.assertEqual(self.layout(), 0)
        rows = D.C.read_jsonl(self.root / "F/windows/main/windows.jsonl")
        self.assertEqual(list(dict.fromkeys(r["episode_id"] for r in rows)), D.all_ids(self.inputs))
        self.assertEqual(len(rows), 6 * N)
        self.assertEqual({r["run"] for r in rows if r["episode_id"] == "s1_a_1"}, {"routes"})
        self.assertIn("/routes/", str((self.root / "F/windows/main/clips/s1_a_1.npy").resolve()))
        self.assertEqual(json.loads((self.root / "F/windows/main/clips_meta.json").read_text())["per_episode"]["s3_a_900003"], {"n_kept": N})

    def test_a_missing_clip_or_a_missing_window_stops(self):
        clip = self.runs["walks"] / D.RENDER / "clips/s2_a_900002.npy"
        clip.rename(clip.with_suffix(".x"))
        with self.assertRaises(FileNotFoundError):
            self.layout()
        clip.with_suffix(".x").rename(clip)
        shutil.rmtree(self.root / "F")
        w = self.runs["routes"] / D.RENDER / "windows.jsonl"
        put(w, "".join(x for i, x in enumerate(w.read_text().splitlines(True)) if i != 4))
        with self.assertRaises(SystemExit):
            self.layout()


class TheEncodersCheck(Folder):
    def go(self, move: float, ids=("s1_a_1", "s2_a_3")) -> int:
        shutil.rmtree(self.inputs / "encoder", ignore_errors=True)
        rng = np.random.default_rng(0)
        for e in ids:
            kept = {k: rng.normal(size=(4, 10, 768)).astype(np.float32) for k in ("t1__two_ear", "t1__swapped")}
            for d, x in ((self.inputs / "encoder/kept", kept), (self.root / "run/features/main/e1", {k: v * np.float32(1 + move) for k, v in kept.items()})):
                d.mkdir(parents=True, exist_ok=True)
                np.savez(d / f"{e}.npz", **x)
        return self.run_cmd("encoder", "--inputs", self.inputs, "--run", self.root / "run", "--out", self.root / "out.json")

    def test_a_small_gap_passes_and_a_larger_one_does_not(self):
        self.assertEqual(self.go(0.001), 0)
        self.assertAlmostEqual(json.loads((self.root / "out.json").read_text())["largest_relative_gap"]["t1__two_ear"], 0.001, places=5)
        self.assertEqual(self.go(0.02), 5)

    def test_one_clip_is_not_enough(self):
        self.assertEqual(self.go(0.001, ids=("s1_a_1",)), 5)

    def test_the_clips_are_loud_long_and_of_two_scenes(self):
        rows = lambda e, n, level: [{"episode_id": e, "level_dbfs": level}] * n
        w = rows("a_a_1", 40, -30.0) + rows("a_a_2", 10, -10.0) + rows("a_a_3", 40, -10.0) + rows("a_a_4", 40, -10.0) + rows("b_a_5", 40, -10.0)
        ids = ["a_a_1", "a_a_2", "a_a_3", "a_a_4", "b_a_5"]
        self.assertEqual(D.pick_known(w, ids, CFG["encoder_check"]), ["a_a_3", "b_a_5"])
        with self.assertRaises(SystemExit):
            D.pick_known(w, ids[:4], CFG["encoder_check"])

    def test_one_window_is_enough_and_another_shape_fails(self):
        a = np.ones((3, 10, 4))
        b = a.copy()
        b[1] *= 1.5
        self.assertAlmostEqual(D.gap(b, a), 0.5)
        self.assertEqual(D.gap(a[:2], a), float("inf"))

    def test_the_time_left_decides(self):
        put(self.root / "meta.json", json.dumps({"timing_s": {"per_window_input_loaded": 3600 / (6 * N * 2)}}))
        for hours, code in ((1.1 + CFG["rental"]["copy_h"] + 0.05, 0), (1.1 + CFG["rental"]["copy_h"] - 0.05, 5)):
            self.assertEqual(self.run_cmd("fits", "--meta", self.root / "meta.json", "--stop-at", int(time.time() + 3600 * hours), "--out", self.root / "t.json"), code)


class TheStore(Folder):
    def setUp(self):
        super().setUp()
        self.run_dir, self.f, rng = self.root / "run", self.root / "F", np.random.default_rng(1)
        self.run_dir.mkdir()
        put(self.f / "windows/main/clips_meta.json", json.dumps({"per_episode": {e: {"n_kept": N} for e in D.all_ids(self.inputs)}}))
        self.kept = {}
        for k, name, width in (("e1", "t1", 768), ("ref", "ild_ipd", 192)):
            (self.f / "features/main" / k).mkdir(parents=True)
            for e in D.all_ids(self.inputs):
                x = {f"{name}__{i}": rng.normal(size=(N, 10, width)).astype(np.float32) for i in ("two_ear", "swapped")}
                np.savez(self.f / "features/main" / k / f"{e}.npz", **x)
                self.kept[e, k] = x
        self.assertEqual(self.run_cmd("store", "--inputs", self.inputs, "--features", self.f, "--run", self.run_dir), 0)
        for s in D.SETS:
            ids = D.TD.read_ids(self.inputs / "lists" / f"{s}.txt")
            put(self.run_dir / "lerobot" / s / "meta/episodes.jsonl", "".join(json.dumps({"episode_index": i, "scene": e.rsplit("_", 1)[0], "trajectory": e.rsplit("_", 1)[1], "length": N}) + "\n" for i, e in enumerate(ids)))
            for i in range(len(ids)):
                put(self.run_dir / "lerobot" / s / f"videos/chunk-000/x/episode_{i:06d}.mp4")

    def check(self) -> int:
        return self.run_cmd("check", "--inputs", self.inputs, "--run", self.run_dir, "--out", self.root / "c.json")

    def test_the_store_holds_the_features_bit_for_bit(self):
        with np.load(self.run_dir / "store/s2_a_900002.npz") as z:
            for key, (k, name) in {"tokens": ("e1", "t1__two_ear"), "tokens_swapped": ("e1", "t1__swapped"), "feats": ("ref", "ild_ipd__two_ear"), "feats_swapped": ("ref", "ild_ipd__swapped")}.items():
                self.assertEqual(z[key].tobytes(), self.kept["s2_a_900002", k][name].tobytes())

    def test_whole_data_passes(self):
        self.assertEqual(self.check(), 0)

    def test_a_missing_video_another_length_or_an_id_too_many_fails(self):
        video = self.run_dir / "lerobot/train/videos/chunk-000/x/episode_000000.mp4"
        video.unlink()
        self.assertEqual(self.check(), 5)
        put(video)
        meta = self.run_dir / "lerobot/heldout/meta/episodes.jsonl"
        text = meta.read_text()
        put(meta, text.replace(f'"length": {N}', f'"length": {N + 1}', 1))
        self.assertEqual(self.check(), 5)
        put(meta, text)
        shutil.copyfile(self.run_dir / "store/s1_a_1.npz", self.run_dir / "store/s1_a_5.npz")
        self.assertEqual(self.check(), 5)


class TheLabels(Folder):
    def setUp(self):
        super().setUp()
        import pyarrow as pa
        import pyarrow.parquet as pq
        import teacher_turns as TT
        self.pa, self.pq = pa, pq
        poses = 3 * N - 2
        for k, s in enumerate(D.SETS):
            rows, listed = [], []
            for i, e in enumerate(x for n in D.SETS[s] for x in SMALL[n]):
                scene, trajectory = e.rsplit("_", 1)
                bend = np.linspace(0, 0.3 + 0.1 * (i + k), 50)
                x, y = 2 * np.sin(bend) / 0.3, 2 * (1 - np.cos(bend)) / 0.3
                rows.append({"scene": scene, "trajectory_id": trajectory, "path_raster_world_x": x.tolist(), "path_raster_world_y": y.tolist(), "start_facing_heading_degrees": 10.0 * i})
                put(self.inputs / ("walks/poses/poses" if trajectory.startswith("9") else "poses/poses") / f"{e}.json", json.dumps({"n_poses": poses}))
                self.write(s, i, TT.build_extrinsics(TT.resample_path(np.c_[x, y], poses)[::3], 10.0 * i))
                listed.append(json.dumps({"episode_index": i, "scene": scene, "trajectory": trajectory, "length": N}))
            put(self.root / "run/lerobot" / s / "meta/episodes.jsonl", "\n".join(listed) + "\n")
            (self.inputs / "videos").mkdir(exist_ok=True)
            pq.write_table(pa.Table.from_pylist(rows), self.inputs / "videos" / f"annotations-{s}.parquet")

    def file(self, s, i) -> Path:
        return self.root / "run/lerobot" / s / f"data/chunk-000/episode_{i:06d}.parquet"

    def write(self, s, i, ext) -> None:
        self.file(s, i).parent.mkdir(parents=True, exist_ok=True)
        self.pq.write_table(self.pa.table({"observation.camera_extrinsic": [m.reshape(-1).tolist() for m in ext]}), self.file(s, i))

    def labels(self) -> tuple:
        rc = self.run_cmd("labels", "--inputs", self.inputs, "--run", self.root / "run", "--out", self.root / "labels.json")
        return rc, json.loads((self.root / "labels.json").read_text(encoding="utf-8"))

    def test_what_the_converter_writes_passes(self):
        rc, out = self.labels()
        self.assertEqual((rc, out["episodes"], out["bad"]), (0, 6, 0))

    def test_a_moved_place_a_turned_heading_or_a_lost_row_fails(self):
        good = V.extrinsics(self.file("train", 0))
        moved, turned = good.copy(), good.copy()
        moved[4, 0, 3] += 0.01
        c, s = np.cos(np.radians(1.0)), np.sin(np.radians(1.0))
        turned[4, :3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ turned[4, :3, :3]
        for ext in (moved, turned, good[:-1]):
            self.write("train", 0, ext)
            rc, out = self.labels()
            self.assertEqual((rc, out["bad"]), (5, 1))
        self.assertEqual(out["missing_or_of_another_length"], 1)
        self.file("train", 0).unlink()
        rc, out = self.labels()
        self.assertEqual((rc, out["bad"], out["missing_or_of_another_length"]), (5, 1, 1))


class TheLook(Folder):
    FRAMES = 12

    def setUp(self):
        super().setUp()
        walks = [{"name": f"0{i}-beside-60-left", "episode_id": f"s{i}_a_900001", "video": f"s{i}_a/900001.mp4", "frames": self.FRAMES} for i in (1, 2)]
        put(self.inputs / "look.json", json.dumps(walks))
        clips = self.root / "clips"
        clips.mkdir()
        for i, w in enumerate(walks):
            to = self.root / "run/videos" / w["video"]
            to.parent.mkdir(parents=True)
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=10", "-frames:v", str(self.FRAMES), "-pix_fmt", "yuv444p", str(to)], check=True)
            np.save(clips / f"{w['episode_id']}.npy", 0.1 * np.ones((2, 44100 * 14), np.float32))
        patch = mock.patch.object(D, "config", lambda: small_config(walks=[[60, 1], [60, 1]]))
        patch.start()
        self.addCleanup(patch.stop)

    def look(self) -> tuple:
        code = self.run_cmd("look", "--inputs", self.inputs, "--run", self.root / "run", "--clips", self.root / "clips", "--out", self.root / "look")
        return code, json.loads((self.root / "look/look.json").read_text())

    def test_the_walks_come_out_playable_with_their_sound(self):
        code, got = self.look()
        self.assertEqual(code, 0, got)
        self.assertEqual([(r["frames"], r["pixels"], r["channels"]) for r in got["walks"]], [(self.FRAMES, "yuv420p", 2)] * 2)
        self.assertEqual(sorted(p.name for p in (self.root / "look").iterdir()), ["01-beside-60-left.mp4", "02-beside-60-left.mp4", "look.json"])

    def test_a_missing_or_a_cut_video_is_not_ok(self):
        video = self.root / "run/videos/s2_a/900001.mp4"
        whole = video.read_bytes()
        video.unlink()
        self.assertEqual(self.look()[0], 5)
        shutil.rmtree(self.root / "look")
        video.write_bytes(whole[:len(whole) // 2])
        self.assertEqual(self.look()[0], 5)


class AllWalksVideos(unittest.TestCase):
    LIMITS = {**CFG["video_check"], "walks": "all"}

    def setUp(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        self.rows, done = [], {"replay": {"frames": [3, 3], "median_mad": 0.0, "max_mad": 0.0}}
        for i, (s, scene) in enumerate((("train", "s2_a"), ("heldout", "s1_a"), ("train", "s1_a"))):
            eid = f"{scene}_{900001 + i}"
            self.rows.append({"set": s, "scene": scene, "donor": f"{scene}_7", "episode_id": eid})
            walk = np.c_[np.arange(0, 1, 0.05), np.full(20, 0.1 * i)]
            asked = W.pose_file(eid, scene, 7, walk[-1], walk, 0.0, np.eye(2), np.zeros(2))
            put(self.root / "in/poses/poses" / f"{eid}.json", json.dumps(asked))
            done[eid] = {"world": [[x, y, 1.3] for x, y in walk], "gs_eye": [f["gs_eye"] for f in asked["frames"]], "gs_forward": [f["gs_forward"] for f in asked["frames"]], "video_frames": 20}
            ext = np.repeat(np.eye(4)[None], 7, axis=0)
            ext[:, :2, 3] = walk[::3]
            root = self.root / s
            n = len(D.C.read_jsonl(root / "meta/episodes.jsonl")) if (root / "meta/episodes.jsonl").exists() else 0
            put(root / "meta/episodes.jsonl", ((root / "meta/episodes.jsonl").read_text() if n else "") + json.dumps({"episode_index": n, "scene": scene, "trajectory": str(900001 + i), "length": 7}) + "\n")
            (root / "data/chunk-000").mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({"observation.camera_extrinsic": [e.reshape(-1).tolist() for e in ext]}), root / "data/chunk-000" / f"episode_{n:06d}.parquet")
        put(self.root / "in/starts.jsonl", "".join(json.dumps(r) + "\n" for r in self.rows))
        put(self.root / "out/rendered.json", json.dumps(done))
        put(self.root / "c.yaml", yaml.safe_dump({"video_check": self.LIMITS}))

    def read(self, *roots) -> tuple:
        with mock.patch("builtins.print"):
            code = V.main(["read", "--config", str(self.root / "c.yaml"), "--inputs", str(self.root / "in"), "--out", str(self.root / "out"), "--converted", *(str(self.root / r) for r in roots)])
        return code, json.loads((self.root / "out/video_check.json").read_text())

    def test_all_walks_scene_by_scene(self):
        self.assertEqual([r["episode_id"] for r in V.choose(self.rows, "all")], ["s1_a_900002", "s1_a_900003", "s2_a_900001"])

    def test_walks_are_found_in_their_own_folder(self):
        code, got = self.read("train", "heldout")
        self.assertEqual((code, got["walks"], got["fail"]), (0, 3, 0))
        self.assertNotIn("s1_a", json.dumps(got))

    def test_a_walk_in_no_folder_or_in_two_fails(self):
        self.assertEqual(self.read("train")[1]["fail"], 1)
        self.assertEqual(self.read("train", "heldout", "heldout")[1]["fail"], 1)

    def test_a_walk_never_rendered_fails(self):
        done = json.loads((self.root / "out/rendered.json").read_text())
        del done["s1_a_900002"]
        put(self.root / "out/rendered.json", json.dumps(done))
        self.assertEqual(self.read("train", "heldout")[0], 5)


class TheMachine(unittest.TestCase):
    def go(self, video="", encoder="", features="", host=0, args=("abc", "4", "99"), leftover=False):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        w, o = root / "mesh", root / "tr/out/side-data-v1"
        exp = w / "repo/hear-lab/experiments/2026-12-05-audio-into-wnm3d"
        block = lambda name, text: f"echo {name} >> {root}/order; mkdir -p {o}/env; echo x > {o}/env/{name}.txt; {text or 'true'} || exit 7; touch {o}/{name.upper()}_DONE\n"
        files = {w / "out/SETUP_DONE": "", w / "out/side-data-v1/env/x": "", w / "inputs/donors/available_ids.txt": "a\n", w / "inputs/lists/train.txt": "a\n", root / "token": "t",
                 w / "miniconda3/etc/profile.d/conda.sh": "conda() { :; }\n", exp / "config-side-data.yaml": "",
                 root / "bin/python": f'#!/bin/bash\n[ "$2" = host ] && exit {host}\nexit 0\n', root / "bin/python3": '#!/bin/bash\nls $2/env/blocks > $2/at-manifest\nexit 0\n',
                 root / "bin/apt-get": "#!/bin/bash\n", root / "bin/nvidia-smi": "#!/bin/bash\n",
                 exp / "src/side_data_blocks/video.sh": block("video", video), exp / "src/side_data_blocks/encoder.sh": block("encoder", encoder), exp / "src/side_data_blocks/features.sh": block("features", features)}
        for p, text in files.items():
            put(p, text)
            p.chmod(0o755)
        env = {**os.environ, "SIDE_ROOT": str(root), "SIDE_TOKEN": str(root / "token"), "PATH": f"{root / 'bin'}:{os.environ['PATH']}"}
        subprocess.run(["bash", str(HERE / "side_data_blocks/run.sh"), *args], env=env, check=False, capture_output=True, timeout=60)
        self.assertFalse((root / "token").exists())
        at = w / "out/side-data-v1/at-manifest"
        self.assertEqual((w / "out/side-data-v1/lists/train.txt").exists(), len(args) == 3)
        order = (root / "order").read_text().split() if (root / "order").exists() else []
        return {p.name for p in (w / "out").iterdir() if p.is_file()} - {"SETUP_DONE"}, at.read_text().split() if at.exists() else [], order

    def test_everything_works(self):
        marks, listed, order = self.go()
        self.assertEqual(marks, {"SOUND_DONE", "WORK_DONE"})
        self.assertLessEqual({"video.log", "encoder.log", "features.log", "FEATURES_DONE"}, set(listed))
        self.assertEqual(order[-1], "features")

    def test_failed_videos_leave_the_features_to_be_made(self):
        marks, listed, order = self.go(video="false")
        self.assertEqual(marks, {"SOUND_DONE", "VIDEO_FAILED", "RUN_FAILED"})
        self.assertIn("FEATURES_DONE", listed)

    def test_a_failed_encoder_set_up_lets_the_videos_end(self):
        marks, listed, order = self.go(encoder="false", video="sleep 2")
        self.assertEqual(marks, {"SOUND_DONE", "FEATURES_FAILED", "RUN_FAILED"})
        self.assertIn("VIDEO_DONE", listed)
        self.assertNotIn("features", order)

    def test_failed_features(self):
        self.assertEqual(self.go(features="false")[0], {"SOUND_DONE", "FEATURES_FAILED", "RUN_FAILED"})

    def test_another_sound_than_the_known_one_stops_everything(self):
        t0 = time.time()
        marks, listed, _ = self.go(host=5, video="sleep 40", encoder="sleep 40")
        self.assertEqual(marks, {"RUN_FAILED"})
        self.assertLess(time.time() - t0, 30)

    def test_wrong_arguments(self):
        self.assertEqual(self.go(args=("abc",))[0], {"RUN_FAILED"})


class TheBlocks(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        m = self.root / "mesh"
        put(self.root / "tr/run_name", "side-data-v1\n")
        put(self.root / "tr/stop_at", f"{int(time.time()) + 3600}\n")
        for f in ("walk-sound/UPLOADED", "inputs/encoder/gain.json", "videos/routes/videos/s/1.mp4", "videos/walks/video_check.json", "videos/walks/video_walks.jsonl", "out/side-data-v1/steps.log",
                  "features/features/main/e1/features_meta.json", "features/features/main/ref/features_meta.json"):
            put(m / f)

    def walk(self, block: str, *args) -> list:
        env = {**os.environ, "TRAIN_DRY": "1", "TRAIN_DRY_ROOT": str(self.root), "TRAIN_DRY_PY": sys.executable}
        got = subprocess.run(["bash", str(HERE / "side_data_blocks" / f"{block}.sh"), *args], env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
        self.assertTrue((self.root / f"tr/out/side-data-v1/{block.upper()}_DONE").exists())
        lines = [x[3:] for x in dry_lines(self.root) if x[1] == block]
        for x in lines:
            if x[0] == "python" and x[1].endswith(".py") and "convert_interiorgs" not in x[1]:
                script = next(p for p in (Path(x[1]), HERE / x[1]) if p.is_file())
                parse_with_real_parser(script, x[2:])
        return lines

    def names(self, lines) -> list:
        return [f"{Path(x[1]).name} {x[2]}" if not x[2].startswith("--") else Path(x[1]).name for x in lines if x[0] == "python" and x[1].endswith(".py")]

    def test_the_videos_block(self):
        got = self.names(self.walk("video"))
        self.assertEqual(got, ["side_loop.py exp-config", "export_walks.py render", "export_poses.py", "stopa_measure.py poses-check"]
                         + ["convert_interiorgs_to_lerobot.py", "stopa_measure.py keys-check"] * 3 + ["export_walks.py read"])

    def test_the_features_block(self):
        got = self.names(self.walk("features", "8"))
        self.assertEqual(got, ["side_data.py layout", "stopd_audio.py", "stopd_audio.py", "side_data.py encoder", "side_data.py fits", "stopd_audio.py", "side_data.py store", "side_data.py check"])

    def test_without_videos_the_last_check_is_left_out(self):
        put(self.root / "mesh/out/VIDEO_FAILED")
        self.assertNotIn("side_data.py check", self.names(self.walk("features", "8")))

    def test_the_encoder_block_is_the_driving_tests_own(self):
        self.assertEqual(self.names(self.walk("encoder")), ["fetch.py model", "check_pins.py"])


class TheRooms(unittest.TestCase):
    def go(self, hf: str) -> tuple:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        exp = root / "tr/repo/hear-lab/experiments/2026-12-05-audio-into-wnm3d"
        shutil.copytree(HERE / "train_blocks", exp / "src/train_blocks")
        v = exp / "src/train_blocks/vars.sh"
        text = v.read_text(encoding="utf-8")
        v.write_text(text.replace("/workspace", str(root)).replace("/dev/shm/hft", str(root / "token")), encoding="utf-8")
        parquet = text.split("PARQUET_SHA=")[1].split()[0]
        put(exp / "results/train-inputs-v2/available_ids.txt", "".join(f"s{i}_a_1\n" for i in range(5)))
        put(exp / "results/train-inputs-v2/manifest.sha256", "x  available_ids.txt\n")
        for p, line in {"tr/run_name": "r", "tr/stop_at": "9999999999", "token": "t", "gn0/miniconda3/etc/profile.d/conda.sh": "conda() { :; }", "gn0/GN0/x": ""}.items():
            put(root / p, line + "\n")
        n = root / "calls"
        for name, line in {"hf": f'echo x >> {n}; N=$(wc -l < {n} | tr -d " "); while [ $# -gt 0 ]; do [ "$1" = --local-dir ] && D=$2; case $1 in s*_a/*|*.parquet) W="$W $1";; esac; shift; done\n{hf}\nfor f in $W; do mkdir -p $D/$(dirname $f); echo x > $D/$f; done',
                           "sha256sum": f"if [ \"$1\" = -c ]; then cat > /dev/null; else [ -s $1 ] || exit 1; fi; echo {parquet}", "python3": "exit 0"}.items():
            put(root / "bin" / name, "#!/bin/bash\n" + line + "\n")
            (root / "bin" / name).chmod(0o755)
        env = {**os.environ, "HUB_WAIT_S": "0", "PATH": f"{root / 'bin'}:{os.environ['PATH']}"}
        env.pop("TRAIN_DRY", None)
        got = subprocess.run(["bash", str(exp / "src/train_blocks/dl_gn0.sh")], env=env, capture_output=True, text=True, timeout=60)
        rooms = len(list((root / "gn0/GN0/data/scene_datasets/InteriorGS").glob("*/labels.json")))
        return got.returncode, (root / "tr/out/r/DL_GN0_DONE").exists(), rooms, got.stdout

    def test_a_refused_call_is_tried_again(self):
        self.assertEqual(self.go('[ $N = 4 ] && { echo "429 Client Error"; exit 1; }')[:3], (0, True, 5))

    def test_a_call_that_ends_early_without_an_error_is_tried_again(self):
        self.assertEqual(self.go("[ $N = 4 ] && exit 0")[:3], (0, True, 5))

    def test_the_first_file_is_tried_again_too(self):
        self.assertEqual(self.go("[ $N = 1 ] && exit 0")[:3], (0, True, 5))

    def test_a_refused_token_is_not_tried_again(self):
        code, done, _, out = self.go('[ $N -ge 2 ] && { echo "401 Client Error"; exit 1; }')
        self.assertNotEqual(code, 0)
        self.assertFalse(done)
        self.assertNotIn("of 12", out)

    def test_a_hub_that_never_answers_fails(self):
        code, done, _, out = self.go("[ $N -ge 4 ] && exit 1")
        self.assertNotEqual(code, 0)
        self.assertFalse(done)
        self.assertIn("try 12 of 12", out)


if __name__ == "__main__":
    unittest.main()

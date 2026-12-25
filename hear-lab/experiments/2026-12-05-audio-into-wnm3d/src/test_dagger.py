"""Tests of the DAgger collection and of the two-source training data (PLAN amendment 2026-12-24, fix (d)): the client
hook on a made-up agent with GN0's call order (Hook), the collection's inputs and its check (Inputs, Check), the join and
the equal draw (Draw), the launcher's refusals (Launcher). Run from this folder:
/opt/homebrew/bin/python3.11 -m unittest test_dagger"""
from __future__ import annotations

import collections
import contextlib
import functools
import io
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

import dagger_client as DC
import dagger_data as DD
import dagger_windows as DW
import stopa_common as C
import stope_lib as L

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
S1 = EXP.parent / "2026-11-21-rung1-wnm3d-baseline"
CONFIG = EXP / "config-train-dagger.yaml"
STATS = {"q01": [-0.41, -0.59, -0.87], "q99": [0.61, 0.6, 0.82]}


class Session:
    def __init__(self, condition="intact", features=True, out="."):
        self.out, self.frame = Path(out), 0
        self.condition, self.features, self.calls, self.eid, self.k = condition, features, [], "0001_1_5", 0
        self.agent = None

    def audio_for_query(self):
        t = np.full((10, 768), self.k, np.float32)
        f = np.full((10, 192), -self.k, np.float32)
        self.k += 1
        row = {"episode_id": self.eid, "step_idx": self.agent.step_idx, "query_index": self.k - 1, "frame_index": self.agent.step_idx,
               "window_sha256": "w", "tokens_sha256": L.array_sha256(t), "feats_sha256": L.array_sha256(f)}
        return L.wire_payload(t, 1.0, self.k - 1, self.agent.step_idx, feats=f), row


def agent_module(session, audio=True):
    class Collector:
        def __init__(self, root):
            self.output_root, self.n, self.asked = root, 0, []

        def collect(self, *, episode_id, query_step):
            self.asked.append(query_step)
            session.calls += ["planned"] * 32
            self.n += 1
            return Path(self.output_root) / f"episode_{self.n - 1:06d}.parquet"

    class RemoteNavAgent:
        def __init__(self, root):
            self.dagger_collector = Collector(root) if root else None
            self.step_idx, self.pending, self.taught = 0, 0, 0

        def act(self, observations, info):
            if not self.pending:
                self._query_new_actions(observations, None)
                self._collect_dagger_after_action(observations, info, None)
                self.pending = 8
            else:
                self._collect_dagger_after_action(observations, info, None)
            self.pending -= 1
            self.step_idx += 1

        def _pop_teacher_action(self, sim):
            self.taught += 1

        def _query_new_actions(self, observations, sim):
            if audio:
                session.audio_for_query()

        def _collect_dagger_after_action(self, observations, info, sim):
            if self.step_idx > 0:
                self.dagger_collector.collect(episode_id=session.eid, query_step=self.step_idx)

    return types.SimpleNamespace(RemoteNavAgent=RemoteNavAgent)


class Tmp(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)


class Hook(Tmp):
    def start(self, root="w", cap=600, clock=lambda: 0.0, **k):
        s = Session(out=self.d)
        (self.d / "w" / "meta").mkdir(parents=True, exist_ok=True)
        w = DC.Windows(s, self.d / "w", cap, clock)
        m = agent_module(s, **k)
        with contextlib.redirect_stderr(io.StringIO()):
            DC.wrap_agent(m, w)
        s.agent = m.RemoteNavAgent(self.d / root if root else None)
        return s, w, s.agent

    def test_a_window_only_at_a_query_with_that_querys_audio(self):
        s, w, a = self.start()
        for step in range(20):
            s.calls = ["agent"]
            a.act({}, {})
            self.assertEqual(s.calls, ["agent"])
        self.assertEqual(a.dagger_collector.asked, [8, 16])
        rows = C.read_jsonl(self.d / "w" / DC.AUDIO_ROWS)
        self.assertEqual([(r["episode_index"], r["query_step"], r["query_index"]) for r in rows], [(0, 8, 1), (1, 16, 2)])
        for i, r in enumerate(rows):
            z = DD.load_audio(self.d / "w", i)
            self.assertEqual((z["tokens"][0, 0], z["feats"][0, 0]), (i + 1, -i - 1))
            self.assertEqual(L.array_sha256(z["tokens"]), r["tokens_sha256"])

    def test_the_cap_ends_the_client_at_the_start_of_a_step(self):
        now = [0.0]
        s, w, a = self.start(cap=1, clock=lambda: now[0])
        for _ in range(9):
            a.act({}, {})
        now[0] = 60.0
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            a.act({}, {})
        self.assertEqual((cm.exception.code, a.step_idx), (0, 9))
        self.assertEqual(json.loads((self.d / "w" / DC.END_FILE).read_text())["windows"], 1)

    def test_the_teachers_steps_are_listed(self):
        s, w, a = self.start()
        for s.frame in (3, 7):
            a._pop_teacher_action(None)
        self.assertEqual((a.taught, C.read_jsonl(self.d / "dagger_teacher_steps.jsonl")), (2, [{"episode_id": s.eid, "frame": 3}, {"episode_id": s.eid, "frame": 7}]))

    def test_the_early_read(self):
        def go(step, minutes=20, acts=9):
            now = [0.0]
            s, w, a = self.start(clock=lambda: now[0])
            for _ in range(acts):
                a.act({}, {})
            (self.d / "stope_client_frames.jsonl").write_text("".join(json.dumps({"episode_id": s.eid, "frame": k, "eye": [step * k, 0, 1], "forward": [1, 0, 0]}) + "\n" for k in range(9)))
            now[0] = 60.0 * minutes
            with contextlib.redirect_stderr(io.StringIO()):
                a.act({}, {})
                a.act({}, {})

        for ok in (dict(step=0.14), dict(step=0.35, minutes=19.9)):
            go(**ok)
            self.assertFalse((self.d / "w" / DC.END_FILE).exists())
        for bad, says in ((dict(step=0.35), "above 0.25 m"), (dict(step=0.14, acts=8), "no window is written")):
            with self.assertRaises(SystemExit) as cm:
                go(**bad)
            self.assertEqual(cm.exception.code, DC.EXIT_BROKEN)
            self.assertIn("the early read: ", json.loads((self.d / "w" / DC.END_FILE).read_text())["ended_by"])
            self.assertIn(says, (self.d / "w" / DC.END_FILE).read_text())

    def test_refusals(self):
        for s in (Session("swapped"), Session(features=False)):
            with self.assertRaises(RuntimeError):
                DC.Windows(s, self.d, 1)
        for k in ({"audio": False}, {"root": None}, {"root": "elsewhere"}):
            with self.assertRaises(RuntimeError, msg=str(k)):
                self.start(**k)[2].act({}, {})
        s, w, a = self.start()
        a.step_idx = 8
        s.eid = "0002_7_3"
        w.given = lambda f=w.given: (f()[0], dict(f()[1], episode_id="0001_1_5"))
        with self.assertRaises(RuntimeError):
            a.act({}, {})


def extrinsics(n, bend=0.0, step=0.14):
    e = np.repeat(np.eye(4, dtype=np.float32)[None], n, 0)
    for i in range(n):
        h = bend * i
        f = np.array([np.cos(h), np.sin(h), 0.0])
        e[i, :3, :3] = np.column_stack([[-f[1], f[0], 0.0], [0.0, 0.0, 1.0], f])
        e[i, :3, 3] = [step * i, 0.0, 1.0] if i == 0 else e[i - 1, :3, 3] + step * f
    return e


@functools.lru_cache(maxsize=None)
def video(frames: int) -> bytes:
    import cv2
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "v.mp4"
        w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 32))
        for i in range(frames):
            w.write(np.full((32, 32, 3), 3 * i, dtype=np.uint8))
        w.release()
        return p.read_bytes()


def write_windows(root: Path, ids, **parquet):
    import pyarrow as pa
    import pyarrow.parquet as pq
    (root / "meta").mkdir(parents=True)
    (root / DC.AUDIO_DIR).mkdir()
    (root / "meta" / "info.json").write_text(json.dumps({"conversion": dict(DW.RECIPE, format=DD.FORMAT)}))
    rows = {"episodes": [], "step_filter": [], "audio_windows": []}
    rng = np.random.default_rng(0)
    for i, e in enumerate(ids):
        rows["episodes"].append({"episode_index": i, "length": 66, "scene": e.split("_")[0], "trajectory": e, "source_episode_id": e, "query_step": 8 + i})
        rows["step_filter"].append({"episode_index": i, "step_indices": [k for k in range(66) if k != 33]})
        z = {"tokens": rng.standard_normal(DD.TOKENS).astype(np.float32), "feats": rng.standard_normal(DD.FEATS).astype(np.float32)}
        np.savez(root / DC.AUDIO_DIR / f"episode_{i:06d}.npz", **z)
        rows["audio_windows"].append({"episode_index": i, "episode_id": e, "query_step": 8 + i, "tokens_sha256": L.array_sha256(z["tokens"]),
                                      "feats_sha256": L.array_sha256(z["feats"])})
        p = root / "data" / f"chunk-{i // 1000:03d}" / f"episode_{i:06d}.parquet"
        v = root / "videos" / f"chunk-{i // 1000:03d}" / "observation.images.rgb" / f"episode_{i:06d}.mp4"
        p.parent.mkdir(parents=True, exist_ok=True)
        v.parent.mkdir(parents=True, exist_ok=True)
        v.write_bytes(video(66))
        pq.write_table(pa.table({"observation.camera_extrinsic": extrinsics(66, **parquet).tolist()}), p)
    for k, r in rows.items():
        (root / "meta" / f"{k}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in r))


class Data(Tmp):
    TRAIN = ["0001_1_5", "0001_1_6", "0002_7_3"]

    def config(self, **windows):
        (self.d / "train.txt").write_text("\n".join(self.TRAIN))
        (self.d / "held.txt").write_text("0009_9_1\n")
        sha = {k: C.sha256_file(self.d / f"{k}.txt") for k in ("train", "held")}
        (self.d / "counts.json").write_text(json.dumps({"splitrun": {"heldout_share": 0.25, "train_ids_sha256": sha["train"],
                                                                     "heldout_ids_sha256": sha["held"]}}))
        (self.d / "metadata.json").write_text(json.dumps({"interiorgs": {"statistics": {"action": {"nav_delta": STATS}}}}))
        cfg = C.load_config(CONFIG, allow_pending=True)
        cfg["train"].update(train_ids_file=str(self.d / "train.txt"), heldout_ids_file=str(self.d / "held.txt"), heldout_share=0.25,
                            train_ids_sha256=sha["train"], heldout_ids_sha256=sha["held"])
        cfg["windows"].update({"base_starts": 30, "min_windows": 3, "min_scenes": 2, "statistics_file": str(self.d / "metadata.json"),
                               "statistics_sha256": C.sha256_file(self.d / "metadata.json"), **windows})
        return cfg


class Check(Data):
    def result(self, ids=None, change=None, forbid=(), parquet=None, **windows):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "w"
            write_windows(root, ids or self.TRAIN, **(parquet or {}))
            if change:
                change(root)
            return DW.check(self.config(**windows), root, set(forbid))

    def test_pass_and_what_it_reports(self):
        r = self.result()
        self.assertEqual((r["result"], r["windows"], r["scenes"], r["training_scenes"]), ("COLLECTION PASS", 3, 2, 2))
        self.assertEqual(r["labels"]["outside_train_fs1_limits"]["share_of_labels"], 0.0)
        self.assertEqual(r["labels"]["teacher_first_block_under_0.15_m"], 0)
        r = self.result(parquet={"bend": 0.25})
        self.assertGreater(r["labels"]["outside_train_fs1_limits"]["share_by_channel"]["turn"], 0.8)
        self.assertEqual(self.result(parquet={"step": 0.0})["labels"]["teacher_first_block_under_0.15_m"], 3)

    def test_how_the_pass_ended_is_reported(self):
        root = self.d / "w"
        write_windows(root, self.TRAIN)
        ends = lambda **k: DW.check(self.config(), root, set(), **k)["ended_by"]
        self.assertEqual((ends(), ends(client_exit=0)), ("not said", "all routes done"))
        self.assertIn("exited 3", ends(client_exit=3))
        (root / DC.END_FILE).write_text(json.dumps({"ended_by": "cap"}))
        self.assertEqual(ends(client_exit=0), "cap")

    def test_too_few_is_a_miss(self):
        self.assertEqual(self.result(min_windows=4)["result"], "COLLECTION MISS: 3 windows, at least 4 are needed")
        self.assertEqual(self.result(min_scenes=3)["result"], "COLLECTION MISS: 2 scenes, at least 3 are needed")
        self.assertEqual(self.result(ids=["0001_1_5"] * 3)["result"], "COLLECTION MISS: 1 scenes, at least 2 are needed")

    def test_anything_wrong_with_a_window_is_broken(self):
        def edit(name, old, new):
            def go(root):
                p = root / "meta" / name
                text = p.read_text()
                self.assertIn(old, text)
                p.write_text(text.replace(old, new, 1))
            return go

        def swap(root):
            a, b = (root / DC.AUDIO_DIR / f"episode_00000{i}.npz" for i in (0, 1))
            raw = a.read_bytes()
            a.write_bytes(b.read_bytes())
            b.write_bytes(raw)

        def cut(root):
            p = root / DC.AUDIO_ROWS
            p.write_text("".join(p.read_text().splitlines(True)[:-1]))

        for change in (edit("info.json", '"stop_radius_m": 1.5', '"stop_radius_m": 1.0'), edit("episodes.jsonl", '"query_step": 8', '"query_step": 9'),
                       edit("step_filter.jsonl", "[0, 1,", "[0, 33,"), edit("episodes.jsonl", '"episode_index": 1', '"episode_index": 5'),
                       swap, cut, lambda r: (r / DC.AUDIO_DIR / "episode_000002.npz").unlink(),
                       lambda r: next(r.glob("videos/*/*/episode_000001.mp4")).unlink(),
                       lambda r: next(r.glob("data/*/episode_000001.parquet")).unlink()):
            self.assertTrue(self.result(change=change)["result"].startswith("COLLECTION BROKEN"))
        for raw in (b"not a video", video(65)):
            r = self.result(change=lambda r: next(r.glob("videos/*/*/episode_000001.mp4")).write_bytes(raw))
            self.assertRegex(r["result"], "^COLLECTION BROKEN: window 1: (0|65) readable video frames, not 66$")
        self.assertIn("a label that is not a number", self.result(parquet={"step": float("nan")})["result"])
        self.assertTrue(self.result(ids=self.TRAIN + ["0009_9_1"])["result"].startswith("COLLECTION BROKEN"))
        self.assertTrue(self.result(forbid=["0002_7_3"])["result"].startswith("COLLECTION BROKEN"))


class Inputs(Tmp):
    def test_the_order_goes_round_the_scenes(self):
        ids = [f"{s:04d}_1_{k}" for s in range(6) for k in range(1 + s)]
        o = DW.round_the_scenes(ids, 1)
        self.assertEqual(sorted(o), sorted(ids))
        self.assertEqual(len({DW.scene_of(e) for e in o[:6]}), 6)
        self.assertEqual(len({DW.scene_of(e) for e in o[6:11]}), 5)
        self.assertEqual(o, DW.round_the_scenes(ids[::-1], 1))
        self.assertNotEqual(o, DW.round_the_scenes(ids, 2))

    def test_the_longest_routes(self):
        self.assertEqual(DW.longest({"b", "a", "c", "d"}, {"a": 2.0, "b": 2.0, "c": 9.0, "d": 1.0}, 3), ["c", "a", "b"])

    def test_the_clients_settings(self):
        base = {"EVAL": {"X": 1}, "TASK_CONFIG": {"ENVIRONMENT": {"ITERATOR_OPTIONS": {"SHUFFLE": True, "GROUP_BY_SCENE": False}},
                                                  "DATASET": {"DATA_PATH": "test", "SCENES_DIR": "s"}}}
        (self.d / "b.yaml").write_text(yaml.safe_dump(base))
        DW.main(["exp-config", "--base", str(self.d / "b.yaml"), "--out", str(self.d / "e.yaml")])
        e = yaml.safe_load((self.d / "e.yaml").read_text())
        base["TASK_CONFIG"]["ENVIRONMENT"]["ITERATOR_OPTIONS"]["SHUFFLE"] = False
        base["TASK_CONFIG"]["DATASET"]["DATA_PATH"] = DW.TRAIN_PARQUET
        self.assertEqual(e, base)
        DW.main(["step1-config", "--base", str(S1 / "config.yaml"), "--exp-config", "/m/e.yaml", "--out", str(self.d / "s.yaml")])

        def emit(cfg, what):
            r = subprocess.run([sys.executable, str(S1 / "src" / "build_commands.py"), "--config", str(cfg), "--emit", what, "--result-dir", "r"],
                               capture_output=True, text=True, check=True)
            return r.stdout.split("\0")

        for what in ("server", "server-env", "server-banner", "client", "client-banner"):
            a, b = emit(S1 / "config.yaml", what), emit(self.d / "s.yaml", what)
            self.assertEqual([(x, y) for x, y in zip(a, b) if x != y],
                             {"client": [("configs/gn_bench/interiorgs/test_unseen.yaml", "/m/e.yaml")],
                              "client-banner": [("Experiment config: configs/gn_bench/interiorgs/test_unseen.yaml", "Experiment config: /m/e.yaml")]}.get(what, []))

    def test_the_config_is_train_fs1s_apart_from_the_windows(self):
        a, b = (yaml.safe_load(p.read_text()) for p in (EXP / "config-train-fs1.yaml", CONFIG))
        w = b.pop("windows")
        self.assertEqual((a.pop("run_name"), b.pop("run_name")), ("train-fs1", "train-dagger-r2"))
        for x in (a, b):
            x["machine"].pop("stop_hours")
        self.assertEqual(a, b)
        self.assertEqual((w["base_starts"], w["min_windows"], w["min_scenes"], w["cap_min"]), (13168, 2000, 50, 600))
        served = yaml.safe_load((EXP / "config-eval-fs1.yaml").read_text())["server"]["trained_weights"]["metadata"]
        self.assertEqual((w["statistics_file"], w["statistics_sha256"]), (served["file"], served["sha256"]))


class Tag:
    value = "interiorgs"


class DS:
    tag = Tag()

    def __init__(self, path, step_filter):
        self.dataset_path, self.step_filter, self.trajectory_ids = path, step_filter, np.arange(len(step_filter))
        self.set_transforms_metadata = lambda m: setattr(self, "metadata", m)


class Draw(Data):
    def setUp(self):
        super().setUp()
        write_windows(self.d / "w", self.TRAIN)
        (self.d / "base" / "meta").mkdir(parents=True)
        (self.d / "base" / "meta" / "info.json").write_text(json.dumps({"conversion": {"source": "x"}}))
        schema = types.ModuleType("gammanav.vln.data.schema")
        schema.DatasetMetadata = types.SimpleNamespace(model_validate=lambda m: m)
        p = mock.patch.dict(sys.modules, {**{k: types.ModuleType(k) for k in ("gammanav", "gammanav.vln", "gammanav.vln.data")},
                                          "gammanav.vln.data.schema": schema})
        p.start()
        self.addCleanup(p.stop)

    def mixture(self, held_weight=0.0, windows=(0.3, 0.3, 0.4)):
        base = DS(self.d / "base", {0: np.arange(10), 1: np.arange(20), 2: np.arange(7)})
        win = DS(self.d / "w", {i: np.array([33]) for i in range(3)})
        return types.SimpleNamespace(datasets=[base, win], _trajectory_sampling_weights=[np.array([0.5, 0.5, held_weight]), np.array(windows)],
                                     _dataset_sampling_weights=np.array([0.9, 0.1]), merged_metadata={"interiorgs": "computed"})

    def test_every_start_has_the_same_chance(self):
        m = self.mixture()
        r = DD.join(m, self.config(), self.d / "w")
        self.assertEqual((r["base_starts"], r["windows"]), (30, 3))
        chance = [p * q / len(d.step_filter[t]) for d, p, per in zip(m.datasets, m._dataset_sampling_weights, m._trajectory_sampling_weights)
                  for t, q in enumerate(per) if q > 0]
        np.testing.assert_allclose(chance, 1 / 33)
        self.assertEqual(m._trajectory_sampling_weights[0][2], 0.0)
        for d in m.datasets:
            self.assertEqual(d.metadata["statistics"]["action"]["nav_delta"], STATS)
        self.assertIs(m.merged_metadata["interiorgs"], m.datasets[1].metadata)

    def test_refusals(self):
        for m, c in ((self.mixture(held_weight=0.1), {}), (self.mixture(), {"base_starts": 31}), (self.mixture(), {"min_windows": 4}),
                     (self.mixture(windows=(0.5, 0.5, 0.0)), {"min_windows": 2}), (self.mixture(), {"statistics_sha256": "0" * 64})):
            with self.assertRaises(RuntimeError):
                DD.join(m, self.config(**c), self.d / "w")
        m = self.mixture()
        m.datasets.pop()
        with self.assertRaises(RuntimeError):
            DD.join(m, self.config(), self.d / "w")
        with self.assertRaises(RuntimeError):
            DD.join(self.mixture(), self.config(), self.d / "base")
        (self.d / "w" / DC.AUDIO_DIR / "episode_000001.npz").unlink()
        with self.assertRaises(OSError):
            DD.join(self.mixture(), self.config(), self.d / "w")

    def test_the_audio_comes_from_the_starts_own_source(self):
        calls = []
        base = types.SimpleNamespace(_keys_for=lambda d: {0: {"key": "b"}}, tokens=lambda *a: calls.append(a) or "base")
        s, m = DD.TwoStores(base), self.mixture()
        self.assertEqual((s.tokens(m.datasets[0], 0, 4), s._keys_for(m.datasets[0])[0]["key"]), ("base", "b"))
        got = s.tokens(m.datasets[1], 2, 33)
        np.testing.assert_array_equal(got["intact"], DD.load_audio(self.d / "w", 2)["tokens"])
        self.assertEqual((sorted(got), s._keys_for(m.datasets[1])[2]["key"], len(calls)), (["feats", "intact"], "0002_7_3", 1))
        with self.assertRaises(IndexError):
            s.tokens(m.datasets[1], 2, 32)

    def test_the_second_folder_in_the_releases_spec(self):
        spec = [{"dataset_path": {"interiorgs": ["data/base"]}, "dataset_weight": 1.0, "distribute_weights": True}]
        out = DD.add_source(spec, self.d / "w")
        self.assertEqual(out, [dict(spec[0], dataset_path={"interiorgs": ["data/base", str(self.d / "w")]})])
        self.assertEqual(spec[0]["dataset_path"], {"interiorgs": ["data/base"]})
        for bad, w in ((spec * 2, "w"), (out, "w"), (spec, "base")):
            with self.assertRaises(RuntimeError):
                DD.add_source(bad, self.d / w)


class Launcher(Tmp):
    def test_refusals(self):
        for n in ("ids", "e.yaml"):
            (self.d / n).write_text("a\n")
        base = ["bash", "stope_run.sh", "--run-root", str(self.d), "--ids", str(self.d / "ids"), "--repo-commit", "c", "--config", str(EXP / "config-eval-fs1.yaml"),
                "--scenes-root", "S", "--rlr-root", "R", "--hrtf", "H", "--sound", "W", "--e1-model-dir", "M", "--gain-file", "G"]
        e, d = ["--exp-config", str(self.d / "e.yaml")], ["--dagger-root", str(self.d / "new")]
        for extra, text in ((["--variant", "Z0", *e], "for T"), (["--variant", "T", *d, "--cap-min", "5"], "--exp-config"),
                            (["--variant", "T", *e, *d], "whole minutes"), (["--variant", "T", *e, *d, "--cap-min", "0"], "whole minutes"),
                            (["--variant", "T", *e, "--cap-min", "5"], "does not exist"),
                            (["--variant", "T", *e, "--dagger-root", str(self.d), "--cap-min", "5"], "does not exist"),
                            (["--variant", "T", "--condition", "swapped", *e, *d, "--cap-min", "5"], "intact audio"),
                            (["--variant", "T", *e, *d, "--cap-min", "5"], "Linux")):
            r = subprocess.run(base + extra, cwd=HERE, capture_output=True, text=True)
            self.assertEqual(r.returncode, 1)
            self.assertIn(text, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()

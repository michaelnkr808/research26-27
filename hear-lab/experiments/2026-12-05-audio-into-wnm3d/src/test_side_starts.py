#!/usr/bin/env python3
"""Tests of the starts beside or behind the robot: the draw, the walks, the host check, the video check and the probe's rule.

  python -m unittest test_side_starts
"""
import contextlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_walks as V  # noqa: E402
import side_gate as GATE  # noqa: E402
import side_probe as P  # noqa: E402
import side_starts as S  # noqa: E402
import side_walks as W  # noqa: E402

LIMITS = {"eye_max_m": 0.001, "eye_gs_max_m": 0.05, "yaw_max_deg": 0.1, "walks": 1}


def place(scene, target, open_left=True, open_right=True, at_2_m=None):
    turned = {}
    for a in S.AZIMUTHS:
        side = 1 if a > 0 else -1
        turned[str(a)] = {"in_picture": abs(a) < 50, "arc_clear_m": 0.5 if (open_left if side > 0 else open_right) else 0.0,
                          "both_ways_m": [0.5 if open_left else 0.0, 0.5 if open_right else 0.0], "at_2_m_deg": (at_2_m or abs(a)) * side, "walk_m": 5.0}
    return {"scene": scene, "id": target, "at_m": 0.0, "target": target, "turned": turned}


class TheDraw(unittest.TestCase):
    def test_sides_and_parts_come_out_even_and_no_target_twice(self):
        rows = [place(f"s{i}", t) for i in range(20) for t in range(3)]
        got = S.pick(rows, ("beside", "behind to one side"), 2)
        self.assertEqual(len(got), 40)
        for p in ("beside", "behind to one side"):
            for s in (1, -1):
                self.assertEqual(sum(r["part"] == p and r["side"] == s for r in got), 10)
        self.assertEqual(len({(r["scene"], r["target"]) for r in got}), 40)
        self.assertTrue(all(np.sign(r["azimuth"]) == r["side"] for r in got))
        self.assertEqual({abs(r["azimuth"]) for r in got}, {60, 75, 90, 105, 120, 135, 150})

    def test_a_place_with_one_open_side_is_not_used(self):
        r = place("s", 1, open_right=False)
        self.assertFalse(S.usable(r, (90,), 1))
        self.assertTrue(S.usable(r, (90,), 1, both_ways=False))
        self.assertFalse(S.usable(r, (90,), -1, both_ways=False))

    def test_in_the_picture_or_off_the_source_side_after_2_m_is_not_used(self):
        self.assertFalse(S.usable(place("s", 1), (45,), 1))
        self.assertFalse(S.usable(place("s", 1, at_2_m=-10), (90,), 1))


class TheTestSet(unittest.TestCase):
    def test_a_scene_of_another_set_is_refused(self):
        import side_floor as FL
        import stopb_lib as sb
        with tempfile.TemporaryDirectory() as t:
            for s in ("a", "b"):
                (Path(t) / "floor" / s).mkdir(parents=True)
                (Path(t) / "floor" / s / "labels.json").write_text("", encoding="utf-8")
            (Path(t) / "scenes.jsonl").write_text("", encoding="utf-8")
            a = types.SimpleNamespace(floor=Path(t) / "floor", results=None, check3=Path(t))
            for others, mirrored, split, ok in (({"c"}, {"d"}, "abc", True), ({"a"}, {"d"}, "abc", False), ({"c"}, {"b"}, "abc", False), ({"c"}, {"d"}, "ac", False)):
                with mock.patch.object(W, "scenes_of", lambda res: {"heldout": ("train_seen", others)}), mock.patch.object(sb, "mirrored_scenes", lambda x: mirrored), \
                        mock.patch.object(S, "rows_of", lambda res, name: dict.fromkeys(split)):
                    if ok:
                        self.assertEqual(W.test_scenes_of(a), {"test": ("test_unseen", {"a", "b"})})
                    else:
                        self.assertRaisesRegex(SystemExit, "REFUSED", W.test_scenes_of, a)


class TheWalks(unittest.TestCase):
    def route(self):
        return np.c_[np.arange(0, 6, 0.05), np.zeros(120)]

    def test_the_arc_leaves_along_the_heading_turns_to_its_side_and_ends_with_the_route(self):
        for side in (1, -1):
            for new, rest in S.arc_walk(np.zeros(2), side * -math.pi / 2, side, self.route()):
                first = new[1] - new[0]
                self.assertLess(V.angle(math.degrees(math.atan2(first[1], first[0])), -90 * side), 3)
                self.assertLess(np.linalg.norm(np.diff(new, axis=0), axis=1).max(), 0.11)
                np.testing.assert_allclose(rest[-1], self.route()[-1])

    def test_the_collectors_rules(self):
        p = W.resample(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.02]]))
        self.assertEqual(len(p), math.ceil(2.02 / 0.05) + 1)
        np.testing.assert_allclose(p[[0, -1]], [[0, 0], [1, 1.02]])
        y = W.yaws(np.c_[np.arange(0, 2, 0.05), np.zeros(40)], 1.0)
        self.assertEqual(y[0], 1.0)
        self.assertTrue(0 < y[1] < 1.0 and abs(y[10]) < 1e-12)

    def test_the_converter_leaves_the_walk_where_it_is(self):
        import teacher_turns as TT
        new, rest = next(S.arc_walk(np.zeros(2), -math.pi / 2, 1, self.route()))
        cut = W.resample(np.concatenate([new, rest]))
        walk = W.settle(cut)
        self.assertEqual(len(walk), len(cut))
        self.assertLess(np.linalg.norm(TT.resample_path(walk, len(walk)) - walk, axis=1).max(), 1e-4)

    def test_a_pose_file_has_what_the_renderer_checks(self):
        walk = self.route()
        A = np.array([[0.0, -1.0], [1.01, 0.0]])
        p = W.pose_file("a_b_900001", "a_b", 7, walk[-1], walk, 40.0, A, np.array([1.0, 2.0]))
        self.assertEqual((p["n_frames"], p["n_poses"], p["error"], p["listener_height_m"]), (120, 120, None, 1.3))
        self.assertTrue(all(f["gs_eye"][2] == 1.3 for f in p["frames"]))
        np.testing.assert_allclose(np.array(p["world_xy"]), walk)
        t = W.yaws(walk, math.radians(40.0))
        for f, (x, y), a in zip(p["frames"], walk, t):
            np.testing.assert_allclose(f["gs_eye"][:2], [1.0 - y, 2.0 + 1.01 * x])
            want = np.array([-math.sin(a), 1.01 * math.cos(a)])
            np.testing.assert_allclose(f["gs_forward"][:2], want / np.linalg.norm(want))


class TheSimulatorsMap(unittest.TestCase):
    def row(self, x, y):
        return {"path_raster_world_x": x, "path_raster_world_y": y, "path_raster_pixel_x": [int(round(20 * v)) + 7 for v in x], "path_raster_pixel_y": [int(round(-20 * v)) + 90 for v in y]}

    def test_it_is_the_scenes_unless_the_route_keeps_to_one_axis(self):
        good, straight = self.row([0.0, 1.0, 2.0, 2.0], [0.0, 0.0, 1.0, 2.0]), self.row([0.0, 1.0, 2.0], [0.5, 0.5, 0.5])
        rows = [good, straight]
        A, _, _, _ = S.scene_frame(rows, [((3.0, 4.0), (0.0, 0.0))])
        m = S.simulator_map(good, -8.0, 6.0)
        np.testing.assert_allclose([-m[0], -m[2]], np.diag(A), atol=1e-5)
        self.assertEqual(S.simulator_map(straight, -8.0, 6.0), (1.0, 0.0, 1.0, 0.0))
        self.assertGreater(S.spread(good), W.SPREAD_M)
        self.assertEqual(S.spread(straight), 0.0)


class TheHostCheck(unittest.TestCase):
    def rows(self, sides, level=-40.0):
        return {("e", k): {"los": True, "lateral_deg": 30.0, "cue_side": s, "level_dbfs": level} for k, s in enumerate(sides)}

    def test_it_passes_on_the_same_sound_and_fails_on_another(self):
        old = self.rows([1] * 100)
        self.assertTrue(W.host(self.rows([1] * 96 + [-1] * 4, -40.5), old, list(old))["passes"])
        self.assertFalse(W.host(self.rows([1] * 94 + [-1] * 6), old, list(old))["passes"])
        self.assertFalse(W.host(self.rows([1] * 100, -42.0), old, list(old))["passes"])


class TheVideoCheck(unittest.TestCase):
    def setUp(self):
        walk = np.c_[np.arange(0, 1, 0.05), np.zeros(20)]
        self.asked = W.pose_file("a_b_900001", "a_b", 7, walk[-1], walk, 0.0, np.eye(2), np.zeros(2))
        self.got = {"world": [[x, y, 1.3] for x, y in walk], "gs_eye": [f["gs_eye"] for f in self.asked["frames"]],
                    "gs_forward": [f["gs_forward"] for f in self.asked["frames"]], "video_frames": 20}

    def test_the_asked_walk_passes(self):
        self.assertTrue(V.verdict(self.asked, self.got, LIMITS)["ok"])

    def test_a_cut_corner_a_turned_camera_or_a_lost_frame_fails(self):
        cut = {**self.got, "world": [[x, y + 0.01, z] for x, y, z in self.got["world"]]}
        turned = {**self.got, "gs_forward": [[math.cos(0.01), math.sin(0.01), 0]] * 20}
        for bad in (cut, turned, {**self.got, "video_frames": 19}):
            self.assertFalse(V.verdict(self.asked, bad, LIMITS)["ok"])

    def test_the_converters_places_are_every_third_pose(self):
        ext = np.repeat(np.eye(4)[None], 7, axis=0)
        ext[:, :2, 3] = np.array(self.asked["world_xy"])[::3]
        self.assertLess(V.labels_agree(ext, self.asked), 1e-9)
        self.assertEqual(V.labels_agree(ext[:-1], self.asked), math.inf)

    def test_six_walks_in_six_scenes_both_parts_both_sides(self):
        rows = [{"set": "train", "scene": f"s{i}", "part": p, "side": s} for i in range(9) for p in W.TWO for s in (1, -1)]
        got = V.choose(rows, 6)
        self.assertEqual(len({r["scene"] for r in got}), 6)
        self.assertEqual(sum(r["part"] == "beside" for r in got), 3)
        self.assertEqual({r["side"] for r in got}, {1, -1})


class TheProbesRule(unittest.TestCase):
    def block(self, mean, lo=None):
        return {"balanced": {"mean": mean, "lo": mean - 0.05 if lo is None else lo}}

    def read(self, two, part=0.8, swapped=0.1, one=0.5, lo=None, known=True):
        return P.decide({"two_ear": self.block(two, lo), "swapped": self.block(swapped), "one_channel": self.block(one)},
                        {"beside": self.block(0.9), "behind to one side": self.block(part)}, known)["reading"]

    def test_the_three_readings(self):
        self.assertEqual(self.read(0.85), "GO")
        self.assertEqual(self.read(0.64), "NO")
        for other in (self.read(0.75), self.read(0.85, lo=0.69), self.read(0.85, part=0.6), self.read(0.85, swapped=0.35), self.read(0.85, one=0.65)):
            self.assertEqual(other, "goes to hear-planning")

    def test_nothing_is_read_when_the_known_answer_is_missed(self):
        self.assertIn("not read", self.read(0.5, known=False))
        self.assertIn("not read", self.read(0.9, known=False))
        good = {"two_ear": self.block(0.9), "swapped": self.block(0.1), "one_channel": self.block(0.5)}
        self.assertTrue(P.known_answer(good))
        self.assertFalse(P.known_answer({**good, "two_ear": self.block(0.84)}))

    def test_a_scene_is_in_one_half_and_the_halves_are_even(self):
        h = P.halves([f"s{i}" for i in range(101)] * 2)
        self.assertEqual(len(h), 101)
        self.assertEqual(sum(h.values()), 50)


class TheGate(unittest.TestCase):
    def test_steps_before_the_source_is_in_the_picture(self):
        self.assertEqual([GATE.blind_steps({"frames": 100, "in_picture_from": k}) for k in (1, 3, 4, 24, None)], [1, 1, 2, 8, 34])


    def test_only_the_asked_set_and_the_first_steps_are_counted(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        (d / "train-fs1/targeted").mkdir(parents=True)
        loss = [{"set": "decision", "episode": f"a_{s}_{e}", "step": k, "condition": c, "action_loss": float(c == "swapped") + 0.01 * k}
                for s in range(3) for e in range(2) for k in range(4) for c in ("intact", "swapped")]
        (d / "train-fs1/targeted/losses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in loss), encoding="utf-8")
        walk = {"frames": 60, "part": "beside"}
        rows = [{**walk, "set": w, "scene": f"{w}{i}", "in_picture_from": k} for w in ("heldout", "development") for i, k in enumerate((1, 30))]
        (d / "s.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        before, GATE.RUNS = GATE.RUNS, 2
        self.addCleanup(setattr, GATE, "RUNS", before)
        with contextlib.redirect_stdout(io.StringIO()):
            GATE.main(["--results", str(d), "--starts", str(d / "s.jsonl"), "--beside", str(d / "s.jsonl"), "--out", str(d / "o.json"), "--set", "development", "--most", "4", "--scenes", "1"])
        got = json.loads((d / "o.json").read_text(encoding="utf-8"))["sets"]["(i) beside and behind"]
        self.assertEqual((got["walks"], got["steps"], got["walks_with_one_step"]), (2, 5, 1))

    def test_the_simulated_effect_is_the_asked_one(self):
        source = [[np.array([1.0, 3.0]), np.array([6.0])], [np.array([-2.0])]]
        self.assertEqual(GATE.usual(source), 1.0)


class TheMachine(unittest.TestCase):
    """run.sh from beginning to end with stand-ins for everything it calls."""

    def go(self, env_ok=True, host=0, video=0, args=("abc", "4", "99"), slow="", after_s=0):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        w = root / "mesh"
        exp = w / "repo/hear-lab/experiments/2026-12-05-audio-into-wnm3d"
        files = {w / "out/SETUP_DONE": "", w / "out/side-probe-v1/env/x": "", w / "inputs/donors/available_ids.txt": "a\n", root / "token": "t",
                 w / "miniconda3/etc/profile.d/conda.sh": "conda() { :; }\n", exp / "config-side-probe.yaml": "",
                 exp / "src/train_blocks/env_gn0.sh": "mkdir -p $SIDE_ROOT/tr/out/side-probe-v1; " + slow + ("touch $SIDE_ROOT/tr/out/side-probe-v1/ENV_GN0_DONE" if env_ok else "exit 7"),
                 exp / "src/side_probe_blocks/video.sh": f"mkdir -p $1; echo x > $1/video_check.json; exit {video}",
                 root / "bin/python": f'#!/bin/bash\n[ "$2" = host ] && exit {host}\nsleep 1; exit 0\n', root / "bin/python3": '#!/bin/bash\n[ -f "$2/env/env-gn0.log" ] && cp "$2/env/env-gn0.log" "$2/at-manifest"\nexit 0\n',
                 root / "bin/apt-get": "#!/bin/bash\n", root / "bin/nvidia-smi": "#!/bin/bash\n"}
        for p, text in files.items():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
            p.chmod(0o755)
        env = {**os.environ, "SIDE_ROOT": str(root), "SIDE_TOKEN": str(root / "token"), "PATH": f"{root / 'bin'}:{os.environ['PATH']}"}
        subprocess.run(["bash", str(HERE / "side_probe_blocks/run.sh"), *args], env=env, check=False, capture_output=True, timeout=60)
        self.assertFalse((root / "token").exists())
        time.sleep(after_s)
        listed = w / "out/side-probe-v1/at-manifest"
        if listed.exists():
            self.assertEqual((w / "out/side-probe-v1/env/env-gn0.log").read_text(encoding="utf-8"), listed.read_text(encoding="utf-8"))
        self.assertEqual(listed.exists(), len(args) == 3)
        log = w / "out/side-probe-v1/steps.log"
        return {p.name for p in (w / "out").iterdir() if p.is_file()} - {"SETUP_DONE"}, log.read_text(encoding="utf-8") if log.exists() else ""

    def test_everything_works(self):
        marks, log = self.go()
        self.assertEqual(marks, {"SOUND_DONE", "WORK_DONE"})
        self.assertIn("ended with 0", log)

    def test_a_failed_environment_or_video_leaves_the_sound_alone(self):
        marks, log = self.go(env_ok=False)
        self.assertEqual(marks, {"SOUND_DONE", "WORK_DONE"})
        self.assertIn("did not run", log)
        marks, log = self.go(video=5)
        self.assertEqual(marks, {"SOUND_DONE", "WORK_DONE"})
        self.assertIn("ended with 5", log)

    def test_nothing_goes_on_after_a_failed_host_check(self):
        slow = """bash -c 'trap "sleep 2; echo late; exit" TERM; for i in 1 2 3 4 5 6 7 8; do sleep 1; done; echo later'; """
        self.assertEqual(self.go(host=1, slow=slow, after_s=8)[0], {"RUN_FAILED"})

    def test_a_failed_host_check_or_a_missing_argument_ends_with_a_marker(self):
        self.assertEqual(self.go(host=1)[0], {"RUN_FAILED"})
        self.assertEqual(self.go(args=("abc",))[0], {"RUN_FAILED"})


class TheBlocks(unittest.TestCase):
    def test_they_parse(self):
        for f in ("side_probe_blocks/run.sh", "side_probe_blocks/video.sh", "mesh_check_blocks/setup.sh"):
            self.assertEqual(subprocess.run(["bash", "-n", str(HERE / f)], check=False).returncode, 0)


if __name__ == "__main__":
    unittest.main()

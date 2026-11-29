"""Smoke test of generate_scenes.py on the Mac, with a stand-in for the RLR library (the library runs only on Linux
x64). The stand-in returns Step 2's synthetic KEMAR-like two-ear responses (test_step2lib.kemar_like_ir) for the
listener pose it was given (heading read back from the listener quaternion) and the source's current position, and
answers line-of-sight queries with scenelib's numpy test. The scenes are made-up rooms and the clips are seeded noise
written by the test: test inputs only, never results. This checks the code path end to end and that the ground-truth
azimuth sign, the engine pose and the side cue agree through it (test_three_classes_all_rendered_and_itd_side); it says nothing about the real library's output
(the preflight on the rented machine checks that).
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scenelib as sl  # noqa: E402
import step2lib as s2  # noqa: E402
import poses  # noqa: E402
import rlr_binding  # noqa: E402
import rlr_tracks  # noqa: E402
import generate_scenes as gs  # noqa: E402
from test_step2lib import kemar_like_ir  # noqa: E402
from test_scenelib import box, room, write_room  # noqa: E402

SR = 44100


class FakeContext:
    def __init__(self, lib, overrides, log=print):
        self.config_used = {"hrtfRight": [1.0, 0, 0], "hrtfUp": [0, 1.0, 0], "hrtfBack": [0, 0, 1.0], **overrides}
        self.src = self.pose = self.hrtf = None
        self.V = np.zeros((0, 3)); self.F = np.zeros((0, 3), int)
        self.n_sim = 0
        self.simulated_at = None

    def __enter__(self):
        return self

    def __exit__(self, *e):
        self.close()

    def close(self):
        pass

    def add_mesh_object(self, v, f, cat):
        assert cat is None
        self.V, self.F = np.asarray(v), np.asarray(f)
        return 0

    def add_source(self, p):
        self.src = np.asarray(p, float)
        return 0

    def move(self, p):
        self.src = np.asarray(p, float)

    def add_listener(self, layout, p, q):
        assert layout == "binaural"
        self.pose = (np.asarray(p, float), np.asarray(q, float))
        return 0

    def set_listener_hrtf(self, li, path):
        self.hrtf = str(path)

    def simulate(self):
        assert self.hrtf
        self.n_sim += 1
        self.simulated_at = self.src.copy()
        return 0.001

    def get_ir(self, li, si):
        eye, q = self.pose
        fwd = -(poses.quat_wxyz_to_matrix(q) @ np.array([0.0, 0.0, 1.0]))
        h = math.degrees(math.atan2(fwd[1], fwd[0]))
        ir, _n, _i = kemar_like_ir(eye, h, self.simulated_at, seed=self.n_sim)
        return ir.astype(np.float32)

    def segment_blocked(self, a, b, end_margin_m=0.0):
        return bool(sl.segments_blocked(np.asarray(a), np.asarray(b)[None], self.V, self.F, end_margin_m)[0])


_clear_segment = FakeContext.segment_blocked


def noise_wav(path: Path, seed: int):
    from scipy.io import wavfile
    x = (np.random.default_rng(seed).standard_normal(SR) * 0.1).astype(np.float32)
    wavfile.write(str(path), SR, x)


class GenerateSmoke(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        td = self.td.name and Path(self.td.name)
        self.root = td
        scenes = td / "scenes"
        tiny = room(3.0)
        write_room(scenes / "TINY_000001", *tiny)
        for i in range(4):
            write_room(scenes / f"ROOM_00000{i}", *room(12.0, [box(8, 8, 9, 9.5, 0, 0.8), box(1, 9, 2.5, 10, 0, 2.0)]))
        self.scenes = scenes
        order = "TINY_000001\n" + "".join(f"ROOM_00000{i}\n" for i in range(4))
        (td / "order.txt").write_text(order)
        rlr = td / "rlr"
        lp = rlr_tracks.library_path(rlr)
        lp.parent.mkdir(parents=True)
        lp.write_bytes(b"not a library")
        (rlr / "RLRAudioPropagationPkg/data").mkdir(parents=True)
        (rlr / "RLRAudioPropagationPkg/data/mp3d_material_config.json").write_text(json.dumps(
            {"materials": [{"name": "Default", "labels": ["default"]}, {"name": "Wall", "labels": ["wall"]},
                           {"name": "Floor", "labels": ["floor", "ceiling"]}]}))
        (td / "x.sofa").write_bytes(b"hrtf stand-in")
        self.rlr = rlr
        self.clips = td / "clips"
        self.clips.mkdir()
        cfg = yaml.safe_load((HERE.parent / "config.yaml").read_text())
        cfg["proposals_confirmed_by_lead"] = "2026-11-29"
        cfg["scenes"]["order_file"] = str(td / "order.txt")
        cfg["scenes"]["order_sha256"] = s2.sha256_text(order)
        cfg["batch"]["pairs_per_scenario"] = 1
        cfg["pins"]["rlr_library_sha256"] = sl.sha256_file(lp)
        cfg["rlr"]["hrtf"]["sha256"] = sl.sha256_file(td / "x.sofa")
        self.cfg = cfg
        self.orig = (rlr_binding.RLRContext, rlr_tracks.lib, rlr_tracks.set_source_position)
        rlr_binding.RLRContext = FakeContext
        rlr_tracks.lib = lambda root: None
        rlr_tracks.set_source_position = lambda ctx, si, p: ctx.move(p)

    def tearDown(self):
        rlr_binding.RLRContext, rlr_tracks.lib, rlr_tracks.set_source_position = self.orig
        self.td.cleanup()

    def run_gen(self, classes, name, extra=()):
        entries = []
        for i, c in enumerate(classes):
            p = self.clips / f"{name}_{i}.wav"
            noise_wav(p, i + 10 * len(classes))
            entries.append({"id": f"{name}_{i}", "class": c, "path": p.name, "sha256": sl.sha256_file(p),
                            "licence": "test noise", "source": "seeded noise written by the test", "use": "listening_only"})
        cl = self.root / f"{name}_clips.yaml"
        cl.write_text(yaml.safe_dump({"clips": entries}))
        cfg = dict(self.cfg, sound=dict(self.cfg["sound"], clip_list=str(cl)))
        cp = self.root / f"{name}_config.yaml"
        cp.write_text(yaml.safe_dump(cfg))
        out = self.root / name
        rc = gs.main(["--config", str(cp), "--scenes-root", str(self.scenes), "--rlr-root", str(self.rlr),
                      "--hrtf", str(self.root / "x.sofa"), "--clips-root", str(self.clips), "--out", str(out),
                      "--workers", "0", *extra])
        return rc, out

    def read(self, out):
        scenes = {json.loads(l)["scene_uid"]: json.loads(l) for l in (out / "scenes.jsonl").read_text().splitlines()}
        pairs = {json.loads(l)["pair_uid"]: json.loads(l) for l in (out / "pairs.jsonl").read_text().splitlines()}
        return scenes, pairs

    def check_rendered(self, out, sc):
        from scipy.io import wavfile
        uid = sc["scene_uid"]
        r2, two = wavfile.read(str(out / "clips" / f"{uid}_two_ear.wav"))
        r1, one = wavfile.read(str(out / "clips" / f"{uid}_one_channel.wav"))
        self.assertEqual((r1, r2, two.shape), (SR, SR, (10 * SR, 2)))
        np.testing.assert_allclose(one, two.mean(axis=1), atol=1e-6)
        gt = json.loads((out / "ground_truth" / f"{uid}.json").read_text())
        for chk in sc["interval_checks"]:
            self.assertEqual(chk["dry_abs_max_outside_intervals"], 0.0)
        # line of sight (numpy and engine) on steps clearly to one side; the side cue itself is checked against the
        # stored responses in test_three_classes_all_rendered_and_itd_side
        n_checked = 0
        for src in gt["sources"]:
            for st in src["steps"][::7]:
                lat = math.degrees(math.asin(max(-1, min(1, math.sin(math.radians(st["azimuth_deg"]))))))
                if abs(lat) < 20:
                    continue
                n_checked += 1
                self.assertTrue(st["los"] and st["los_engine"])
        self.assertGreater(n_checked, 0)
        return gt

    def test_refuses_unconfirmed(self):
        out = self.root / "refused"
        rc = gs.main(["--scenes-root", str(self.scenes), "--rlr-root", str(self.rlr), "--clips-root", str(self.clips),
                      "--out", str(out), "--place-only"])
        self.assertEqual(rc, 2)                  # the real config: proposals not confirmed
        self.assertFalse(out.exists())

    def test_confirmation_must_be_a_real_date(self):
        for v in ("", None, "pending", "yes", "2026-11-31", "2026-13-01", "2026-1-29", "29-11-2026", "2026-11-29x",
                  "2026/11/29", 20261129):
            self.assertTrue(gs.refusals(dict(self.cfg, proposals_confirmed_by_lead=v)), repr(v))
        import datetime
        for v in ("2026-11-29", datetime.date(2026, 11, 29)):
            self.assertEqual(gs.refusals(dict(self.cfg, proposals_confirmed_by_lead=v)), [], repr(v))
        cp = self.root / "typo_config.yaml"
        cp.write_text(yaml.safe_dump(dict(self.cfg, proposals_confirmed_by_lead="2026-11-3O")))
        rc = gs.main(["--config", str(cp), "--scenes-root", str(self.scenes), "--rlr-root", str(self.rlr),
                      "--clips-root", str(self.clips), "--out", str(self.root / "typo"), "--place-only"])
        self.assertEqual(rc, 2)
        self.assertFalse((self.root / "typo").exists())

    def test_one_class_like_telephone(self):
        rc, out = self.run_gen(["ring"], "one")
        self.assertEqual(rc, 0)
        scenes, pairs = self.read(out)
        self.assertEqual(pairs["a_gap-00"]["scenes_skipped"][0]["scene_id"], "TINY_000001")
        self.assertEqual(pairs["a_gap-00"]["scene_id"], "ROOM_000000")
        self.assertEqual(scenes["a_gap-00-hard"]["status"], "rendered")
        self.assertEqual(scenes["a_gap-00-control"]["status"], "rendered")
        self.assertEqual(scenes["b_cross-00-hard"]["status"], "not_rendered")
        self.assertIn("different classes", scenes["b_cross-00-hard"]["reason"])
        self.assertEqual(scenes["c_same_class-00-hard"]["status"], "rendered")
        self.assertTrue(scenes["c_same_class-00-hard"]["repeated_clip"])
        self.assertEqual(scenes["c_same_class-00-control"]["status"], "not_rendered")
        gh = self.check_rendered(out, scenes["a_gap-00-hard"])
        gc = self.check_rendered(out, scenes["a_gap-00-control"])
        self.assertEqual(gh["sources"][0]["sounding_intervals_s"], [[0.0, 3.5], [6.5, 10.0]])
        self.assertEqual([s["azimuth_deg"] for s in gh["sources"][0]["steps"]],
                         [s["azimuth_deg"] for s in gc["sources"][0]["steps"]])
        self.assertEqual(gh["sources"][0]["start_offset_samples"], gc["sources"][0]["start_offset_samples"])
        # the gap is audible as a gap: after the first 0.5 s of the silent stretch the source's level is far down
        self.assertLess(scenes["a_gap-00-hard"]["interval_checks"][0]["silent"][0]["rest_db"], -100)
        c = self.check_rendered(out, scenes["c_same_class-00-hard"])
        self.assertEqual(len({s["clip_id"] for s in c["sources"]}), 1)
        self.assertEqual(sorted(len(s["same_clip_as"]) for s in c["sources"]), [2, 2, 2])
        for f in ("run_config.json", "preflight.json", "timing.json", "tracks/a_gap-00.json"):
            self.assertTrue((out / f).is_file(), f)
        self.assertTrue((out / "local" / "a_gap-00" / "placement.json").is_file())
        self.assertGreater(json.loads((out / "local" / "a_gap-00" / "mesh.json").read_text())["n_faces"], 0)
        self.assertNotIn("n_mesh_faces", (out / "pairs.jsonl").read_text())
        self.assertTrue((out / "topdown" / "a_gap-00.png").is_file())
        tr = json.loads((out / "tracks" / "a_gap-00.json").read_text())
        self.assertEqual(tr["path"]["n_positions"], 100)
        self.assertEqual(len(json.loads((out / "tracks" / "c_same_class-00.json").read_text())["pos0"]["simulate_s"]), 1)
        for f in list((out / "ground_truth").glob("*.json")) + list((out / "tracks").glob("*.json")) + [out / "pairs.jsonl", out / "scenes.jsonl"]:
            self.assertNotIn("_gs", f.read_text(), f)          # committed files hold no scene coordinates

    def test_three_classes_all_rendered_and_itd_side(self):
        rc, out = self.run_gen(["dog", "bell", "speech"], "three")
        self.assertEqual(rc, 0)
        scenes, _pairs = self.read(out)
        self.assertEqual({s["status"] for s in scenes.values()}, {"rendered"})
        g = self.check_rendered(out, scenes["b_cross-00-hard"])
        gc = self.check_rendered(out, scenes["b_cross-00-control"])
        self.assertNotEqual(g["sources"][0]["class"], g["sources"][1]["class"])
        s0h, s0c = g["sources"][0]["steps"], gc["sources"][0]["steps"]
        self.assertGreater(s0h[0]["azimuth_deg"], 0)
        self.assertLess(s0h[-1]["azimuth_deg"], 0)
        self.assertGreater(s0c[-1]["azimuth_deg"], 0)
        # the stored responses of the left_to_right track: the ITD side matches the ground truth's azimuth sign
        irs = np.load(out / "local" / "b_cross-00" / "irs_left_to_right.npy")
        n_ok = 0
        for k in (0, 10, 20, 80, 90, 99):
            e = s2.estimate_itd(irs[k], SR, 0.1, 0.25, 2.0, 1.0)
            want = s2.LEFT if s0h[k]["azimuth_deg"] > 0 else s2.RIGHT
            self.assertEqual(e["cue_side"], want, k)
            n_ok += 1
        self.assertEqual(n_ok, 6)
        c = self.check_rendered(out, scenes["c_same_class-00-control"])
        self.assertEqual(len({s["class"] for s in c["sources"]}), 3)

    def test_engine_blocked_line_of_sight_fails_the_pair(self):
        FakeContext.segment_blocked = lambda self, a, b, end_margin_m=0.0: True
        try:
            rc, out = self.run_gen(["ring"], "blocked")
        finally:
            FakeContext.segment_blocked = _clear_segment
        self.assertEqual(rc, 1)
        scenes, pairs = self.read(out)
        self.assertEqual(scenes["a_gap-00-hard"]["status"], "failed")
        self.assertIn("engine line of sight blocked", scenes["a_gap-00-hard"]["reason"])
        self.assertFalse((out / "ground_truth").exists())

    def test_worker_processes_receive_the_jobs(self):
        """With --workers 1 the pairs go to a spawned process, where the stand-in is not installed: the child loads
        the (fake) library file and fails there. That error, and not a pickling or import error, shows that the job
        reached render_pair in the child."""
        rc, out = self.run_gen(["ring"], "spawned", extra=())  # default workers come from run_gen's "--workers 0"
        self.assertEqual(rc, 0)
        cfgp = self.root / "spawned_config.yaml"
        out2 = self.root / "spawned2"
        rc = gs.main(["--config", str(cfgp), "--scenes-root", str(self.scenes), "--rlr-root", str(self.rlr),
                      "--hrtf", str(self.root / "x.sofa"), "--clips-root", str(self.clips), "--out", str(out2),
                      "--workers", "1"])
        self.assertEqual(rc, 1)
        errs = json.loads((out2 / "timing.json").read_text())["errors"]
        self.assertEqual(sorted(errs), ["a_gap-00", "c_same_class-00"])
        for e in errs.values():
            self.assertIn("OSError", e)
            self.assertNotIn("pickle", e.lower())
        scenes, _p = self.read(out2)
        self.assertEqual(scenes["a_gap-00-hard"]["status"], "error")

    def test_place_only(self):
        rc, out = self.run_gen(["ring"], "place", extra=("--place-only",))
        self.assertEqual(rc, 0)
        scenes, pairs = self.read(out)
        self.assertEqual(scenes["a_gap-00-hard"]["status"], "placed_only")
        self.assertFalse((out / "clips").exists())


if __name__ == "__main__":
    unittest.main()

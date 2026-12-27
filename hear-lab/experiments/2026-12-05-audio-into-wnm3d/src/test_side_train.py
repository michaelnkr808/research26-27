from __future__ import annotations

import collections
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import yaml

import side_train as ST
import stopa_common as C
import stopa_patch as P
import stopa_runtime as R
import train_data as TD

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
CONFIG = EXP / "config-train-side.yaml"
BLOCKS = HERE / "side_train_blocks"
WALKS, ROUTES, HELD = [f"0001_1_90000{k}" for k in range(3)], [f"000{s}_1_{s}" for s in (1, 2, 3, 4)], ["0009_1_1", "0009_1_900009"]
ORDER = [WALKS[0], ROUTES[0], HELD[0], WALKS[1], ROUTES[1], ROUTES[2], WALKS[2], HELD[1], ROUTES[3]]
LENGTHS = [10, 40, 25, 30, 12, 20, 15, 9, 33]
TRAINED = [(e, n) for e, n in zip(ORDER, LENGTHS) if e not in HELD]
Q = {"q01": [-0.4, -0.6, -0.9], "q99": [0.6, 0.6, 0.8]}


def single_class(lengths):
    class Single:
        def __init__(self, path, limit=512):
            self.dataset_path, self.max_stats_episodes, self.trajectory_ids = Path(path), limit, np.arange(len(lengths))
            self.statistics = self._load_or_compute_statistics()

        def get_parquet_path(self, episode):
            return episode

        def _compute_navigation_actions(self, episode):
            return np.full((1, 3), episode, np.float32)

        def _load_or_compute_statistics(self):
            saved = self.dataset_path / "meta/interiorgs_nav_stats.json"
            if saved.is_file():
                return json.loads(saved.read_text())
            values = []
            for i in self.trajectory_ids[:self.max_stats_episodes]:
                e = self.get_parquet_path(int(i))
                if lengths[e] < 2:
                    continue
                values += [self._compute_navigation_actions(e) for _ in range(2)]
            stats = {"action": {"nav_delta": dict(Q, max=np.concatenate(values).max(axis=0).tolist())}}
            saved.write_text(json.dumps(stats))
            return stats
    return Single


def mixture_class(root, order=ORDER, lengths=LENGTHS, single=None):
    class Mix(torch.utils.data.Dataset):
        def __init__(self, training=True):
            self.training, self.epoch, self.seed = training, 0, 42
            self.datasets = [single() if single else types.SimpleNamespace(dataset_path=root, trajectory_ids=np.arange(len(order)))]
            w = np.array(lengths, dtype=np.float64)
            self._trajectory_sampling_weights = [w / w.sum()]

        def __len__(self):
            return sum(lengths) * 12

        def sample_step(self, index):
            rng = np.random.default_rng([self.epoch, int(index), self.seed] if self.training else int(index))
            t = int(rng.choice(len(order), p=self._trajectory_sampling_weights[0]))
            return self.datasets[0], t, int(rng.integers(lengths[t]))

        def __getitem__(self, index):
            _, t, s = self.sample_step(index)
            return {"trajectory": t, "step": s}
    return Mix


class Tmp(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)

    def quiet(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(ST.main([str(x) for x in argv]), 0)
        return out.getvalue()

    def lists(self, **change):
        have = {"routes-train": ROUTES, "walks-train": WALKS, "routes-heldout": HELD[:1], "walks-heldout": HELD[1:], "walks-development": ["0008_1_900100"], **change}
        (self.d / "lists").mkdir(exist_ok=True)
        for k, ids in have.items():
            TD.write_ids(self.d / "lists" / f"{k}.txt", ids)
        return self.d / "lists"

    def split(self):
        with mock.patch.object(TD, "overfit_pick", lambda ids: [WALKS[0], ROUTES[0]]):
            self.quiet("split", "--lists", self.lists(), "--out", self.d / "split")
        return json.loads((self.d / "split" / "counts.json").read_text())["splitrun"]

    def store(self, short=()):
        (self.d / "store").mkdir(exist_ok=True)
        rng = np.random.default_rng(5)
        for e, n in zip(ORDER, LENGTHS):
            f = rng.normal(3.0 if e in WALKS else -1.0, 2.0 if e in WALKS else 0.5, (n, 10, 192)).astype(np.float32)
            t = np.zeros((n, 10, 768), np.float32)
            np.savez(self.d / "store" / f"{e}.npz", tokens=t, tokens_swapped=t, feats=f, feats_swapped=-f)
        for e in short:
            (self.d / "store" / f"{e}.npz").unlink()
        (self.d / "features").mkdir(exist_ok=True)
        C.write_json(self.d / "features" / "ref.json", {"ear_noise_dbfs": -44.0, "gain_db": -13.395361248929643})
        C.write_json(self.d / "store_meta.json", {e: {"n": n} for e, n in zip(ORDER, LENGTHS)})
        self.folder(self.d / "lerobot" / "train", TRAINED)
        return self.d / "store"

    def folder(self, root, rows):
        (root / "meta").mkdir(parents=True, exist_ok=True)
        (root / "meta" / "episodes.jsonl").write_text("".join(
            json.dumps({"episode_index": i, "scene": e.rsplit("_", 1)[0], "trajectory": e.rsplit("_", 1)[1], "length": n}) + "\n" for i, (e, n) in enumerate(rows)))
        return root

    def config(self, stats_sha="pending", weighting="every_window", **sampling):
        sp, c = self.split() if not (self.d / "split").exists() else json.loads((self.d / "split" / "counts.json").read_text())["splitrun"], yaml.safe_load(CONFIG.read_text())
        c["splits"]["side"].update({k: sp[k] for k in ("train_ids_sha256", "heldout_ids_sha256", "overfit_ids_sha256")}, dir=str(self.d / "split"),
                                   stats_file=str(self.d / "stats.json"), stats_sha256=stats_sha)
        c["sampling"].update({"half_ids_file": str(self.d / "split" / "walks_train_ids.txt"), "half_ids_sha256": sp["walks_train_ids_sha256"], **sampling})
        c["audio"]["features"]["standardize"]["weighting"] = weighting
        c["machine"]["stop_hours"], c["action_statistics"]["max_episodes"] = 30, 7
        (self.d / "c.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
        return self.d / "c.yaml"


class Draw(Tmp):
    def halves(self, only=None):
        keys = np.array(LENGTHS, dtype=np.float64)
        return R.half_weights(keys, ORDER, set(WALKS), only or set(WALKS + ROUTES))

    def test_the_releases_weights_are_kept_within_each_half(self):
        for h, ids in zip(self.halves(), (WALKS, ROUTES)):
            n = np.array([x if e in ids else 0 for e, x in zip(ORDER, LENGTHS)], dtype=np.float64)
            np.testing.assert_allclose(h, n / n.sum())

    def test_a_half_without_an_episode_is_refused(self):
        for only in (set(WALKS), set(ROUTES)):
            with self.assertRaises(ValueError):
                self.halves(only)
        with self.assertRaises(ValueError):
            R.half_weights(np.ones(9), ORDER, set(WALKS), None)

    def mix(self, training=True):
        cls = mixture_class(self.d)
        P.install_half_draw(cls)
        m = cls(training)
        h = self.halves()
        m._stopa_halves = {"weights": h, "trajectories": [set(np.flatnonzero(x)) for x in h]}
        return m

    def test_every_even_batch_holds_six_and_six_whatever_its_indices(self):
        m, rng = self.mix(), np.random.default_rng(1)
        both = m._trajectory_sampling_weights
        for _ in range(200):
            got = [ORDER[r["trajectory"]] in WALKS for r in m.__getitems__(rng.integers(0, 5000, 12).tolist())]
            self.assertEqual(sum(got), 6)
        self.assertIs(m._trajectory_sampling_weights, both)
        self.assertEqual({sum(ORDER[r["trajectory"]] in WALKS for r in m.__getitems__([i, 7, 8])) for i in (2, 3)}, {1, 2})

    def test_a_row_outside_a_batch_is_refused_in_training_only(self):
        m = self.mix()
        with self.assertRaisesRegex(RuntimeError, "outside a batch"):
            m[0]
        m.__getitems__([0, 1])
        with self.assertRaisesRegex(RuntimeError, "outside a batch"):
            m[0]
        m = self.mix(training=False)
        self.assertEqual(m.__getitems__([3, 4]), [m[3], m[4]])

    def test_a_draw_from_the_other_half_is_refused(self):
        m = self.mix()
        m._stopa_halves["trajectories"].reverse()
        with self.assertRaisesRegex(RuntimeError, "not of half"):
            m.__getitems__([0, 1])

    def test_a_class_with_its_own_batches_is_refused(self):
        cls = mixture_class(self.d)
        cls.__getitems__ = lambda self, i: None
        with self.assertRaises(RuntimeError):
            P.install_half_draw(cls)


class Loader(Draw):
    def passes(self, persistent):
        m = self.mix()
        load = torch.utils.data.DataLoader(m, batch_size=12, shuffle=True, num_workers=2, persistent_workers=persistent, multiprocessing_context="fork",
                                           generator=torch.Generator().manual_seed(0))
        out = []
        for epoch in range(2):
            m.epoch = epoch
            out.append([b for b in load])
        return out

    def test_torchs_loader_gives_six_and_six_and_the_usual_shares(self):
        one, two = self.passes(False)
        seen = collections.Counter()
        for b in one + two:
            t = [int(x) for x in b["trajectory"]]
            self.assertEqual((len(t), sum(ORDER[x] in WALKS for x in t)), (12, 6))
            seen.update(t)
        self.assertFalse(set(seen) & {ORDER.index(e) for e in HELD})
        total = sum(seen.values())
        for h in self.halves():
            for t in np.flatnonzero(h):
                self.assertAlmostEqual(seen[t] / total, h[t] / 2, delta=0.03)
        rows = lambda p: collections.Counter((int(t), int(s)) for b in p for t, s in zip(b["trajectory"], b["step"]))
        self.assertNotEqual(rows(one), rows(two))


class Hook(Tmp):
    def build(self, only=None, rows=TRAINED, limit=7, counted=True):
        root, lengths = self.folder(self.d / "ds", rows), [n for _, n in rows]
        single = single_class(lengths)
        cls = mixture_class(root, [e for e, _ in rows], lengths, lambda: single(root, limit))
        cfg = C.load_config(self.config(stats_sha="0" * 64))
        env = {"STOPA_AUDIO_DIR": str(self.store()), "OUTPUT_DIR": str(self.d / "out"), **({"STOPA_ONLY_EPISODES": str(only)} if only else {})}
        clean = {k: v for k, v in os.environ.items() if not k.startswith("STOPA_")}
        with mock.patch.dict(os.environ, {**clean, **env}, clear=True), mock.patch.object(R, "_CFG", cfg), contextlib.redirect_stderr(io.StringIO()):
            if counted:
                R.on_sharded(types.SimpleNamespace(ShardedLeRobotSingleActionChunkDatasetInteriorGS=single))
            R.on_lerobot(types.SimpleNamespace(LeRobotMixtureDataset=cls))
            return cls()

    def test_the_statistics_are_counted_and_no_file_of_them_stays(self):
        for _ in range(2):
            self.build()
            rec, = json.loads((self.d / "out" / "stopa_action_statistics.json").read_text())
            self.assertEqual((rec["limit"], rec["episodes_in_folder"], rec["episodes_used"], rec["action"]["q99"]), (7, 7, 7, Q["q99"]))
            self.assertFalse((self.d / "ds" / P.STATISTICS_FILE).exists())

    def test_statistics_not_from_every_episode_are_refused(self):
        short = [(e, 1 if e == ROUTES[3] else n) for e, n in TRAINED]
        for bad, used in ((dict(limit=5), 5), (dict(rows=short), 6), (dict(rows=TRAINED[1:]), 6), (dict(limit=512), 7)):
            with self.assertRaisesRegex(RuntimeError, "not from all 7"):
                self.build(**bad)
            self.assertEqual(json.loads((self.d / "out" / "stopa_action_statistics.json").read_text())[0]["episodes_used"], used)
        with self.assertRaisesRegex(RuntimeError, "not from all 7"):
            self.build(counted=False)

    def test_statistics_left_in_the_folder_are_refused(self):
        self.folder(self.d / "ds", TRAINED)
        (self.d / "ds" / P.STATISTICS_FILE).write_text(json.dumps({"action": {"nav_delta": Q}}))
        with self.assertRaisesRegex(RuntimeError, "already there"):
            self.build()

    def test_a_half_with_fewer_episodes_than_its_list_is_refused(self):
        cfg = C.load_config(self.config(stats_sha="0" * 64))
        del cfg["action_statistics"]
        for gone, says in ((WALKS[1], r"\(1, 3\), \(0, 4\)"), (ROUTES[1], r"\(0, 3\), \(1, 4\)")):
            rows = [(e, n) for e, n in TRAINED if e != gone]
            with mock.patch.object(C, "load_config", lambda *a, **k: cfg), self.assertRaisesRegex(RuntimeError, says):
                self.build(rows=rows, counted=False)

    def test_the_hook_draws_the_halves_with_their_audio(self):
        m = self.build()
        rec, = json.loads((self.d / "out" / "stopa_sampling.json").read_text())
        self.assertEqual((rec["mode"], rec["n_sampled"], rec["n_sampled_by_half"], rec["n_heldout_named"]), ("half_and_half", 7, [3, 4], 2))
        self.assertEqual(json.loads((self.d / "out" / "stopa_preflight.json").read_text())["n_episodes"], 7)
        w = m._trajectory_sampling_weights[0]
        names = [e for e, _ in TRAINED]
        self.assertAlmostEqual(sum(w[names.index(e)] for e in WALKS), 0.5)
        for start in range(0, 240, 12):
            rows = m.__getitems__(list(range(start, start + 12)))
            self.assertEqual(sum(names[r["trajectory"]] in WALKS for r in rows), 6)
            for r in rows:
                with np.load(self.d / "store" / f"{names[r['trajectory']]}.npz") as z:
                    np.testing.assert_array_equal(r[C.KEY_FEATS], z["feats"][r["step"]])

    def test_the_overfit_list_is_drawn_half_and_half_too(self):
        self.config()
        m = self.build(self.d / "split" / "overfit_ids.txt")
        self.assertEqual(collections.Counter(TRAINED[r["trajectory"]][0] for r in m.__getitems__(list(range(12)))), {WALKS[0]: 6, ROUTES[0]: 6})

    def test_other_modes_leave_the_class_alone(self):
        cls = mixture_class(self.d)
        cfg = C.load_config(self.config(stats_sha="0" * 64, mode="as_they_come"))
        with mock.patch.dict(os.environ, {"STOPA_AUDIO_DIR": str(self.store())}), mock.patch.object(R, "_CFG", cfg), contextlib.redirect_stderr(io.StringIO()):
            R.on_lerobot(types.SimpleNamespace(LeRobotMixtureDataset=cls))
        self.assertFalse(hasattr(cls, "__getitems__"))


class Inputs(Tmp):
    def test_the_split(self):
        c = self.split()
        self.assertEqual((c["train"], c["heldout"]), ({"episodes": 7, "routes": 4, "walks": 3, "scenes": 4}, {"episodes": 2, "routes": 1, "walks": 1, "scenes": 1}))
        self.assertEqual(TD.read_ids(self.d / "split" / "train_ids.txt"), sorted(WALKS + ROUTES))
        train, held = C.train_heldout_ids(C.load_config(self.config(), allow_pending=True))
        self.assertEqual((train, held), (set(WALKS + ROUTES), set(HELD)))
        self.assertNotIn("0001_1", (self.d / "split" / "counts.json").read_text())
        with self.assertRaises(SystemExit):
            ST.main(["split", "--lists", str(self.d / "lists"), "--out", str(self.d / "split")])

    def test_lists_that_do_not_fit_together_are_refused(self):
        for bad in ({"walks-train": WALKS + ROUTES[:1]}, {"walks-train": []}, {"walks-heldout": ["0002_1_900000"]}, {"walks-development": ["0001_1_900077"]}):
            with self.assertRaises(SystemExit):
                ST.read_lists(self.lists(**bad))

    def stats(self, weighting):
        c = self.config(weighting=weighting)
        self.store()
        out = self.quiet("stats", "--config", c, "--data", self.d)
        return json.loads((self.d / "stats.json").read_text()), out

    def arrays(self, ids):
        return [np.load(self.d / "store" / f"{e}.npz")["feats"].astype(np.float64).reshape(-1, 192) for e in ids]

    def test_every_window_alike(self):
        st, out = self.stats("every_window")
        x = np.concatenate(self.arrays(WALKS + ROUTES))
        np.testing.assert_allclose(st["mean"], x.mean(axis=0))
        np.testing.assert_allclose(st["std"], x.std(axis=0))
        self.assertEqual((st["n_episodes"], st["n_windows"], st["weighting"], st["ear_noise_dbfs"]), (7, len(x) // 10, "every_window", -44.0))
        self.assertEqual(st["gain_db"], -13.395361248929643)
        self.assertIn(C.sha256_file(self.d / "stats.json"), out)
        c = C.load_config(self.config(stats_sha=C.sha256_file(self.d / "stats.json")))
        self.assertEqual(P.feature_stats(c)["train_ids_check"], "equal")
        with self.assertRaises(SystemExit):
            ST.main(["stats", "--config", str(self.d / "c.yaml"), "--data", str(self.d)])

    def test_the_two_halves_alike(self):
        st, _ = self.stats("halves_alike")
        a, b = (np.concatenate(self.arrays(ids)) for ids in (WALKS, ROUTES))
        mean = (a.mean(axis=0) + b.mean(axis=0)) / 2
        np.testing.assert_allclose(st["mean"], mean)
        np.testing.assert_allclose(st["std"], np.sqrt((((a - mean) ** 2).mean(axis=0) + ((b - mean) ** 2).mean(axis=0)) / 2))

    def test_refusals(self):
        c = self.config()
        self.store(short=WALKS[:1])
        with self.assertRaisesRegex(SystemExit, "1 of 7 train ids"):
            ST.main(["stats", "--config", str(c), "--data", str(self.d)])
        for made in ({"ear_noise_dbfs": None, "gain_db": -13.395361248929643}, {"ear_noise_dbfs": -44.0, "gain_db": -13.0}, {"gain_db": -13.395361248929643}):
            self.store()
            C.write_json(self.d / "features" / "ref.json", made)
            with self.assertRaisesRegex(SystemExit, "features were made with"):
                ST.main(["stats", "--config", str(c), "--data", str(self.d)])
        self.store()
        C.write_json(self.d / "store_meta.json", {e: {"n": n + (e == ROUTES[0])} for e, n in zip(ORDER, LENGTHS)})
        with self.assertRaisesRegex(SystemExit, "1 of 7 train ids have another number"):
            ST.main(["stats", "--config", str(c), "--data", str(self.d)])
        self.store()
        self.folder(self.d / "lerobot" / "train", TRAINED[1:])
        with self.assertRaisesRegex(SystemExit, "1 of 7 train ids have another number"):
            ST.main(["stats", "--config", str(c), "--data", str(self.d)])
        self.store()
        np.savez(self.d / "store" / f"{WALKS[0]}.npz", **{k: np.zeros((3, 10, d), np.float32) for k, d in (("tokens", 768), ("tokens_swapped", 768), ("feats", 192), ("feats_swapped", 192))})
        with self.assertRaisesRegex(ValueError, "expected"):
            ST.main(["stats", "--config", str(c), "--data", str(self.d)])
        self.store()
        np.savez(self.d / "store" / f"{WALKS[0]}.npz", **{k: np.zeros((3, 10, d)) for k, d in (("tokens", 768), ("tokens_swapped", 768), ("feats", 192), ("feats_swapped", 192))})
        with self.assertRaisesRegex(ValueError, "not float32"):
            ST.main(["stats", "--config", str(c), "--data", str(self.d)])
        self.store()
        with self.assertRaisesRegex(SystemExit, "weighting"):
            ST.main(["stats", "--config", str(self.config(weighting="other")), "--data", str(self.d)])
        self.assertFalse((self.d / "stats.json").exists())

    def trained(self, halves=(3, 4), mode="half_and_half", kept="false", batch=12, used=7, limit=7, saved=Q, norm=Q):
        run = self.d / "run"
        (run / "experiment_cfg").mkdir(parents=True, exist_ok=True)
        (run / "model.safetensors").write_text("w")
        (run / "experiment_cfg" / "conf.yaml").write_text(
            f"per_device_train_batch_size: {batch}\ntraining_args: {{dataloader_persistent_workers: {kept}}}\ntrain_dataset: {{dataset_kwargs: {{max_stats_episodes: {limit}}}}}\n")
        C.write_json(run / "experiment_cfg" / "metadata.json", {"interiorgs": {"statistics": {"action": {"nav_delta": saved}}}})
        C.write_json(run / "action_normalization.json", norm)
        C.write_json(run / "config.json", {})
        C.write_json(run / "stopa_action_statistics.json", [{"limit": 7, "episodes_in_folder": 7, "episodes_used": used, "action": Q}])
        C.write_json(run / "stopa_sampling.json", [{"mode": mode, "n_sampled_by_half": list(halves)}])
        return "trained", "--config", self.config(stats_sha="0" * 64), "--run", run, "--out", self.d / "t.json"

    def test_what_the_training_drew(self):
        self.assertIn("6 of 3 walks and 6 of 4 routes", self.quiet(*self.trained()))
        self.assertEqual(json.loads((self.d / "t.json").read_text())["action_statistics"]["episodes_used"], 7)
        off = dict(Q, q99=[0.61, 0.6, 0.8])
        for bad, says in ((dict(used=6), "not made from all 7"), (dict(limit=512), "not made from all 7"), (dict(saved=off), "q99"), (dict(norm=off), "q99"), (dict(halves=(3, 3)), "draw"), (dict(mode="as_they_come"), "draw"), (dict(kept="true"), "second pass"), (dict(batch=8), "batch")):
            with self.assertRaisesRegex(SystemExit, says):
                ST.main([str(x) for x in self.trained(**bad)])

    def test_the_gate_and_the_drive_take_this_runs_files_by_hash(self):
        import stope_ckpt as CK
        self.quiet(*self.trained())
        run, rec = self.d / "run", json.loads((self.d / "t.json").read_text())["files_sha256"]
        decode = ["decode", "--trained", str(self.d / "t.json"), "--run", str(run)]
        summary = lambda **k: C.write_json(self.d / "s.json", {"weights": {"sha256": k.get("weights", rec["weights"])}, "listed": {"metadata": {"sha256": k.get("metadata", rec["metadata"])}}})
        summary()
        self.assertIn("in the losses too", self.quiet(*decode, "--summary", self.d / "s.json"))
        for k in ("weights", "metadata"):
            summary(**{k: "0" * 64})
            with self.assertRaisesRegex(SystemExit, "other weights or other action statistics"):
                ST.main(decode + ["--summary", str(self.d / "s.json")])
        tw = {"file": "run/model.safetensors", "sha256": rec["weights"], "record": {"file": "t.json", "sha256": C.sha256_file(self.d / "t.json")},
              **{k: {"file": f"run/{ST.RUN_FILES[k]}", "sha256": rec[k]} for k in CK.KINDS}}
        self.assertEqual(CK.trained_files(tw, self.d)["metadata"]["sha256"], rec["metadata"])
        for bad in ({"sha256": "0" * 64}, *({k: dict(tw[k], sha256="0" * 64)} for k in (*CK.KINDS, "record")), {"record": {"file": "pending", "sha256": "pending"}}):
            with self.assertRaises(RuntimeError):
                CK.trained_files({**tw, **bad}, self.d)
        (run / "experiment_cfg" / "metadata.json").write_text("{}")
        with self.assertRaisesRegex(SystemExit, "metadata"):
            ST.main(decode)

    def test_the_composed_configuration_needs_the_limit(self):
        import test_train_fs1 as F1
        cfg = C.load_config(self.config(stats_sha="0" * 64))
        tree = F1.tree_with(F1.set_sentence(F1.TRANSFORM))
        lines = self.quiet("overrides", "--config", self.d / "c.yaml").split("\n")[:-1]
        self.assertEqual(lines, F1.WANT + ["train_dataset.dataset_kwargs.max_stats_episodes=7"])
        self.assertFalse(ST.composed(tree, lines, cfg)["passed"])
        tree["train_dataset"]["dataset_kwargs"] = {"max_stats_episodes": 512}
        self.assertFalse(ST.composed(tree, lines, cfg)["passed"])
        tree["train_dataset"]["dataset_kwargs"] = {"max_stats_episodes": 7}
        self.assertTrue(ST.composed(tree, lines, cfg)["passed"])
        self.assertFalse(ST.composed(tree, lines[:2], cfg)["passed"])


class Configs(unittest.TestCase):
    def leaves(self, name):
        flat = lambda d, p="": {k2: v2 for k, v in d.items() for k2, v2 in (flat(v, f"{p}{k}.") if isinstance(v, dict) else {p + k: v}).items()}
        return flat(yaml.safe_load((EXP / name).read_text(encoding="utf-8")))

    def test_what_differs_from_train_fs1(self):
        a, b = self.leaves("config-train-side.yaml"), self.leaves("config-train-fs1.yaml")
        diff = {k for k in set(a) | set(b) if a.get(k, "absent") != b.get(k, "absent") and not k.startswith("splits.")}
        self.assertEqual(diff, {"run_name", "audio.ear_noise_dbfs", "audio.features.standardize.weighting", "sampling.mode", "sampling.half_ids_file", "sampling.half_ids_sha256",
                                "train.split", "machine.stop_hours", "amendment_confirmed", "action_statistics.max_episodes", "schedule.budgets_min.m0"})
        self.assertEqual((a["schedule.budgets_min.m0"], b["schedule.budgets_min.m0"], str(a["amendment_confirmed"])), (0, 120, "2026-12-26"))
        self.assertEqual((a["audio.ear_noise_dbfs"], a["train.max_steps"], a["train.batch"], a["instruction.default_instruction"]), (-44.0, 2200, 12, "Go to the sound."))
        self.assertEqual(a["audio.features.standardize.weighting"], "every_window")

    def test_what_is_pending_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "pending"):
            C.load_config(CONFIG)
        c = C.load_config(CONFIG, allow_pending=True)
        self.assertEqual(set(C.pending_values(c)), {"machine.stop_hours", "splits.side.stats_sha256", "audio.features.standardize.stats_sha256"})

    def test_the_split_on_record_is_the_configs(self):
        c = C.load_config(CONFIG, allow_pending=True)
        sp = C.check_split_counts(c)
        self.assertEqual((sp["train"]["routes"], sp["train"]["walks"], sp["heldout"]["routes"], sp["heldout"]["walks"], sp["development_walks"]), (377, 371, 85, 77, 180))
        self.assertEqual(c["action_statistics"]["max_episodes"], sp["train"]["episodes"])
        self.assertEqual(sp["walks_train_ids_sha256"], c["sampling"]["half_ids_sha256"])
        self.assertEqual(sp["overfit_ids_sha256"], c["overfit"]["episodes_sha256"])

    def test_the_encoder_service_wants_the_same_hiss(self):
        import stope_audio_service as AS
        from test_train_closedloop import XCFG
        ecfg = yaml.safe_load((EXP / "config-eval-side.yaml").read_text(encoding="utf-8"))
        audio = C.load_config(CONFIG, allow_pending=True)["audio"]
        self.assertIsNotNone(AS.feature_settings(ecfg, XCFG, audio))
        with self.assertRaises(SystemExit):
            AS.feature_settings(ecfg, XCFG, {k: v for k, v in audio.items() if k != "ear_noise_dbfs"})

    def test_the_gates_config(self):
        g = C.load_config(EXP / "config-side-gate.yaml")
        t = g["targeted"]
        self.assertEqual((g["train_config"], t["conditions"], t["required"], t["least"]), (CONFIG.name, ["intact", "swapped"], ["intact", "swapped"], {"steps": 205, "scenes": 55}))
        self.assertEqual(len(t["steps_sha256"]), 64)


class Blocks(Tmp):
    def dry(self, name, before=None, **env):
        import test_train_blocks as B
        tr = self.d / "tr"
        tr.mkdir()
        data = self.d / "WNM-3D" / "data" / "interiorgs_lerobot_train"
        if before:
            data.parent.mkdir(parents=True)
            before(data)
        cfg = yaml.safe_load(CONFIG.read_text())
        cfg["splits"]["side"]["stats_sha256"], cfg["machine"]["stop_hours"] = "0" * 64, 30
        (self.d / CONFIG.name).write_text(yaml.safe_dump(cfg, sort_keys=False))
        (tr / "run_name").write_text("train-side")
        (tr / "stop_at").write_text(str(int(time.time()) + 90000))
        (tr / "fs1_overrides.txt").write_text("a=b\nc=d\n")
        r = B.run([BLOCKS / f"{name}.sh"], B.dry_env(self.d, self.d / CONFIG.name, **env))
        self.lines = [" ".join(x[3:]) for x in B.dry_lines(self.d)] if (tr / "dry.log").exists() else []
        return r.returncode, r.stdout.decode(), [x[4:] for x in B.dry_lines(self.d) if x[3] == "python"] if self.lines else [], tr / "out" / "train-side"

    def test_the_training_block(self):
        rc, out, calls, o = self.dry("train")
        self.assertEqual(rc, 0, out)
        self.assertTrue((o / "TRAINED_OK").exists() and (o / "TRAIN_DONE").exists())
        self.assertIn(["side_train.py", "trained"], [c[:2] for c in calls])
        first = lambda x: next(i for i, l in enumerate(self.lines) if x in l)   # noqa: E731
        order = [first(x) for x in ("stopa_measure.py keys-check", "stopa_measure.py preflight", "side_train.py overrides", "DRY_RUN=true", "side_train.py composed", f"OUTPUT_DIR={o}/runs/train", "side_train.py trained")]
        self.assertEqual(order, sorted(order))
        self.assertIn("train-split-side-v1/train_ids.txt", self.lines[order[0]])
        self.assertIn("side-data-v1/store", self.lines[order[1]])
        self.assertTrue(all("train_dataset.dataset_kwargs.max_stats_episodes=748" in self.lines[i] for i in (order[3], order[5])))
        link = self.d / "WNM-3D" / "data" / "interiorgs_lerobot_train"
        self.assertTrue(os.readlink(link).endswith("results/side-data-v1/lerobot/train"))
        self.assertEqual((self.d / "tr" / "fs1_overrides.txt").read_text().count("\n"), 3)

    def nothing_trained(self, rc, out, o, says):
        self.assertNotEqual(rc, 0)
        self.assertIn(says, out)
        self.assertFalse([l for l in self.lines if "/runs/train" in l])
        self.assertTrue((o / "RUN_FAILED").exists())
        self.assertFalse((o / "TRAIN_DONE").exists() or (o / "TRAINED_OK").exists())

    def test_something_else_in_the_training_folders_place_stops_before_the_training(self):
        rc, out, _, o = self.dry("train", before=lambda p: p.mkdir())
        self.nothing_trained(rc, out, o, "is not the link to")

    def test_a_link_to_another_folder_stops_before_the_training(self):
        rc, out, _, o = self.dry("train", before=lambda p: p.symlink_to(self.d))
        self.nothing_trained(rc, out, o, "is a link to something other")

    def test_a_check_that_ends_stops_before_the_training(self):
        rc, out, _, o = self.dry("train", TRAIN_DRY_DIE="side_inputs")
        self.nothing_trained(rc, out, o, "ended without a word")

    def test_a_folder_with_a_walk_missing_is_refused(self):
        import stopa_measure as SM
        self.split()
        for rows, rc in ((TRAINED, 0), (TRAINED[1:], 7), (list(zip(ORDER, LENGTHS)), 7)):
            root = self.folder(self.d / "keys", rows)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(SM.main(["keys-check", "--data-root", str(root), "--ids", str(self.d / "split" / "train_ids.txt"), "--out", str(self.d / "k.json")]), rc)

    def test_the_folder_is_linked_once_and_refused_with_saved_statistics(self):
        root = self.folder(self.d / "made", TRAINED)
        place = lambda: subprocess.run(["bash", "-c", f'X=x; step() {{ echo "$*"; }}; source "{BLOCKS}/vars.sh"; place_folder "$1" "$2"', "_", str(root), str(self.d / "w" / "data")], capture_output=True, text=True)
        self.assertEqual([place().returncode, place().returncode], [0, 0])
        self.assertEqual(os.readlink(self.d / "w" / "data"), str(root))
        (root / P.STATISTICS_FILE).write_text("{}")
        r = place()
        self.assertEqual(r.returncode, 1)
        self.assertIn("saved action statistics", r.stdout)
        self.assertIn("export WNM_OVERRIDES_FILE=$OVR DATALOADER_PERSISTENT_WORKERS=false", (BLOCKS / "train.sh").read_text())

    def test_the_gate_block_reads_the_development_folder_and_the_new_store(self):
        import stopa_measure as SM
        import targeted_read as T
        rc, out, calls, o = self.dry("gate")
        self.assertEqual(rc, 0, out)
        self.assertTrue((o / "GATE_DONE").exists())
        got = {c[1]: SM.build_parser().parse_args(c[1:]) for c in calls if c[0] == "stopa_measure.py"}
        l = got["losses"]
        self.assertTrue(l.data_root.endswith("side-data-v1/lerobot/development") and l.audio_dir.endswith("side-data-v1/store"))
        self.assertEqual((l.pick, l.conditions, l.index_mode, l.listed_transforms), ("listed", "intact,swapped", "eval", "train"))
        self.assertTrue(l.metadata.endswith("runs/train/experiment_cfg/metadata.json") and l.weights.endswith("runs/train/model.safetensors"))
        self.assertEqual(got["preflight"].data_root, [l.data_root])
        self.assertEqual([c[1] for c in calls if c[0] == "side_train.py"], ["decode", "decode"])
        self.assertIn("--summary", calls[[c[0] for c in calls].index("targeted_read.py") - 1])
        read = T.build_parser().parse_args(next(c for c in calls if c[0] == "targeted_read.py")[1:])
        self.assertTrue(read.config.endswith("config-side-gate.yaml"))

    def test_the_scripts_parse_and_hold_no_comments(self):
        for f in sorted(BLOCKS.glob("*.sh")):
            self.assertEqual(subprocess.run(["bash", "-n", str(f)]).returncode, 0)
            self.assertFalse([x for x in f.read_text().splitlines()[1:] if x.lstrip().startswith("#")])


if __name__ == "__main__":
    unittest.main()

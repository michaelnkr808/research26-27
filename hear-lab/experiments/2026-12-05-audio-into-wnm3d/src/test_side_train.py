from __future__ import annotations

import collections
import contextlib
import io
import json
import os
import re
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import yaml

import dagger_dryrun as DD
import sampler_dryrun as SD
import side_train as ST
import side_train_fake as SF
import stopa_measure as SM
import stopa_common as C
import stopa_patch as P
import stopa_runtime as R
import train_data as TD

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
CONFIG = EXP / "config-train-side.yaml"
BLOCKS = HERE / "side_train_blocks"
I = ST.I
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
        for bad, says in ((dict(used=6), "not from all 7"), (dict(limit=512), "not from all 7"), (dict(saved=off), "q99"), (dict(norm=off), "q99"), (dict(halves=(3, 3)), "draw"), (dict(mode="as_they_come"), "draw"), (dict(kept="true"), "second pass"), (dict(batch=8), "batch")):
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
        lines = I.config_overrides(cfg)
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
                                "train.split", "machine.stop_hours", "amendment_confirmed", "action_statistics.max_episodes", "schedule.budgets_min.m0", "machine.upload_wait_min"})
        self.assertEqual((a["schedule.budgets_min.m0"], b["schedule.budgets_min.m0"], str(a["amendment_confirmed"])), (0, 120, "2026-12-26"))
        self.assertEqual((a["audio.ear_noise_dbfs"], a["train.max_steps"], a["train.batch"], a["instruction.default_instruction"]), (-44.0, 2200, 12, "Go to the sound."))
        self.assertEqual(a["audio.features.standardize.weighting"], "every_window")

    def test_a_pending_value_is_refused(self):
        c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        c["splits"]["side"]["stats_sha256"], c["machine"]["stop_hours"] = "0" * 64, 30
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.yaml"
            p.write_text(yaml.safe_dump(c), encoding="utf-8")
            C.load_config(p)
            for table, key in ((c["splits"]["side"], "stats_sha256"), (c["machine"], "stop_hours")):
                kept, table[key] = table[key], "pending"
                p.write_text(yaml.safe_dump(c), encoding="utf-8")
                with self.assertRaisesRegex(SystemExit, "pending"):
                    C.load_config(p)
                table[key] = kept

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


class Statistics(Tmp):
    def test_a_measure_compares_what_it_applies_with_the_config(self):
        cfg = C.load_config(self.config(stats_sha="0" * 64))
        whole = {"limit": 7, "episodes_in_folder": 7, "episodes_used": 7}
        data = lambda *recs: types.SimpleNamespace(datasets=[types.SimpleNamespace(_stopa_statistics=r) for r in recs])
        own, gate = types.SimpleNamespace(), types.SimpleNamespace(data_root="dev", metadata=str(self.d / "run/experiment_cfg/metadata.json"), pick="listed")
        SM.check_statistics(cfg, data(whole), own)
        for bad in (dict(whole, episodes_used=6), dict(whole, limit=512), dict(whole, episodes_in_folder=8), None):
            with self.assertRaisesRegex(RuntimeError, "not from all 7"):
                SM.check_statistics(cfg, data(bad), own)
        Inputs.trained(self)
        development = data({"limit": 7, "episodes_in_folder": 3, "episodes_used": 3})
        SM.check_statistics(cfg, development, gate)
        for a in (types.SimpleNamespace(data_root="dev", metadata=None), types.SimpleNamespace(**{**vars(gate), "pick": "even"})):
            with self.assertRaisesRegex(RuntimeError, "not the training folder"):
                SM.check_statistics(cfg, development, a)
        Inputs.trained(self, used=6)
        with self.assertRaisesRegex(RuntimeError, "not from all 7"):
            SM.check_statistics(cfg, development, gate)
        Inputs.trained(self, saved=dict(Q, q01=[-0.5, -0.6, -0.9]))
        with self.assertRaisesRegex(RuntimeError, "q01"):
            SM.check_statistics(cfg, development, gate)
        SM.check_statistics({}, data(None), own)

    def test_the_overrides_come_from_the_config(self):
        import test_train_fs1 as F1
        for name, lines in (("config-train-fs1.yaml", F1.WANT), ("config-train-dagger.yaml", F1.WANT), (CONFIG.name, F1.WANT + ["train_dataset.dataset_kwargs.max_stats_episodes=748"])):
            cfg = I.load_yaml(EXP / name)
            self.assertEqual(I.config_overrides(cfg), lines)
            check = lambda text: subprocess.run(["bash", "-c", f'fs1py() {{ "{sys.executable}" "{HERE}/trainfs1_blocks/instruction.py" "$@"; }}; step() {{ echo "$*"; }}; B=; O=; X=; TR="$2"; WNM=; DATA_NAME=; eval "$(grep "^overrides_ok" "{HERE}/trainfs1_blocks/vars.sh")"; CFG="$1"; OVR="$2/o"; FS1_CFG_NAME=c; overrides_ok',
                                                 "_", str(EXP / name), str(self.d)], capture_output=True, text=True).returncode
            for text, ok in (("\n".join(lines) + "\n", True), ("\n".join(lines[:-1]) + "\n", False), ("\n".join(lines + ["a=b"]) + "\n", False), ("\n".join(lines[:-1] + ["a=b"]) + "\n", False)):
                (self.d / "o").write_text(text)
                self.assertEqual(check(text) == 0, ok, (name, text))
            self.assertTrue(I.overrides_present(lines, F1.SENT, I.statistics_lines(cfg))["passed"])
        self.assertFalse(I.overrides_present(F1.WANT, F1.SENT, I.statistics_lines(cfg))["passed"])


class Blocks(Tmp):
    def test_a_folder_with_a_walk_missing_is_refused(self):
        self.split()
        for rows, rc in ((TRAINED, 0), (TRAINED[1:], 7), (list(zip(ORDER, LENGTHS)), 7)):
            root = self.folder(self.d / "keys", rows)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(SM.main(["keys-check", "--data-root", str(root), "--ids", str(self.d / "split" / "train_ids.txt"), "--out", str(self.d / "k.json")]), rc)

    def test_the_folder_is_linked_once_and_refused_otherwise(self):
        root = self.folder(self.d / "made", TRAINED)
        place = lambda to: subprocess.run(["bash", "-c", f'X=x; step() {{ echo "$*"; }}; source "{BLOCKS}/vars.sh"; place_folder "$1" "$2"', "_", str(root), str(to)], capture_output=True, text=True)
        self.assertEqual([place(self.d / "w" / "data").returncode for _ in range(2)], [0, 0])
        self.assertEqual(os.readlink(self.d / "w" / "data"), str(root))
        (self.d / "w" / "other").symlink_to(self.d)
        for to, says in ((self.d / "made", "is not the link to"), (self.d / "w" / "other", "is a link to something other")):
            r = place(to)
            self.assertEqual(r.returncode, 1)
            self.assertIn(says, r.stdout)
        (root / P.STATISTICS_FILE).write_text("{}")
        r = place(self.d / "w" / "data")
        self.assertEqual(r.returncode, 1)
        self.assertIn("saved action statistics", r.stdout)

    def test_a_pending_value_is_found_without_python(self):
        text = CONFIG.read_text(encoding="utf-8")
        for t, rc in (("a: 1\nb: impending\n", 0), ("a: pending\n", 1), ("a:\n  b: 'pending'\n", 1), ("a: [x]\nc: pending  # the owner's\n", 1), ("a:\n- pending\n", 1)):
            (self.d / "c.yaml").write_text(t)
            r = subprocess.run(["bash", "-c", f'X=x; O="$1"; step() {{ echo "$*"; }}; source "{BLOCKS}/vars.sh"; nothing_pending "$1/c.yaml"', "_", str(self.d)], capture_output=True, text=True)
            self.assertEqual(r.returncode, rc, t)
        self.assertIn("schedule:", text)

    def test_the_gates_sentence(self):
        read = lambda step: {"primary_set": "development", "development": {"n_samples": 461, "n_scenes": 131, "intact_minus_swapped": {"step": step, "reading": "words", "interval": {}}}}
        for got, says in ((ST.gate_result(read(5), None), "GATE PASS, reading 5"), (ST.gate_result(read(1), None), "GATE MISS, reading 1"),
                          (ST.gate_result({"unreadable": "unreadable: 3 steps"}, None), "GATE UNREADABLE"), (ST.gate_result(None, 7), "GATE NOT READ: its measurement ended early, exit 7")):
            self.assertIn(says, got["result"])
        with self.assertRaises(SystemExit):
            ST.main(["reading", "--out", str(self.d / "g.json")])

    def test_the_scripts_parse_and_hold_no_comments(self):
        for f in sorted(BLOCKS.glob("*.sh")) + [HERE / "train_blocks" / "chain.sh"]:
            self.assertEqual(subprocess.run(["bash", "-n", str(f)]).returncode, 0)
            self.assertFalse([x for x in f.read_text().splitlines()[1:] if x.lstrip().startswith("#")])


class Machine:
    TRAIN_WALKS, TRAIN_ROUTES = [f"000{k}_1_90000{k}" for k in range(1, 6)], [f"000{k}_1_{k}" for k in range(1, 7)]
    HELD_ROUTES, HELD_WALKS, DEVELOPMENT = ["0009_1_1"], ["0009_1_900009"], [f"{1000 + k}_1_900001" for k in range(60)]
    FRAMES, STEPS = 9, 4

    def __init__(self, base: Path):
        SD.commit_files(base / "commit")
        self.commit = base / "commit"
        self.exp = self.commit / "hear-lab/experiments" / SD.NAME
        data = self.exp / "results/side-data-v1"
        ids = {"routes-train": self.TRAIN_ROUTES, "walks-train": self.TRAIN_WALKS, "routes-heldout": self.HELD_ROUTES, "walks-heldout": self.HELD_WALKS, "walks-development": self.DEVELOPMENT}
        for d in ("lists", "store", "features", "videos"):
            (data / d).mkdir(parents=True, exist_ok=True)
        for k, v in ids.items():
            TD.write_ids(data / "lists" / f"{k}.txt", v)
        for part, names in (("train", ids["routes-train"] + ids["walks-train"]), ("heldout", ids["routes-heldout"] + ids["walks-heldout"]), ("development", self.DEVELOPMENT)):
            (data / "lerobot" / part / "meta").mkdir(parents=True)
            (data / "lerobot" / part / "meta/episodes.jsonl").write_text("".join(json.dumps(self.row(i, e)) + "\n" for i, e in enumerate(sorted(names))))
        rng = np.random.default_rng(1)
        everyone = [e for v in ids.values() for e in v]
        for e in everyone:
            f, t = rng.normal(size=(self.FRAMES, 10, 192)).astype(np.float32).round(1), np.zeros((self.FRAMES, 10, 768), np.float32)
            np.savez_compressed(data / "store" / f"{e}.npz", tokens=t, tokens_swapped=t, feats=f, feats_swapped=-f)
        config = yaml.safe_load((self.exp / CONFIG.name).read_text(encoding="utf-8"))
        C.write_json(data / "features/ref.json", {"ear_noise_dbfs": config["audio"]["ear_noise_dbfs"], "gain_db": config["audio"]["gain"]["gain_db"]})
        C.write_json(data / "store_meta.json", {e: {"n": self.FRAMES} for e in everyone})
        (data / "videos/not-uploaded.mp4").write_text("x")
        self.manifest(self.exp)
        (data / "videos/not-uploaded.mp4").unlink()
        gate = self.exp / "results/side-gate-v1/steps.jsonl"
        gate.parent.mkdir()
        gate.write_text("".join(json.dumps({"set": "development", "episode": e, "scene": e.rsplit("_", 1)[0], "step": k, "part": "beside"}) + "\n" for e in self.DEVELOPMENT for k in range(self.STEPS)))
        shutil.rmtree(self.exp / "results/train-split-side-v1")
        self.python("side_train.py", "split", "--lists", data / "lists", "--out", self.exp / "results/train-split-side-v1")
        split = json.loads((self.exp / "results/train-split-side-v1/counts.json").read_text())["splitrun"]
        config["splits"]["side"].update({k: split[k] for k in ("train_ids_sha256", "heldout_ids_sha256", "overfit_ids_sha256")})
        config["sampling"]["half_ids_sha256"], config["action_statistics"]["max_episodes"] = split["walks_train_ids_sha256"], split["train"]["episodes"]
        self.write(self.exp, CONFIG.name, config)
        (self.exp / config["splits"]["side"]["stats_file"]).unlink(missing_ok=True)
        self.python("side_train.py", "stats", "--config", self.exp / CONFIG.name, "--data", data)
        config["splits"]["side"]["stats_sha256"], config["machine"]["stop_hours"] = C.sha256_file(self.exp / config["splits"]["side"]["stats_file"]), 30
        self.write(self.exp, CONFIG.name, config)
        gate_config = yaml.safe_load((self.exp / "config-side-gate.yaml").read_text(encoding="utf-8"))
        gate_config["targeted"]["steps_sha256"] = C.sha256_file(gate)
        self.write(self.exp, "config-side-gate.yaml", gate_config)

    def row(self, i, e):
        return {"episode_index": i, "scene": e.rsplit("_", 1)[0], "trajectory": e.rsplit("_", 1)[1], "length": self.FRAMES, "tasks": ["Go to the chair."]}

    def python(self, script, *args):
        r = subprocess.run([sys.executable, str(self.exp / "src" / script), *map(str, args)], capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)

    @staticmethod
    def write(exp, name, config):
        (exp / name).write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    @staticmethod
    def manifest(exp):
        subprocess.run([sys.executable, str(exp.parent / "2026-11-26-step2-audio-check/src/make_manifest.py"), str(exp / "results/side-data-v1")], check=True, capture_output=True)

    def rent(self, ws: Path) -> Path:
        repo = ws / "tr/repo"
        (repo / "hear-lab/experiments").mkdir(parents=True)
        for d in [Path("hear-lab/src"), *(p.relative_to(self.commit) for p in (self.commit / "hear-lab/experiments").iterdir())]:
            if d.name == SD.NAME:
                shutil.copytree(self.commit / d, repo / d)
            else:
                (repo / d).symlink_to(self.commit / d)
        tr = ws / "tr"
        (tr / "dry_environ").write_bytes(b"CONTAINER_ID=123\0CONTAINER_API_KEY=not-a-key\0")
        (tr / "dry_hft").write_text("not-a-token")
        (tr / "UPLOAD_DONE").touch()
        (ws / "home").mkdir()
        return repo / "hear-lab/experiments" / SD.NAME


ALL = ["setup", "setup_check", "inputs", "recheck", "instr_pre", "guard", "train", "instr_post", "trained", "aside", "gate", "finish"]


def upto(block):
    return ALL[:ALL.index(block) + 1]


def edit_config(name, change):
    def do(exp):
        c = yaml.safe_load((exp / name).read_text(encoding="utf-8"))
        change(c)
        Machine.write(exp, name, c)
    return do


def missing_walk(exp):
    f = exp / "results/side-data-v1/lerobot/train/meta/episodes.jsonl"
    f.write_text("".join(x + "\n" for x in f.read_text().splitlines() if Machine.TRAIN_WALKS[0].rsplit("_", 1)[1] not in x))
    Machine.manifest(exp)


def missing_file(part):
    return lambda exp: (exp / "results/side-data-v1" / part).unlink()


def left_statistics(exp):
    (exp / "results/side-data-v1/lerobot/train/meta/interiorgs_nav_stats.json").write_text("{}")


def no_own_instruction(exp):
    f = exp / "results/side-data-v1/lerobot/heldout/meta/episodes.jsonl"
    f.write_text(f.read_text().replace("Go to the chair.", "Go to the sound."))
    Machine.manifest(exp)


def upload_missing(exp):
    next(p for p in exp.parents if p.name == "tr").joinpath("UPLOAD_DONE").unlink()


def upload_never(exp):
    upload_missing(exp)
    edit_config(CONFIG.name, lambda c: c["machine"].update(upload_wait_min=0))(exp)


def upload_late_without_a_limit(exp):
    upload_missing(exp)
    edit_config(CONFIG.name, lambda c: c["machine"].pop("upload_wait_min"))(exp)


def few_steps(exp):
    f = exp / "results/side-gate-v1/steps.jsonl"
    f.write_text("".join(x + "\n" for x in f.read_text().splitlines()[:204]))
    edit_config("config-side-gate.yaml", lambda c: c["targeted"].update(steps_sha256=C.sha256_file(f)))(exp)


STOP = lambda h: edit_config(CONFIG.name, lambda c: c["machine"].update(stop_hours=h))
SCENARIOS = {
    "every check passes": ("", None, 30, "", ALL, "WORK_DONE", ["GATE PASS, reading 5", "OUTCOME: trained"]),
    "the stop is pending": ("", STOP("pending"), 30, "", [], "RUN_FAILED", ["still pending"]),
    "the feature statistics are pending": ("", edit_config(CONFIG.name, lambda c: c["splits"]["side"].update(stats_sha256="pending")), 30, "", [], "RUN_FAILED", ["still pending"]),
    "a file did not arrive whole": ("", missing_file(f"store/{Machine.DEVELOPMENT[3]}.npz"), 30, "", upto("setup_check"), "SETUP_FAILED", []),
    "the upload never arrives": ("", upload_never, 30, "", upto("setup_check"), "SETUP_FAILED", ["the upload has not arrived within 0 min"]),
    "the upload arrives late": ("", upload_missing, 30, "", ALL, "WORK_DONE", ["GATE PASS"]),
    "the upload arrives late and no limit is set": ("", upload_late_without_a_limit, 30, "", ALL, "WORK_DONE", ["GATE PASS"]),
    "no held-out episode has its own instruction": ("", no_own_instruction, 30, "", upto("inputs"), "RUN_FAILED", ["one sample for the instruction's check"]),
    "a walk is missing from the folder": ("", missing_walk, 30, "", upto("inputs"), "RUN_FAILED", ["missing 1, extra 0, duplicates 0; passed False"]),
    "saved statistics lie in the folder": ("", left_statistics, 30, "", upto("inputs"), "RUN_FAILED", ["saved action statistics lie in"]),
    "the inputs' check dies without a word": ("", None, 30, "side_inputs", upto("inputs"), "RUN_FAILED", ["without a marker"]),
    "another run's name": ("", edit_config(CONFIG.name, lambda c: c.update(run_name="other")), 30, "", upto("inputs"), "RUN_FAILED", ["is not this machine's run"]),
    "no time for the training and the gate": ("", STOP(14), 14, "", upto("guard") + ["finish"], "WORK_DONE", ["TIME: SKIP losses", "OUTCOME: no training was started"]),
    "the training fails": ("training_fails", None, 30, "", upto("train"), "RUN_FAILED", ["training exit 1"]),
    "the training drew from the routes alone": ("routes_only", None, 30, "", upto("trained"), "RUN_FAILED", ["after training. RULE"]),
    "the gate misses": ("gate_misses", None, 30, "", ALL, "WORK_DONE", ["GATE MISS, reading 2", "no driving test is asked for by default"]),
    "the gate's list is too short": ("", few_steps, 30, "", ALL, "WORK_DONE", ["GATE UNREADABLE: unreadable: 204 steps"]),
    "the gate's measurement fails": ("gate_crashes", None, 30, "", ALL, "WORK_DONE", ["GATE NOT READ", "OUTCOME: trained"]),
    "the gate dies without a word": ("", None, 30, "gate_read", ALL, "WORK_DONE", ["GATE NOT READ"]),
}


class Chain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t = tempfile.TemporaryDirectory()
        cls.addClassCleanup(t.cleanup)
        cls.d = Path(t.name).resolve()
        cls.made = Machine(cls.d)
        with ThreadPoolExecutor(5) as pool:
            cls.runs = dict(zip(SCENARIOS, pool.map(cls.walk, SCENARIOS)))

    @staticmethod
    def environment(ws, exp, scene="", die=""):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("TRAIN_", "TARGETED_", "FS1_", "WNM_", "STOPA_", "DATALOADER_"))}
        env.update(HOME=str(ws / "home"), TRAIN_DRY="1", TRAIN_DRY_ROOT=str(ws), TRAIN_DRY_PY=sys.executable, TRAIN_DRY_FAKE=str(exp / "src/side_train_fake.py"), TRAIN_DRY_DIE=die,
                   SIDE_DRY_SCENE=scene, UPLOAD_POLL_S="1", PYTHONDONTWRITEBYTECODE="1")
        return env

    @classmethod
    def walk(cls, label):
        scene, change, hours, die, *_ = SCENARIOS[label]
        ws = cls.d / re.sub(r"\W+", "-", label)
        exp = cls.made.rent(ws)
        if change:
            change(exp)
        env = cls.environment(ws, exp, scene, die)
        sh = lambda *a: subprocess.run(["bash", *map(str, a)], cwd=ws, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900)
        t = sh(exp / "src/train_blocks/timer.sh", "train-side", int(time.time()), hours, 2700)
        o = ws / "tr/out/train-side"
        with ThreadPoolExecutor(1) as one:
            first, second, waited = one.submit(sh, exp / "src/side_train_blocks/main.sh"), None, None
            if label == "every check passes":
                cls.until(first, lambda: "main block recheck" in (o / "steps.log").read_text(encoding="utf-8"))
                second = sh(exp / "src/side_train_blocks/main.sh")
            if label.startswith("the upload arrives late"):
                cls.until(first, lambda: "4c the uploaded inputs" in (o / "steps.log").read_text(encoding="utf-8"))
                time.sleep(3)
                waited = "main block inputs" not in (o / "steps.log").read_text(encoding="utf-8")
                (ws / "tr/UPLOAD_DONE").touch()
            m = first.result()
        again = sh(exp / "src/side_train_blocks/main.sh", "train") if label in ("no time for the training and the gate", "the training fails") else None
        lines = [x.split("\t") for x in (ws / "tr/dry.log").read_text(encoding="utf-8").splitlines() if x.startswith("DRY\t")]
        return types.SimpleNamespace(ws=ws, exp=exp, o=o, timer=t, main=m, again=again, second=second, waited=waited, steps=(o / "steps.log").read_text(encoding="utf-8"), lines=lines, flat=[" ".join(x[3:]) for x in lines])

    @staticmethod
    def until(first, there):
        while not there():
            if first.done():
                raise AssertionError(first.result().stdout)
            time.sleep(0.2)

    def launches(self, r, name=""):
        return [x for x in r.lines if "scripts/train/wnm_3d_stage2.sh" in x and any(a.startswith("OUTPUT_DIR=") and a.endswith(f"/runs/{name}" if name else "") for a in x)]

    def test_every_way_it_can_go(self):
        for label, (_, _, _, _, blocks, end, says) in SCENARIOS.items():
            r = self.runs[label]
            with self.subTest(label):
                logs = "\n".join(f"{f.name}: " + "\n".join(f.read_text(errors="replace").splitlines()[-8:]) for f in sorted((r.o / "blocks").glob("*.log")))
                self.assertEqual(r.timer.returncode, 0, r.timer.stdout)
                self.assertEqual(re.findall(r"main block (\w+)$", r.steps, re.M), blocks, r.main.stdout[-1500:] + logs)
                self.assertEqual(r.main.returncode, 0 if end == "WORK_DONE" else 1)
                ends = [m for m in ("WORK_DONE", "RUN_FAILED", "SETUP_FAILED", "RECHECK_FAILED") if (r.o / m).exists()]
                self.assertEqual(ends, [end], logs)
                for x in says:
                    self.assertIn(x, r.steps)
                self.assertLessEqual(len(self.launches(r, "train")), 1)
                self.assertEqual(bool(self.launches(r, "train")), "train" in blocks)
                self.assertFalse((r.ws / "tr/chain.lock").exists())
                self.assertFalse((r.ws / "tr/dry_hft").exists())
                self.assertIn(r.waited, (None, True))

    def test_a_second_start_beside_a_running_chain_changes_nothing(self):
        r = self.runs["every check passes"]
        self.assertEqual(r.second.returncode, 2, r.second.stdout)
        self.assertIn("a chain is running", r.second.stdout)
        with tempfile.TemporaryDirectory(dir=self.d) as t:
            ws = Path(t)
            exp = self.made.rent(ws)
            (ws / "tr/out/train-side").mkdir(parents=True)
            (ws / "tr/chain.lock").mkdir()
            for name, text in (("run_name", "train-side"), ("stop_at", "9999999999")):
                (ws / "tr" / name).write_text(text + "\n")
            STOP("pending")(exp)
            env = dict(os.environ, TRAIN_DRY="1", TRAIN_DRY_ROOT=str(ws), TRAIN_DRY_PY=sys.executable)
            m = subprocess.run(["bash", str(exp / "src/side_train_blocks/main.sh")], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True)
            self.assertEqual(m.returncode, 2, m.stdout + m.stderr)
            self.assertEqual([p for p in (ws / "tr/out/train-side").rglob("*") if p.is_file()], [])
            self.assertTrue((ws / "tr/chain.lock").is_dir() and (ws / "tr/dry_hft").exists())

    def test_a_killed_chain_leaves_nothing_running(self):
        for how in (signal.SIGTERM, signal.SIGKILL):
            with self.subTest(how.name), tempfile.TemporaryDirectory(dir=self.d) as t:
                ws = Path(t)
                exp = self.made.rent(ws)
                upload_missing(exp)
                env, o = self.environment(ws, exp), ws / "tr/out/train-side"
                sh = lambda f, *a: subprocess.run(["bash", str(exp / "src" / f), *map(str, a)], cwd=ws, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
                sh("train_blocks/timer.sh", "train-side", int(time.time()), 30, 2700)
                block = lambda: subprocess.run(["pgrep", "-f", str(exp / "src/train_blocks/setup_check.sh")], capture_output=True, text=True).stdout.split()
                with open(ws / "main.log", "w", encoding="utf-8") as log:
                    chain = subprocess.Popen(["bash", str(exp / "src/side_train_blocks/main.sh")], cwd=ws, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
                    self.addCleanup(chain.kill)
                    for _ in range(600):
                        if (o / "steps.log").is_file() and "4c the uploaded inputs" in (o / "steps.log").read_text(encoding="utf-8"):
                            break
                        time.sleep(0.2)
                    self.assertTrue(block())
                    chain.send_signal(how)
                    chain.wait(120)
                if how == signal.SIGKILL:
                    self.assertTrue(block())
                    tokens = [ws / "tr/dry_hft", ws / "tr/dry_hft2"]
                    for f in tokens:
                        f.touch()
                    again = sh("side_train_blocks/main.sh")
                    self.assertEqual(again.returncode, 2, again.stdout)
                    self.assertIn("chain_stop.sh", again.stdout)
                    with self.assertRaisesRegex(SystemExit, "still running"):
                        ST.main(["copied", "--run", str(o), "--no-weights"])
                    stop = sh("train_blocks/chain_stop.sh")
                    self.assertEqual(stop.returncode, 0, stop.stdout)
                    self.assertFalse([f for f in tokens if f.exists()])
                self.assertEqual(block(), [])
                self.assertFalse((ws / "tr/chain.lock").exists())
                self.assertTrue(list(o.glob("*_FAILED")))
                self.assertEqual(ST.not_copied(o, False), [])
                self.assertIn("no chain is running", sh("train_blocks/chain_stop.sh").stdout)

    def test_the_stop_beside_a_living_chain_leaves_a_copy_that_passes(self):
        with tempfile.TemporaryDirectory(dir=self.d) as t:
            ws = Path(t)
            exp = self.made.rent(ws)
            o = ws / "tr/out/train-side"
            o.mkdir(parents=True)
            for name, text in (("run_name", "train-side"), ("stop_at", "9999999999")):
                (ws / "tr" / name).write_text(text + "\n")
            (ws / "tr/chain.lock").mkdir()
            chain, other = (subprocess.Popen(["bash", "-c", "sleep 300; :", name], stdin=subprocess.DEVNULL) for name in ("main.sh", "endstep.sh"))
            for p in (chain, other):
                self.addCleanup(p.wait)
                self.addCleanup(p.kill)
            (ws / "tr/chain.lock/main").write_text(f"{chain.pid} main.sh\n")
            (ws / "tr/chain.lock/block").write_text(f"{other.pid}\n")
            stop = subprocess.run(["bash", str(exp / "src/train_blocks/chain_stop.sh")], cwd=ws, env=self.environment(ws, exp), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
            self.assertEqual(stop.returncode, 0, stop.stdout + stop.stderr)
            self.assertIsNotNone(chain.poll())
            self.assertIsNone(other.poll())
            self.assertIn("left alone", stop.stdout)
            self.assertEqual(ST.not_copied(o, False), [])

    def test_the_order_of_the_paid_steps(self):
        r = self.runs["every check passes"]
        order = ["keys-check --data-root " + str(r.ws / "WNM-3D/data"), "runs/dryrun-inputs", "side_train.py composed", "stopa_measure.py zeroinit", "runs/fit12", "runs/timed", "runs/overfit", "instruction.py composed",
                 "stopa_measure.py budget --config " + str(r.exp / "config-side-gate.yaml") + " --step losses --step training_overrun --plus-steps 2200", f"OUTPUT_DIR={r.o}/runs/train ", "instruction.py saved --conf " + str(r.o / "runs/train"),
                 "side_train.py trained", "side_train.py aside", "side_train.py decode", "stopa_measure.py losses --config", "targeted_read.py", "side_train.py reading", "make_manifest.py " + str(r.o)]
        at = [next(i for i, l in enumerate(r.flat) if x in l + " ") for x in order[:-4]]
        at += [max(i for i, l in enumerate(r.flat) if x in l + " ") for x in order[-4:]]
        self.assertEqual(at, sorted(at), list(zip(order, at)))

    def test_every_launch_gets_the_configs_overrides(self):
        r = self.runs["every check passes"]
        lines = I.config_overrides(I.load_yaml(r.exp / CONFIG.name))
        self.assertEqual(len(lines), 3)
        for name in ("dryrun-inputs", "dryrun", "fit12", "timed", "overfit", "train", "dryrun-targeted"):
            (x,) = self.launches(r, name)
            self.assertEqual(x[x.index("scripts/train/wnm_3d_stage2.sh") + 1:], lines)
        self.assertEqual(json.loads((r.o / "trained.json").read_text())["action_statistics"]["episodes_used"], 11)

    def test_nothing_is_set_up_or_fetched_for_sound_or_video(self):
        r = self.runs["every check passes"]
        fetched = [x[5] for x in r.lines if x[3:5] == ["hf", "download"]]
        self.assertEqual(sorted(fetched), ["TeleEmbodied/WNM-3D", "Wan-AI/Wan2.1-I2V-14B-480P", "Wan-AI/Wan2.2-TI2V-5B", "facebook/VGGT-Omega", "google/umt5-xxl"])
        self.assertFalse([l for l in r.flat if re.search(r"miniconda|gsplat|export_poses|convert_interiorgs|MiDasheng", l, re.I)])
        self.assertFalse((r.ws / "tr/dry_hft").exists())
        self.assertFalse((r.exp / "results/side-data-v1/videos/not-uploaded.mp4").exists())

    def test_a_pending_value_starts_nothing(self):
        for label in ("the stop is pending", "the feature statistics are pending"):
            r = self.runs[label]
            self.assertFalse([l for l in r.lines if l[1] == "main" and not ("make_manifest.py" in " ".join(l))])
            self.assertFalse(self.launches(r))

    def test_the_guard_counts_the_gate(self):
        r = self.runs["no time for the training and the gate"]
        said = re.search(r"SKIP losses\+training_overrun: (\d+) min to the stop, needs (\d+)", r.steps)
        left, need = map(int, said.groups())
        self.assertEqual(need, round(2200 * SF.STEP_S / 60 + 20 + 50))
        self.assertTrue(need - 70 + 30 < left < need + 30)
        self.assertTrue((r.o / "ENDED").exists())
        self.assertEqual(r.again.returncode, 2)
        self.assertIn("not started again", r.again.stdout)

    def test_a_failed_training_is_not_started_again(self):
        r = self.runs["the training fails"]
        self.assertEqual(r.again.returncode, 2)
        self.assertEqual(len(self.launches(r, "train")), 1)
        self.assertFalse((r.o / "gate.json").exists())

    def test_the_weights_are_kept_whatever_the_gate_says(self):
        for label, (*_, blocks, _, _) in ((k, v) for k, v in SCENARIOS.items() if "aside" in v[4]):
            r = self.runs[label]
            with self.subTest(label):
                check = subprocess.run(["shasum", "-a", "256", "-c", "env/weights.sha256"], cwd=r.o, capture_output=True, text=True)
                self.assertEqual((check.returncode, check.stdout.count(": OK")), (0, 6), check.stdout + check.stderr)
                self.assertFalse(os.access(r.o / "runs/train/model.safetensors", os.W_OK))
                gate = json.loads((r.o / "gate.json").read_text())
                self.assertTrue(gate["result"].startswith("GATE"))
                self.assertEqual((r.o / "GATE_FAILED").exists(), "NOT READ" in gate["result"])
                self.assertNotIn("_1_9", json.dumps(gate))

    @staticmethod
    def not_fetched(folder, names):
        return [n for n in names if n.endswith(".safetensors") and Path(folder).name != "train"]

    def test_every_end_can_be_copied_off_and_checked(self):
        for label, (*_, end, _) in SCENARIOS.items():
            with self.subTest(label), tempfile.TemporaryDirectory(dir=self.d) as t:
                copy = Path(t) / "copy"
                shutil.copytree(self.runs[label].o, copy, ignore=self.not_fetched)
                self.assertEqual(ST.not_copied(copy, False), [])
                said = io.StringIO()
                with contextlib.redirect_stdout(said):
                    self.assertEqual(ST.main(["copied", "--run", str(copy), "--no-weights"]), 0)
                if end != "WORK_DONE":
                    self.assertIn(end, said.getvalue())
                    with self.assertRaisesRegex(SystemExit, "no trained weights"):
                        ST.main(["copied", "--run", str(copy)])
                for f in [copy / "steps.log", copy / end, *sorted((copy / "blocks").glob("*.log"))[-1:]]:
                    kept = f.read_bytes()
                    for damage in (lambda: f.write_bytes(kept + b"x"), f.unlink):
                        damage()
                        with self.assertRaisesRegex(SystemExit, "do not destroy"):
                            ST.main(["copied", "--run", str(copy), "--no-weights"])
                    f.write_bytes(kept)
                (copy / "manifest.sha256").unlink()
                with self.assertRaisesRegex(SystemExit, "no manifest"):
                    ST.main(["copied", "--run", str(copy), "--no-weights"])

    def test_the_machine_is_only_destroyed_after_a_whole_copy(self):
        with tempfile.TemporaryDirectory(dir=self.d) as t:
            copy = Path(t) / "copy"
            shutil.copytree(self.runs["every check passes"].o, copy, ignore=self.not_fetched)
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                self.assertEqual(ST.main(["copied", "--run", str(copy)]), 0)
            self.assertIn("with the trained weights: GATE PASS", said.getvalue())
            for name in ("runs/train/model.safetensors", "gate.json", "runs/train/stopa_sampling.json"):
                f = copy / name
                kept = f.read_bytes()
                f.chmod(0o644)
                for damage in (lambda: f.write_bytes(kept + b"x"), f.unlink):
                    damage()
                    with self.assertRaisesRegex(SystemExit, "do not destroy"):
                        ST.main(["copied", "--run", str(copy)])
                f.write_bytes(kept)
            self.assertEqual(ST.not_copied(copy, True), [])
        ended = self.runs["no time for the training and the gate"].o
        with self.assertRaisesRegex(SystemExit, "no trained weights"):
            ST.main(["copied", "--run", str(ended)])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ST.main(["copied", "--run", str(ended), "--no-weights"]), 0)

    def test_every_python_line_parses(self):
        for label in ("every check passes", "no time for the training and the gate"):
            n, bad = DD.python_lines(self.runs[label].ws)
            self.assertEqual(bad, [])
            self.assertGreater(n, 20)


if __name__ == "__main__":
    unittest.main()

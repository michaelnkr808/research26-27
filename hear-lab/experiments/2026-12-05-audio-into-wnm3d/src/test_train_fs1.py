from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
F = HERE / "trainfs1_blocks"
TB = HERE / "train_blocks"
TGB = HERE / "targeted_blocks"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(F))

import instruction as I

SENT = "Go to the sound."
WANT = ["model_specific_transform.always_use_default_instruction=true",
        "model_specific_transform.default_instruction='Go to the sound.'"]
MAIN_RESULTS = Path("/Users/michaelr808/Desktop/research/research26-27/hear-lab/experiments/2026-12-05-audio-into-wnm3d/results")
TRAIN_V1_CONF = MAIN_RESULTS / "train-v1/runs/train/experiment_cfg/conf.yaml"
TRANSFORM = {"_target_": "gammanav.vln.model.wnm_3d.transform.wnm_3d_cotrain.WNM3DTransform",
             "default_instruction": "Perform the default behavior.", "language_dropout_prob": 0.0,
             "always_use_default_instruction": False, "max_state_dim": 64, "max_action_dim": 32, "max_length": 512,
             "state_horizon": 4, "action_horizon": 8, "tokenizer_path": "tok"}


def tree_with(node: dict) -> dict:
    other = [{"_target_": f"gammanav.vln.data.transform.T{i}"} for i in range(10)]
    lst = lambda: {"transforms": other + [copy.deepcopy(node)]}
    return {"model_specific_transform": copy.deepcopy(node), "transform_interiorgs": lst(),
            "transforms": {"interiorgs": lst()}, "train_dataset": {"all_transforms": {"interiorgs": lst()}}}


def set_sentence(node: dict) -> dict:
    return dict(node, always_use_default_instruction=True, default_instruction=SENT)


def sha256(p) -> str:
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class TestInstruction(unittest.TestCase):
    def test_sentence_and_override_lines(self):
        cfg = I.load_yaml(EXP / "config-train-fs1.yaml")
        self.assertEqual(I.expected_instruction(cfg), SENT)
        self.assertEqual(I.override_lines(SENT), WANT)
        for bad in ({"always_use_default_instruction": False, "default_instruction": SENT},
                    {"always_use_default_instruction": "true", "default_instruction": SENT},
                    {"always_use_default_instruction": True, "default_instruction": ""},
                    {"always_use_default_instruction": True, "default_instruction": " Go."},
                    {"always_use_default_instruction": True, "default_instruction": "Go to the sound's side."},
                    {"always_use_default_instruction": True, "default_instruction": "Go $HOME"},
                    {"always_use_default_instruction": True}):
            with self.assertRaises(SystemExit, msg=str(bad)):
                I.expected_instruction({"instruction": bad})
        with self.assertRaises(SystemExit):
            I.expected_instruction(I.load_yaml(EXP / "config-train.yaml"))

    def test_all_four_set_passes(self):
        rep = I.check_tree(tree_with(set_sentence(TRANSFORM)), SENT)
        self.assertTrue(rep["passed"], rep)
        self.assertEqual(rep["n_found"], 4)
        self.assertEqual(sorted(r["path"] for r in rep["nodes"]),
                         sorted(I.dotted(p) for p in I.EXPECTED_PATHS))

    def test_release_values_refused(self):
        rep = I.check_tree(tree_with(TRANSFORM), SENT)
        self.assertFalse(rep["passed"])
        self.assertEqual([r["ok"] for r in rep["nodes"]], [False] * 4)

    def test_one_node_unset_refused(self):
        t = tree_with(set_sentence(TRANSFORM))
        t["transform_interiorgs"]["transforms"][10] = copy.deepcopy(TRANSFORM)
        rep = I.check_tree(t, SENT)
        self.assertFalse(rep["passed"])
        self.assertEqual(sum(not r["ok"] for r in rep["nodes"]), 1)
        t = tree_with(set_sentence(TRANSFORM))
        t["model_specific_transform"]["default_instruction"] = "Go to the sound"
        self.assertFalse(I.check_tree(t, SENT)["passed"])

    def test_index_path_override_shape_refused(self):
        t = tree_with(set_sentence(TRANSFORM))
        bare = {"always_use_default_instruction": True, "default_instruction": SENT}
        t["transform_interiorgs"]["transforms"][10] = dict(bare)
        t["transforms"]["interiorgs"]["transforms"][10] = dict(bare)
        t["train_dataset"]["all_transforms"]["interiorgs"]["transforms"][10] = dict(bare)
        rep = I.check_tree(t, SENT)
        self.assertFalse(rep["passed"])
        self.assertEqual(rep["n_found"], 1)
        self.assertEqual([r["is_transform"] for r in rep["nodes"]], [True, False, False, False])

    def test_extra_transform_refused(self):
        t = tree_with(set_sentence(TRANSFORM))
        t["elsewhere"] = [set_sentence(TRANSFORM)]
        rep = I.check_tree(t, SENT)
        self.assertFalse(rep["passed"])
        self.assertEqual(rep["unexpected_paths"], ["elsewhere.0"])

    def test_overrides_present(self):
        self.assertTrue(I.overrides_present(["a=1"] + WANT, SENT)["passed"])
        rep = I.overrides_present(["a=1", WANT[0]], SENT)
        self.assertFalse(rep["passed"])
        self.assertEqual(rep["missing"], [WANT[1]])

    def test_config_diff_of_the_committed_files(self):
        fs1 = I.load_yaml(EXP / "config-train-fs1.yaml")
        base = I.load_yaml(EXP / "config-train.yaml")
        rep = I.config_diff(fs1, base)
        self.assertTrue(rep["passed"], rep)
        self.assertEqual(rep["changed"], ["instruction.always_use_default_instruction", "instruction.default_instruction",
                                          "machine.stop_hours", "run_name"])
        self.assertEqual(fs1["run_name"], "train-fs1")
        self.assertTrue(fs1["machine"]["stop_hours"] == "pending" or fs1["machine"]["stop_hours"] > 0)

    def test_config_diff_refuses_any_other_change(self):
        base = I.load_yaml(EXP / "config-train.yaml")
        fs1 = I.load_yaml(EXP / "config-train-fs1.yaml")
        for path, value in ((("train", "max_steps"), 2000), (("audio", "drop_rate"), 0.2), (("train", "seed"), 1),
                            (("m0", "conditions"), ["intact"]), (("new_key",), 1)):
            c = copy.deepcopy(fs1)
            d = c
            for k in path[:-1]:
                d = d[k]
            d[path[-1]] = value
            rep = I.config_diff(c, base)
            self.assertFalse(rep["passed"], path)
            self.assertEqual(rep["not_allowed"], [".".join(path)])
        c = copy.deepcopy(fs1)
        del c["run_name"]
        self.assertFalse(I.config_diff(c, base)["passed"])
        c = copy.deepcopy(fs1)
        c["machine"]["stop_hours"] = 26
        self.assertTrue(I.config_diff(c, base)["passed"])

    def test_guard_need_counts_every_part(self):
        tc = {"schedule": {"reserve_min": 30, "budgets_min": {"m0": 120}}}
        gc = {"schedule": {"reserve_min": 30, "budgets_min": {"losses": 180, "actions": 150}}}
        g = I.guard_need(tc, gc, 21.83, 2200, 15)
        self.assertEqual(set(g["parts_min"]), {"training", "m0", "targeted_data", "targeted_losses", "secondary"})
        self.assertAlmostEqual(g["need_min"], 2200 * 21.83 / 60 + 120 + 15 + 180 + 150)
        self.assertEqual(g["reserve_min"], 30)


class TestBeside(unittest.TestCase):
    def rows(self):
        from test_targeted import both
        rows, steps = both([-0.001] * 9, [0.0] * 3)
        beside = [{"episode": s["episode"], "step": s["step"], "set": s["set"]} for s in steps[:5] + steps[-2:]]
        return rows, steps, beside

    def test_beside_check(self):
        rows, steps, beside = self.rows()
        rep = I.beside_check(rows, beside)
        self.assertTrue(rep["passed"], rep)
        self.assertEqual(rep["n_samples"], {"control": 2, "decision": 5})
        rep = I.beside_check(rows, beside + [{"episode": "9999_849999_1", "step": 3, "set": "decision"}])
        self.assertFalse(rep["passed"])
        self.assertIn("not in M0's losses", rep["error"])
        with tempfile.TemporaryDirectory() as d:
            m0, bp = Path(d) / "m0.jsonl", Path(d) / "b.jsonl"
            m0.write_text("".join(json.dumps(r) + "\n" for r in rows))
            bp.write_text("".join(json.dumps(r) + "\n" for r in beside))
            self.assertEqual(I.main(["beside-check", "--m0-losses", str(m0), "--beside", str(bp)]), 0)
            bp.write_text("".join(json.dumps(r) + "\n" for r in beside + [{"episode": "9999_849999_1", "step": 3, "set": "decision"}]))
            self.assertEqual(I.main(["beside-check", "--m0-losses", str(m0), "--beside", str(bp)]), 3)

    def test_reading_labels_the_beside_as_train_fs1s(self):
        import targeted_read as T
        rows, steps, beside = self.rows()
        note = "train-fs1's own M0 samples, test"
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for name, rr in (("l.jsonl", rows), ("s.jsonl", steps), ("b.jsonl", beside)):
                (d / name).write_text("".join(json.dumps(r) + "\n" for r in rr))
            base = ["--losses", str(d / "l.jsonl"), "--steps", str(d / "s.jsonl"), "--config", str(EXP / "config-targeted.yaml"),
                    "--m0-losses", str(d / "l.jsonl"), "--m0-beside", str(d / "b.jsonl")]
            self.assertEqual(T.main(base + ["--m0-note", note, "--out", str(d / "r.json"), "--summary", str(d / "s1.json")]), 0)
            s = json.loads((d / "s1.json").read_text())
            self.assertEqual({v["note"] for v in s["m0_beside"].values()}, {note})
            self.assertEqual(T.main(base + ["--out", str(d / "r2.json"), "--summary", str(d / "s2.json")]), 0)
            s2 = json.loads((d / "s2.json").read_text())
            self.assertTrue(all("train-v1" in v["note"] for v in s2["m0_beside"].values()))
            with self.assertRaises(SystemExit):
                T.main(["--losses", str(d / "l.jsonl"), "--steps", str(d / "s.jsonl"), "--config",
                        str(EXP / "config-targeted.yaml"), "--m0-note", note, "--out", str(d / "r3.json")])


class TestCommitted(unittest.TestCase):
    def test_targeted_config_is_targeted_v1s(self):
        vars_text = (F / "vars.sh").read_text()
        m = re.search(r"(?m)^TCFG_SHA=([0-9a-f]{64})$", vars_text)
        self.assertIsNotNone(m)
        self.assertEqual(sha256(EXP / "config-targeted.yaml"), m.group(1))

    def test_base_config_is_train_v1s(self):
        t = I.load_yaml(EXP / "config-targeted.yaml")
        self.assertEqual(sha256(EXP / "config-train.yaml"), t["train_config_sha256"])
        self.assertEqual(t["train_config_sha256"], "9173522d5a84773d7be8fdf3048d807ac41d37982a72197c70cf3f3763367a02")

    def test_pending_stop_refuses_every_value(self):
        import stopa_common as C
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                C.load_config(fs1_cfg(Path(d), hours="pending"))

    @unittest.skipUnless(TRAIN_V1_CONF.exists(), "train-v1's saved conf.yaml is in the main checkout only")
    def test_train_v1_saved_conf(self):
        line = [l for l in (EXP / "results/train-v1/manifest.sha256").read_text().splitlines()
                if l.endswith("  runs/train/experiment_cfg/conf.yaml")]
        self.assertEqual(len(line), 1)
        self.assertEqual(sha256(TRAIN_V1_CONF), line[0].split()[0])
        tree = I.load_yaml(TRAIN_V1_CONF)
        rep = I.check_tree(tree, SENT)
        self.assertFalse(rep["passed"])
        self.assertEqual(rep["n_found"], 4)
        self.assertEqual([r["is_transform"] for r in rep["nodes"]], [True] * 4)
        for path in I.EXPECTED_PATHS:
            n = I.node_at(tree, path)
            n["always_use_default_instruction"] = True
            n["default_instruction"] = SENT
        self.assertTrue(I.check_tree(tree, SENT)["passed"])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "conf.yaml"
            import yaml
            p.write_text(yaml.safe_dump(tree))
            self.assertEqual(I.main(["saved", "--conf", str(p), "--config", str(EXP / "config-train-fs1.yaml")]), 0)
            self.assertEqual(I.main(["saved", "--conf", str(TRAIN_V1_CONF),
                                     "--config", str(EXP / "config-train-fs1.yaml")]), 2)


class TestQuoting(unittest.TestCase):
    def test_tokens_survive_the_launchers_printf_q_and_the_dry_run_parser(self):
        import stopa_common as C
        import stopa_measure as SM
        C.add_path(C.CHECK2_SRC)
        import check2_keycheck as KC
        script = ('printf "Command:"; printf " %q" python3 -m torch.distributed.run /w/gammanav/vln/experiment/experiment.py '
                  '"pretrained_model_path=checkpoints/x" "interiorgs_data_root=data/d" "$@"; printf "\\n"')
        r = subprocess.run(["bash", "-c", script, "x"] + WANT, stdout=subprocess.PIPE, check=True)
        ov = KC.overrides_from_dry_run(r.stdout.decode())
        self.assertEqual(ov[-2:], WANT)
        self.assertEqual(SM.replace_overrides(ov, ["interiorgs_data_root=data/e"])[-3:], WANT + ["interiorgs_data_root=data/e"])
        self.assertTrue(I.overrides_present(ov, SENT)["passed"])

    def test_launch_env_reads_the_file_in_bash_3(self):
        stub = ('set -euo pipefail; val() { echo 1; }; caps() { :; }; CFG=c STORE=s X=x DATA_NAME=d; '
                'source "$1" || { echo RC1; exit 0; }; echo "N=${#HYDRA_EXTRA[@]}"; '
                'for a in ${HYDRA_EXTRA[@]+"${HYDRA_EXTRA[@]}"}; do echo "A=$a"; done')
        run = lambda env: subprocess.run(["/bin/bash", "-c", stub, "x", str(TB / "launch_env.sh")],
                                         env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout.decode()
        base = {k: v for k, v in os.environ.items() if k != "WNM_OVERRIDES_FILE"}
        self.assertIn("N=0", run(base))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ov.txt"
            p.write_text("\n".join(WANT) + "\n")
            out = run(dict(base, WNM_OVERRIDES_FILE=str(p)))
            self.assertIn("N=2", out)
            self.assertEqual([l[2:] for l in out.splitlines() if l.startswith("A=")], WANT)
            self.assertIn("RC1", run(dict(base, WNM_OVERRIDES_FILE=str(Path(d) / "missing.txt"))))
            (Path(d) / "empty.txt").write_text("")
            self.assertIn("RC1", run(dict(base, WNM_OVERRIDES_FILE=str(Path(d) / "empty.txt"))))


def fs1_cfg(root: Path, hours: str = "25", edit=None) -> Path:
    d = root / "cfg"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "config-train-fs1.yaml"
    text = (EXP / "config-train-fs1.yaml").read_text()
    text = re.sub(r"(?m)^(  stop_hours: ).*$", lambda m: m.group(1) + hours, text, count=1)
    if edit:
        text = edit(text)
    p.write_text(text, encoding="utf-8")
    return p


def dry_walk(root: Path, cfg: Path, run_name: str = "train-fs1", start=None) -> tuple:
    tr = root / "tr"
    tr.mkdir(parents=True, exist_ok=True)
    (tr / "dry_environ").write_bytes(b"CONTAINER_ID=123\0CONTAINER_API_KEY=not-a-key\0")
    (tr / "dry_hft").write_text("not-a-token")
    (tr / "UPLOAD_DONE").write_text("")
    env = dict(os.environ, TRAIN_DRY="1", TRAIN_DRY_ROOT=str(root), TRAIN_DRY_PY=sys.executable, TRAIN_DRY_CFG=str(cfg))
    for k in ("TARGETED_DRY_CFG", "WNM_OVERRIDES_FILE", "TRAIN_CFG_NAME"):
        env.pop(k, None)
    run = lambda args: subprocess.run(["bash"] + [str(x) for x in args], env=env, stdin=subprocess.DEVNULL,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
    t = run([TB / "timer.sh", run_name, int(time.time()), "25", 2700])
    m = run([F / "main.sh"] + ([start] if start else []))
    dl = tr / "dry.log"
    lines = [l.split("\t") for l in dl.read_text().splitlines() if l.startswith("DRY\t")] if dl.exists() else []
    return t.returncode, m.returncode, tr / "out" / run_name, t.stdout.decode() + m.stdout.decode(), lines


MARKERS = ["SETUP_ENVS_DONE", "SETUP_DONE", "FS1_CHECK_DONE", "DATA_DONE", "RECHECK_DONE", "INSTR_PRE_PASSED",
           "GUARD_PASSED", "TRAIN_DONE", "INSTR_POST_PASSED", "M0_DONE", "ASIDE_DONE", "LOSSES_DONE", "ACTIONS_DONE",
           "WORK_DONE"]


class TestWalk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.cfg = fs1_cfg(cls.root)
        cls.t_rc, cls.m_rc, cls.out, cls.text, cls.lines = dry_walk(cls.root, cls.cfg)
        cls.flat = [" ".join(f[3:]) for f in cls.lines]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def first(self, pat, after=-1):
        for i, l in enumerate(self.flat):
            if i > after and pat in l:
                return i
        self.fail(f"not logged: {pat}")

    def test_bash_n(self):
        files = sorted(F.glob("*.sh"))
        self.assertEqual([f.name for f in files], ["aside.sh", "finish.sh", "fs1_check.sh", "guard.sh", "instr_post.sh",
                                                   "instr_pre.sh", "main.sh", "tactions.sh", "tlosses.sh", "vars.sh"])
        for f in files + sorted(TB.glob("*.sh")) + sorted(TGB.glob("*.sh")):
            r = subprocess.run(["bash", "-n", str(f)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(r.returncode, 0, f"{f.name}: {r.stdout.decode()}")

    def test_no_comments_in_new_code(self):
        for f in sorted(F.glob("*")):
            if f.suffix not in (".sh", ".py"):
                continue
            for n, l in enumerate(f.read_text().splitlines(), 1):
                if n == 1 and l.startswith("#!"):
                    continue
                self.assertFalse(l.lstrip().startswith("#"), f"{f.name}:{n}")
                self.assertNotIn('"""', l, f"{f.name}:{n}")

    def test_walk_markers(self):
        self.assertEqual((self.t_rc, self.m_rc), (0, 0), self.text[-3000:])
        for m in MARKERS:
            self.assertTrue((self.out / m).exists(), m)
        self.assertEqual(sorted(p.name for p in self.out.glob("*_FAILED")), [])
        self.assertFalse((self.out / "ACTIONS_SKIPPED").exists())
        self.assertFalse((self.root / "tr" / "dry_hft").exists(), "setup drops the token")

    def test_overrides_file(self):
        self.assertEqual((self.root / "tr" / "fs1_overrides.txt").read_text().splitlines(), WANT)
        self.assertEqual(json.loads((self.out / "config_diff.json").read_text())["passed"], True)

    def test_step_order(self):
        steps = (self.out / "steps.log").read_text()
        order = ["timer 2 hard stop", "timer 2a", "timer 2b", "timer timer armed", "main block setup",
                 "setup 4a environments done", "main block setup_check", "setup_check 4b the resolved split: train.split h20",
                 "setup_check setup done", "main block fs1_check", "fs1_check 4e train-fs1 on record: run train-fs1",
                 "fs1_check 4e config-train-fs1.yaml differs", "fs1_check 4e the two Hydra overrides given to the trainer",
                 "fs1_check fs1 check done", "main block data", "data 5 the id count", "data data done",
                 "main block recheck", "recheck 6a", "6b zero-init PASSED", "6c fit PASSED", "recheck 6d", "6e overfit PASSED",
                 "re-checks done", "main block instr_pre", "instr_pre check (i). RULE", "check (i) PASSED",
                 "main block guard", "guard guard. RULE", "guard guard passed", "main block train", "train 7 guard",
                 "train 7 training", "training done", "main block instr_post", "instr_post check (ii). RULE",
                 "instr_post check (iii). RULE", "checks (ii) and (iii) PASSED", "main block m0", "m0 8 M0:",
                 "m0 8 M0 read-out", "M0 done", "main block aside", "aside aside:", "aside aside done", "main block tdata",
                 "data 5 the held-out ids: 85", "data 5a", "data 5d", "data data done", "main block tlosses",
                 "tlosses 6 guard", "tlosses 6a", "tlosses 6b", "tlosses check (iv). RULE", "tlosses 6c",
                 "tlosses 6d reading. RULE", "losses done", "main block tactions", "tactions 7 secondary",
                 "tactions 7 reading. RULE", "actions done", "main block finish", "work done", "main chain done"]
        pos, at = [], -1
        for s in order:
            at = steps.find(s, at + 1)
            pos.append(at)
            self.assertNotEqual(at, -1, f"{s} (in order)")
        self.assertIn("model_specific_transform.default_instruction='Go to the sound.'", steps)
        self.assertIn("default_instruction 'Go to the sound.' on all four WNM3DTransform nodes", steps)

    def test_command_order(self):
        o = str(self.out)
        seq = ["vastcli/bin/vastai show instance", "nohup bash", "instruction.py config-diff", "instruction.py overrides",
               "ids-check", "export_poses.py", "keys-check", "DRY_RUN=true", "stopa_measure.py zeroinit",
               f"OUTPUT_DIR={o}/runs/fit12", f"OUTPUT_DIR={o}/runs/timed", f"OUTPUT_DIR={o}/runs/overfit",
               f"instruction.py composed --wnm3d-root", f"instruction.py saved --conf {o}/runs/fit12/",
               f"instruction.py saved --conf {o}/runs/overfit/", "instruction.py guard",
               f"OUTPUT_DIR={o}/runs/train ", f"instruction.py saved --conf {o}/runs/train/experiment_cfg/conf.yaml",
               "unittest test_train_fs1.TestMachineInstruction", f"--weights {o}/runs/train/model.safetensors --episodes",
               "train_m0.py", f"instruction.py summary --summary {o}/m0/losses_summary.json", "mv ",
               "export_poses.py", "preflight", f"OUTPUT_DIR={o}/runs/dryrun-targeted",
               f"--dry-run-log {o}/dryrun-targeted.log --config", "stopa_measure.py losses",
               f"instruction.py summary --summary {o}/targeted/losses_summary.json", "targeted_read.py",
               "stopa_measure.py actions", f"instruction.py summary --summary {o}/actions/actions_summary.json",
               "--actions", "make_manifest.py " + o]
        idx, at = [], -1
        for s in seq:
            at = self.first(s, at)
            idx.append(at)
        self.assertEqual(idx, sorted(idx))

    def test_overrides_on_every_launch(self):
        launches = [f for f in self.lines if f[3] == "env" and "scripts/train/wnm_3d_stage2.sh" in f]
        outs = sorted(next(a for a in f if a.startswith("OUTPUT_DIR=")).rsplit("/", 1)[1] for f in launches)
        self.assertEqual(outs, ["dryrun", "dryrun-targeted", "fit12", "overfit", "timed", "train"])
        for f in launches:
            i = f.index("scripts/train/wnm_3d_stage2.sh")
            self.assertEqual(f[i + 1:], WANT, f)

    def test_measure_lines(self):
        o = str(self.out)
        cfg = str(self.cfg)
        m0 = self.flat[self.first(f"--weights {o}/runs/train/model.safetensors --episodes")]
        for s in (f"--config {cfg} ", f"--dry-run-log {o}/dryrun.log ", "--pick even", "--per-episode 4",
                  "--conditions intact,swapped,off,feats_zeroed,t1_zeroed", "train-split-v2-h20/heldout_ids.txt"):
            self.assertIn(s, m0 + " ")
        lo = self.flat[self.first("stopa_measure.py losses", self.first("dryrun-targeted"))]
        for s in (f"--config {cfg} ", f"--dry-run-log {o}/dryrun-targeted.log ", f"--weights {o}/runs/train/model.safetensors ",
                  "--pick listed", "targeted-sets-v1/steps.jsonl", "--index-mode eval", "--listed-transforms train",
                  f"--metadata {o}/runs/train/experiment_cfg/metadata.json ",
                  "--conditions intact,swapped,off,feats_zeroed,t1_zeroed", f"--out {o}/targeted"):
            self.assertIn(s, lo + " ")
        ac = self.flat[self.first("stopa_measure.py actions")]
        for s in (f"--weights {o}/runs/train/model.safetensors ", "--set decision", "--conditions intact,swapped",
                  f"--action-normalization {o}/runs/train/action_normalization.json ", f"--dry-run-log {o}/dryrun-targeted.log "):
            self.assertIn(s, ac + " ")
        reads = [f for f in self.lines if f[3] == "python" and len(f) > 4 and f[4] == "targeted_read.py"]
        self.assertEqual([f[1] for f in reads], ["tlosses", "tactions"])
        for f in reads:
            l = " ".join(f[3:])
            self.assertIn("--config " + str(EXP / "config-targeted.yaml"), l)
            self.assertIn(f"--m0-losses {o}/m0/losses.jsonl ", l)
            self.assertNotIn("train-v1/m0/losses.jsonl", l)
            self.assertIn("targeted-sets-v1/m0_beside.jsonl", l)
            note = f[f.index("--m0-note") + 1]
            self.assertTrue(note.startswith("train-fs1's own M0 samples"), note)
            self.assertIn("env/m0-losses.sha256", note)
        sha_take = self.first(f"sha256sum {o}/m0/losses.jsonl")
        self.assertLess(self.first("train_m0.py"), sha_take)
        self.assertLess(sha_take, self.first("instruction.py beside-check"))
        for blk in ("tlosses", "tactions"):
            chk = [i for i, f in enumerate(self.lines) if f[1] == blk and f[3] == "sha256sum" and f"{o}/env/m0-losses.sha256" in f]
            rd = [i for i, f in enumerate(self.lines) if f[1] == blk and len(f) > 4 and f[4] == "targeted_read.py"]
            self.assertEqual(len(chk), 1, blk)
            self.assertLess(chk[0], rd[0], blk)
        self.assertTrue((self.out / "M0_BESIDE_OK").exists())
        g = self.flat[self.first("instruction.py guard")]
        for s in (f"--config {cfg} ", "--targeted-config " + str(EXP / "config-targeted.yaml"), "--plus-steps 2200",
                  "--tdata-min 15", f"--fits {o}/fits.json", "--run timed"):
            self.assertIn(s, g + " ")
        comp = [l for l in self.flat if "instruction.py composed" in l]
        self.assertEqual(len(comp), 2)
        self.assertIn(f"--dry-run-log {o}/dryrun.log ", comp[0] + " ")
        self.assertIn(f"--dry-run-log {o}/dryrun-targeted.log ", comp[1] + " ")
        ex = self.flat[self.first("export_poses.py", self.first("mv "))]
        self.assertIn("--n 85 ", ex + " ")
        mv = [l for l in self.flat if l.startswith("mv ")]
        self.assertEqual(len(mv), 4)
        self.assertTrue(mv[0].endswith("/tr/export-train"))
        self.assertTrue(mv[1].endswith("/data/interiorgs_lerobot_train-train"))

    def test_every_python_line_parses(self):
        from test_train_blocks import parse_with_real_parser
        checked, skipped = set(), set()
        for f in self.lines:
            cmd, args, cwd = f[3], f[4:], Path(f[2])
            if cmd not in ("python", "python3") or not args:
                continue
            if args[:2] == ["-m", "unittest"]:
                for mod in args[2:]:
                    self.assertTrue((HERE / (mod.split(".")[0] + ".py")).exists(), mod)
                continue
            if args[0] in ("-m", "-c"):
                continue
            script = Path(args[0]) if Path(args[0]).is_absolute() else cwd / args[0]
            if script.name == "convert_interiorgs_to_lerobot.py":
                skipped.add(script.name)
                continue
            self.assertTrue(script.exists(), script)
            parse_with_real_parser(script, args[1:])
            checked.add(script.name)
        self.assertEqual(checked, {"stopa_measure.py", "stopa_diag.py", "stopa_diag_followup.py", "train_m0.py",
                                   "export_poses.py", "make_manifest.py", "instruction.py", "targeted_read.py"})
        self.assertEqual(skipped, {"convert_interiorgs_to_lerobot.py"})

    def test_machine_test_is_called_with_its_inputs(self):
        u = next(f for f in self.lines if f[3] == "python" and f[4:6] == ["-m", "unittest"]
                 and "test_train_fs1.TestMachineInstruction" in f)
        self.assertEqual(u[1], "instr_post")


class TestRefusals(unittest.TestCase):
    def walk(self, **kw):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        root = Path(d.name)
        run_name = kw.pop("run_name", "train-fs1")
        start = kw.pop("start", None)
        return root, dry_walk(root, fs1_cfg(root, **kw), run_name=run_name, start=start)

    def assert_stopped_before_data(self, res, marker="SETUP_FAILED"):
        t_rc, m_rc, out, text, lines = res
        self.assertEqual(m_rc, 1, text[-2000:])
        self.assertTrue((out / marker).exists(), text[-2000:])
        self.assertFalse((out / "DATA_DONE").exists())
        self.assertFalse(any(f[3] == "env" and "scripts/train/wnm_3d_stage2.sh" in f for f in lines))

    def test_pending_stop_refuses(self):
        root, res = self.walk(hours="pending")
        self.assert_stopped_before_data(res)
        self.assertFalse((res[2] / "SETUP_DONE").exists())

    def test_config_without_the_instruction_refuses(self):
        root, res = self.walk(edit=lambda t: re.sub(r"(?m)^  always_use_default_instruction: true$",
                                                     "  always_use_default_instruction: false", t))
        self.assert_stopped_before_data(res)
        self.assertTrue((res[2] / "SETUP_DONE").exists())
        self.assertFalse((res[2] / "FS1_CHECK_DONE").exists())

    def test_another_changed_key_refuses(self):
        root, res = self.walk(edit=lambda t: t.replace("  max_steps: 2200 ", "  max_steps: 2000 ", 1))
        self.assert_stopped_before_data(res)
        self.assertIn('"not_allowed": ["train.max_steps"]', (res[2] / "steps.log").read_text())

    def test_run_name_mismatch_refuses(self):
        root, res = self.walk(run_name="train-v2")
        self.assert_stopped_before_data(res)
        self.assertIn("is not this machine's run train-v2", (res[2] / "steps.log").read_text())

    def test_start_block(self):
        root, res = self.walk(start="nosuch")
        self.assertEqual(res[1], 2)
        self.assertIn("unknown start block", res[3])
        root, res = self.walk(start="tlosses")
        self.assertEqual(res[1], 1, res[3][-2000:])
        self.assertTrue((res[2] / "RUN_FAILED").exists())
        self.assertFalse((res[2] / "LOSSES_DONE").exists())
        self.assertIn("missing or empty", (res[2] / "dryrun-targeted.log").read_text())
        self.assertFalse(any("stopa_measure.py losses" in " ".join(f) for f in res[4]))
        root, res = self.walk(start="fs1_check")
        self.assertEqual(res[1], 0, res[3][-2000:])
        steps = (res[2] / "steps.log").read_text()
        self.assertNotIn("main block setup\n", steps.replace("main block setup_check", ""))
        self.assertIn("main block fs1_check", steps)


class TestGuardCommand(unittest.TestCase):
    def test_guard_refuses_where_the_training_guard_alone_would_run(self):
        import stopa_measure as SM
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = fs1_cfg(root)
            fits = root / "fits.json"
            fits.write_text(json.dumps({"runs": [{"run": "timed", "result": "FITS", "timed_median_s": 21.83}]}))
            narrow = 2200 * 21.83 / 60 + 120 + 30
            wide = narrow + 15 + 180 + 150
            argv = ["guard", "--config", str(cfg), "--targeted-config", str(EXP / "config-targeted.yaml"), "--fits",
                    str(fits), "--run", "timed", "--plus-steps", "2200", "--tdata-min", "15", "--stop-at"]
            stop = time.time() + (narrow + 20) * 60
            self.assertEqual(SM.main(["budget", "--config", str(cfg), "--step", "m0", "--plus-steps", "2200",
                                      "--fits", str(fits), "--run", "timed", "--stop-at", str(stop)]), 0)
            self.assertEqual(I.main(argv + [str(stop)]), 1)
            self.assertEqual(I.main(argv + [str(time.time() + (wide + 5) * 60)]), 0)
            self.assertEqual(I.main(argv + [str(time.time() + (wide - 5) * 60)]), 1)


@unittest.skipUnless(os.environ.get("FS1_SAVED_CONF"), "machine only: the saved conf.yaml and the release's code")
class TestMachineInstruction(unittest.TestCase):
    def test_saved_transform_gives_the_sentence(self):
        env = os.environ
        sentence = I.expected_instruction(I.load_yaml(env["FS1_CONFIG"]))
        rep = I.machine_check(env["FS1_SAVED_CONF"], env["FS1_WNM3D_ROOT"], env["FS1_DATA_ROOT"], env["FS1_HELDOUT"],
                              sentence)
        I.write_report(env.get("FS1_REPORT"), rep)
        self.assertTrue(rep["saved"]["passed"], rep["saved"])
        self.assertNotEqual(rep["own_instruction"].strip(), sentence)
        self.assertEqual(len(rep["transforms"]), len(I.EXPECTED_PATHS))
        for r in rep["transforms"]:
            self.assertEqual(r["train"], sentence, r)
            self.assertEqual(r["eval"], sentence, r)
            self.assertEqual(r["control_eval"], rep["own_instruction"], r)
        self.assertTrue(rep["passed"])


if __name__ == "__main__":
    unittest.main()

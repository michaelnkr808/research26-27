from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "trainfs1_blocks"))
import instruction as I
import stopa_common as C
import stopa_patch as P

C.add_path(C.CHECK2_SRC)
STEP_S = 21.5
MODEL = {"zeroinit", "losses", "adapter"}
ACTIONS = {"q01": [-0.4, -0.6, -0.9], "q99": [0.6, 0.6, 0.8]}
TRANSFORM = {"_target_": "made.up.WNM3DTransform", "always_use_default_instruction": False, "default_instruction": "Perform the default behavior."}


def scene() -> str:
    return os.environ.get("SIDE_DRY_SCENE", "")


def opt(argv: list, key: str, default=None):
    return argv[argv.index(key) + 1] if key in argv else default


def config_tree(overrides: list) -> dict:
    given = dict(o.split("=", 1) for o in overrides)
    node = dict(TRANSFORM)
    if given.get(f"{I.NODE}.{I.SWITCH}") == "true":
        node[I.SWITCH] = True
    node[I.SENTENCE] = given.get(f"{I.NODE}.{I.SENTENCE}", node[I.SENTENCE]).strip("'")
    lst = lambda: {"transforms": [{"_target_": f"made.up.T{i}"} for i in range(10)] + [dict(node)]}
    return {I.NODE: dict(node), "transform_interiorgs": lst(), "transforms": {"interiorgs": lst()},
            "train_dataset": {"all_transforms": {"interiorgs": lst()}, "dataset_kwargs": {"max_stats_episodes": int(given.get(I.dotted(I.LIMIT), 512))}}}


def launch(env: dict, overrides: list) -> int:
    if env.get("DRY_RUN") == "true":
        base = [f"pretrained_model_path={os.environ['PRETRAINED_MODEL_PATH']}", f"interiorgs_data_root={os.environ['INTERIORGS_DATA_ROOT']}"]
        print("Command: " + " ".join(shlex.quote(x) for x in ["python3", "/w/gammanav/vln/experiment/experiment.py", *base, *overrides]))
        return 0
    import yaml
    import check2_steplog as SL
    run = Path(env["OUTPUT_DIR"])
    run.mkdir(parents=True)
    print("[stopa] installed")
    if scene() == "training_fails" and run.name == "train":
        print("RuntimeError: made up")
        return 1
    cfg = C.load_config(os.environ["STOPA_CONFIG"])
    rows = C.converted_episodes(Path(os.environ["INTERIORGS_DATA_ROOT"]) / "meta")
    walks = C.checked_ids(cfg["sampling"]["half_ids_file"], cfg["sampling"]["half_ids_sha256"], "half ids")
    keys = [r["key"] for r in rows]
    limit = config_tree(overrides)["train_dataset"]["dataset_kwargs"]["max_stats_episodes"]
    halves = [sum(k in walks for k in keys), sum(k not in walks for k in keys)]
    C.write_json(run / "stopa_sampling.json", [{"mode": "half_and_half", "n_sampled_by_half": [0, halves[1]] if scene() == "routes_only" and run.name == "train" else halves}])
    C.write_json(run / "stopa_action_statistics.json", [{"limit": limit, "episodes_in_folder": len(rows), "episodes_used": min(limit, len(rows)), "action": ACTIONS}])
    C.write_json(run / "stopa_trainable.json", {"trainable_total": P.expected_trainable(cfg)["total"]})
    C.write_json(run / "config.json", {})
    C.write_json(run / "action_normalization.json", ACTIONS)
    (run / "experiment_cfg").mkdir()
    C.write_json(run / "experiment_cfg/metadata.json", {"interiorgs": {"statistics": {"action": {"nav_delta": ACTIONS}}}})
    kept = os.environ.get("DATALOADER_PERSISTENT_WORKERS", "true") == "true"
    (run / "experiment_cfg/conf.yaml").write_text(yaml.safe_dump({**config_tree(overrides), "per_device_train_batch_size": int(env["PER_DEVICE_BS"]),
                                                                  "training_args": {"dataloader_persistent_workers": kept}}), encoding="utf-8")
    (run / "model.safetensors").write_text(f"made up, {run.name}", encoding="utf-8")
    memory = {k: 1 for k in SL.MEMORY_FIELDS}
    events = [{"event": "train_begin", "time": 0.0, **memory}] + [{"event": "step_end", "global_step": k + 1, "time": STEP_S * (k + 1), **memory} for k in range(min(int(env["MAX_STEPS"]), 60))]
    (run / SL.STEPS_FILENAME).write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return 0


def losses(argv: list) -> int:
    import stopa_measure as SM
    import check2_keycheck as KC
    a = SM.build_parser().parse_args(argv)
    cfg, run = C.load_config(a.config), None if a.weights is None else Path(a.weights).parent
    if a.pick == "listed" and scene() == "gate_crashes":
        return 1
    train = C.train_heldout_ids(cfg)[0]
    whole = {k: len(train) for k in ("limit", "episodes_in_folder", "episodes_used")}
    SM.check_statistics(cfg, types.SimpleNamespace(datasets=[types.SimpleNamespace(_stopa_statistics=whole)]), a)
    if a.pick == "listed":
        have = {r["key"] for r in C.converted_episodes(Path(a.data_root) / "meta")}
        samples = [(r["episode"], int(r["step"]), {"set": r["set"]}) for r in C.read_jsonl(a.steps_file)]
        if {e for e, _, _ in samples} - have:
            raise SystemExit("a listed walk is not in the folder")
    else:
        samples = [(e, k, {}) for e in Path(a.episodes).read_text(encoding="utf-8").split() for k in range(a.per_episode)]
    sign = 1.0 if a.pick == "listed" and scene() == "gate_misses" else -1.0
    conds, rows = (a.conditions or "intact,swapped").split(","), []
    for i, (e, step, tag) in enumerate(samples):
        for c in conds:
            x = 1.0 + (sign * 0.01 * (1 + i % 3) if c == "intact" else 0.0)
            rows.append({"episode": e, "index": i, "step": step, **tag, "condition": c, "loss": x, "action_loss": x, "dynamics_loss": x})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "losses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    rep = {"overrides": KC.overrides_from_dry_run(Path(a.dry_run_log).read_text(encoding="utf-8")), "summary_action": SM.summarize_losses(rows)}
    if run:
        rep["weights"] = {"sha256": C.sha256_file(a.weights)}
        rep["listed"] = {"metadata": {"sha256": C.sha256_file(a.metadata)}}
    C.write_json(out / "losses_summary.json", rep)
    return 0 if not a.overfit_exit or SM.overfit_outcome(rep["summary_action"])["intact_below_exchanged"] else 6


def zeroinit(name: str, out: Path) -> int:
    same = {"losses": {k: {"abs_diff": 0.0, "rel_diff": 0.0} for k in ("loss", "action_loss", "dynamics_loss")},
            "action_block": {k: {"max_abs_diff": 0.0} for k in ("action_pred", "video_pred")}}
    C.write_json(out / name, {"zeroinit.json": {"live_audio": True, "live_lora": True}, "diag.json": {"bfloat16": {"audio_only_with_audio": same, "audio_only_no_audio_context": same}},
                              "diag_followup.json": {"c_lora_only_fp32": same}}[name])
    return 0


def composed(script: Path, argv: list) -> int:
    import check2_keycheck as KC
    import stopa_measure as SM

    def compose(root, log, extra=None):
        overrides = KC.overrides_from_dry_run(Path(log).read_text(encoding="utf-8"))
        return config_tree(overrides), overrides
    omega = types.SimpleNamespace(OmegaConf=types.SimpleNamespace(to_container=lambda tree, resolve: tree))
    main = I.main
    if script.name == "side_train.py":
        import side_train
        main = side_train.main
    with mock.patch.object(SM, "compose", compose), mock.patch.dict(sys.modules, {"omegaconf": omega}):
        return main(argv)


def python(argv: list) -> int:
    if argv[0] in ("-c", "-m"):
        return 0
    script, rest = Path(argv[0]), argv[1:]
    if script.name in ("stopa_diag.py", "stopa_diag_followup.py"):
        return zeroinit({"stopa_diag.py": "diag.json"}.get(script.name, "diag_followup.json"), Path(opt(rest, "--out")))
    if script.name == "stopa_measure.py" and rest[0] in MODEL:
        if rest[0] == "zeroinit":
            return zeroinit("zeroinit.json", Path(opt(rest, "--out")))
        return losses(rest) if rest[0] == "losses" else 0
    if rest and rest[0] == "composed":
        return composed(script, rest)
    return subprocess.run([sys.executable, str(script), *rest]).returncode


def sha256sum(argv: list) -> int:
    if "checkpoints" in " ".join([os.getcwd(), *argv]):
        return 0
    return subprocess.run(["shasum", "-a", "256", *argv]).returncode


def main(argv: list) -> int:
    if argv[0] == "python":
        return python(argv[1:])
    if argv[0] == "sha256sum":
        return sha256sum(argv[1:])
    if argv[0] == "env" and "scripts/train/wnm_3d_stage2.sh" in argv:
        k = argv.index("bash")
        return launch(dict(x.split("=", 1) for x in argv[1:k]), argv[k + 2:])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

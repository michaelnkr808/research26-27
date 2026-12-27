#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

TARGET_SUFFIX = ".WNM3DTransform"
NODE = "model_specific_transform"
SWITCH = "always_use_default_instruction"
SENTENCE = "default_instruction"
LANGUAGE_KEY = "annotation.language.language_instruction"
EXPECTED_PATHS = (
    ("model_specific_transform",),
    ("train_dataset", "all_transforms", "interiorgs", "transforms", 10),
    ("transform_interiorgs", "transforms", 10),
    ("transforms", "interiorgs", "transforms", 10),
)
LIMIT = ("train_dataset", "dataset_kwargs", "max_stats_episodes")
ALLOWED_DIFF = ("run_name", "instruction", "machine.stop_hours")
FORBIDDEN_CHARS = "'\"\\$`\n\r"


def load_yaml(path):
    import yaml
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def expected_instruction(cfg: dict) -> str:
    ins = cfg.get("instruction")
    if not isinstance(ins, dict):
        raise SystemExit("the config has no instruction section")
    if ins.get(SWITCH) is not True:
        raise SystemExit(f"instruction.{SWITCH} must be true, is {ins.get(SWITCH)!r}")
    s = ins.get(SENTENCE)
    if not isinstance(s, str) or not s.strip() or s != s.strip():
        raise SystemExit(f"instruction.{SENTENCE} must be a non-empty sentence without outer spaces, is {s!r}")
    bad = sorted({c for c in s if c in FORBIDDEN_CHARS})
    if bad:
        raise SystemExit(f"instruction.{SENTENCE} holds characters the override cannot carry: {bad!r}")
    return s


def override_lines(sentence: str) -> list:
    return [f"{NODE}.{SWITCH}=true", f"{NODE}.{SENTENCE}='{sentence}'"]


def statistics_lines(cfg: dict) -> list:
    st = cfg.get("action_statistics")
    return [f"{dotted(LIMIT)}={st['max_episodes']}"] if st else []


def config_overrides(cfg: dict) -> list:
    return override_lines(expected_instruction(cfg)) + statistics_lines(cfg)


def find_transforms(tree, path=()) -> list:
    out = []
    if isinstance(tree, dict):
        if str(tree.get("_target_", "")).endswith(TARGET_SUFFIX):
            out.append((path, tree))
        for k, v in tree.items():
            out.extend(find_transforms(v, path + (k,)))
    elif isinstance(tree, list):
        for i, v in enumerate(tree):
            out.extend(find_transforms(v, path + (i,)))
    return out


def node_at(tree, path):
    for k in path:
        if isinstance(tree, dict) and k in tree:
            tree = tree[k]
        elif isinstance(tree, list) and isinstance(k, int) and 0 <= k < len(tree):
            tree = tree[k]
        else:
            return None
    return tree


def dotted(path) -> str:
    return ".".join(str(k) for k in path)


def check_tree(tree: dict, sentence: str) -> dict:
    found = [p for p, _ in find_transforms(tree)]
    nodes = []
    for path in EXPECTED_PATHS:
        n = node_at(tree, path)
        is_t = isinstance(n, dict) and str(n.get("_target_", "")).endswith(TARGET_SUFFIX)
        sw = n.get(SWITCH) if isinstance(n, dict) else None
        se = n.get(SENTENCE) if isinstance(n, dict) else None
        nodes.append({"path": dotted(path), "is_transform": is_t, SWITCH: sw, SENTENCE: se,
                      "ok": bool(is_t and sw is True and se == sentence)})
    unexpected = [dotted(p) for p in found if p not in EXPECTED_PATHS]
    passed = all(r["ok"] for r in nodes) and not unexpected and len(found) == len(EXPECTED_PATHS)
    return {"passed": passed, "sentence": sentence, "n_found": len(found), "unexpected_paths": unexpected,
            "nodes": nodes}


def leaves(d, prefix="") -> dict:
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict) and v:
                out.update(leaves(v, key))
            else:
                out[key] = v
    return out


def allowed(key: str) -> bool:
    return any(key == a or key.startswith(a + ".") for a in ALLOWED_DIFF)


def config_diff(cfg: dict, base: dict) -> dict:
    a, b = leaves(cfg), leaves(base)
    changed = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))
    bad = [k for k in changed if not allowed(k)]
    sentence = expected_instruction(cfg)
    rn = cfg.get("run_name")
    problems = list(bad)
    if not isinstance(rn, str) or not rn or "/" in rn:
        problems.append("run_name")
    return {"passed": not problems, "changed": changed, "not_allowed": bad, "run_name": rn, "sentence": sentence,
            "allowed": list(ALLOWED_DIFF)}


def overrides_present(overrides: list, sentence: str, more: list = ()) -> dict:
    want = override_lines(sentence) + list(more)
    missing = [w for w in want if w not in list(overrides)]
    return {"passed": not missing, "wanted": want, "missing": missing}


def write_report(path, rep: dict) -> None:
    if path:
        Path(path).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def verdict(name: str, rep: dict) -> int:
    print(f"[{name}] {'PASSED' if rep['passed'] else 'REFUSED'}: " + json.dumps(rep, sort_keys=True))
    return 0 if rep["passed"] else 2


def guard_need(train_cfg: dict, targeted_cfg: dict, median_s: float, steps: int, tdata_min: float) -> dict:
    tb = targeted_cfg["schedule"]["budgets_min"]
    parts = {"training": steps * median_s / 60.0, "m0": float(train_cfg["schedule"]["budgets_min"]["m0"]),
             "targeted_data": float(tdata_min), "targeted_losses": float(tb["losses"]),
             "secondary": float(tb["actions"])}
    reserve = max(float(train_cfg["schedule"]["reserve_min"]), float(targeted_cfg["schedule"]["reserve_min"]))
    return {"parts_min": parts, "need_min": sum(parts.values()), "reserve_min": reserve}


def heldout_sample(data_root, heldout_ids, sentence: str) -> tuple:
    import stopa_common as C
    ids = [x for x in Path(heldout_ids).read_text(encoding="utf-8").split() if x]
    rows = {r["key"]: r for r in C.converted_episodes(Path(data_root) / "meta")}
    for i in ids:
        r = rows.get(i)
        tasks = (r or {}).get("tasks") or []
        if tasks and isinstance(tasks[0], str) and tasks[0].strip() and tasks[0].strip() != sentence:
            return i, tasks[0]
    raise RuntimeError("no held-out episode with its own instruction in the converted dataset")


def language_seen(transform, instruction: str, mode: str) -> str:
    import numpy as np
    getattr(transform, mode)()
    data = {"video": np.zeros((1, 1, 2, 2, 3), dtype=np.uint8), LANGUAGE_KEY: np.array([instruction])}
    transform.check_keys_and_batch_size(data)
    return transform._prepare_language(data)


def machine_check(saved_conf, wnm3d_root, data_root, heldout_ids, sentence: str) -> dict:
    if str(wnm3d_root) not in sys.path:
        sys.path.insert(0, str(wnm3d_root))
    from hydra.utils import instantiate
    tree = load_yaml(saved_conf)
    rep = {"saved": check_tree(tree, sentence)}
    ep, own = heldout_sample(data_root, heldout_ids, sentence)
    rep["episode"], rep["own_instruction"] = ep, own
    rows = []
    for path, node in find_transforms(tree):
        t = instantiate(dict(node))
        off = instantiate(dict(node, **{SWITCH: False}))
        rows.append({"path": dotted(path), "train": language_seen(t, own, "train"),
                     "eval": language_seen(t, own, "eval"), "control_eval": language_seen(off, own, "eval")})
    rep["transforms"] = rows
    rep["passed"] = bool(rep["saved"]["passed"] and len(rows) == len(EXPECTED_PATHS)
                         and all(r["train"] == sentence and r["eval"] == sentence and r["control_eval"] == own
                                 for r in rows))
    return rep


def beside_check(m0_rows, beside_rows) -> dict:
    import targeted_read as T
    try:
        out = T.m0_beside(m0_rows, beside_rows)
    except ValueError as exc:
        return {"passed": False, "error": str(exc)}
    return {"passed": True, "n_samples": {k: v["n_samples"] for k, v in out.items()}}


def cmd_beside_check(a) -> int:
    import train_m0 as M
    rep = beside_check(M.load_rows(a.m0_losses), M.load_rows(a.beside))
    rep["m0_losses"] = str(a.m0_losses)
    print(f"[beside-check] {'PASSED' if rep['passed'] else 'MISSING'}: " + json.dumps(rep, sort_keys=True))
    return 0 if rep["passed"] else 3


def cmd_sentence(a) -> int:
    print(expected_instruction(load_yaml(a.config)))
    return 0


def cmd_own_instruction(a) -> int:
    heldout_sample(a.data_root, a.ids, expected_instruction(load_yaml(a.config)))
    print("[own instruction] a held-out episode has its own instruction, for the check after the training")
    return 0


def cmd_overrides(a) -> int:
    print("\n".join(config_overrides(load_yaml(a.config))))
    return 0


def cmd_config_diff(a) -> int:
    rep = config_diff(load_yaml(a.config), load_yaml(a.base))
    write_report(a.out, rep)
    return verdict("config-diff", rep)


def cmd_composed(a) -> int:
    import stopa_measure as SM
    from omegaconf import OmegaConf
    config = load_yaml(a.config)
    sentence = expected_instruction(config)
    cfg, overrides = SM.compose(a.wnm3d_root, a.dry_run_log)
    rep = check_tree(OmegaConf.to_container(cfg, resolve=True), sentence)
    rep["overrides"] = overrides_present(overrides, sentence, statistics_lines(config))
    rep["dry_run_log"] = str(a.dry_run_log)
    rep["passed"] = rep["passed"] and rep["overrides"]["passed"]
    write_report(a.out, rep)
    return verdict("composed", rep)


def cmd_saved(a) -> int:
    rep = check_tree(load_yaml(a.conf), expected_instruction(load_yaml(a.config)))
    rep["conf"] = str(a.conf)
    write_report(a.out, rep)
    return verdict("saved", rep)


def cmd_summary(a) -> int:
    s = json.loads(Path(a.summary).read_text(encoding="utf-8"))
    config = load_yaml(a.config)
    rep = overrides_present(s.get("overrides") or [], expected_instruction(config), statistics_lines(config))
    rep["summary"] = str(a.summary)
    return verdict("summary", rep)


def cmd_guard(a) -> int:
    import stopa_common as C
    import stopa_measure as SM
    tcfg, gcfg = C.load_config(a.config), C.load_config(a.targeted_config)
    med = SM.timed_median(json.loads(Path(a.fits).read_text(encoding="utf-8")), a.run)
    g = guard_need(tcfg, gcfg, med, int(a.plus_steps), float(a.tdata_min))
    ok, left = SM.enough_time(time.time(), a.stop_at, g["need_min"], g["reserve_min"])
    parts = ", ".join(f"{k} {v:.0f}" for k, v in g["parts_min"].items())
    print(f"{'RUN' if ok else 'SKIP'} train-fs1 to the end of the secondary: {left:.0f} min to the stop, needs "
          f"{g['need_min']:.0f} ({parts}; {a.plus_steps} steps at {med:.3f} s) + reserve {g['reserve_min']:.0f}")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="train-fs1: the fixed instruction (PLAN amendment 2026-12-12, F1 and F5)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sentence")
    s.add_argument("--config", required=True)
    o = sub.add_parser("overrides")
    o.add_argument("--config", required=True)
    n = sub.add_parser("own-instruction")
    n.add_argument("--config", required=True)
    n.add_argument("--data-root", required=True)
    n.add_argument("--ids", required=True)
    d = sub.add_parser("config-diff")
    d.add_argument("--config", required=True)
    d.add_argument("--base", required=True)
    d.add_argument("--out", default=None)
    c = sub.add_parser("composed")
    c.add_argument("--wnm3d-root", required=True)
    c.add_argument("--dry-run-log", required=True)
    c.add_argument("--config", required=True)
    c.add_argument("--out", default=None)
    v = sub.add_parser("saved")
    v.add_argument("--conf", required=True)
    v.add_argument("--config", required=True)
    v.add_argument("--out", default=None)
    m = sub.add_parser("summary")
    m.add_argument("--summary", required=True)
    m.add_argument("--config", required=True)
    b = sub.add_parser("beside-check")
    b.add_argument("--m0-losses", required=True)
    b.add_argument("--beside", required=True)
    g = sub.add_parser("guard")
    g.add_argument("--config", required=True)
    g.add_argument("--targeted-config", required=True)
    g.add_argument("--fits", required=True)
    g.add_argument("--run", required=True)
    g.add_argument("--plus-steps", type=int, required=True)
    g.add_argument("--tdata-min", type=float, required=True)
    g.add_argument("--stop-at", type=float, required=True)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return {"sentence": cmd_sentence, "overrides": cmd_overrides, "own-instruction": cmd_own_instruction, "config-diff": cmd_config_diff,
            "composed": cmd_composed, "saved": cmd_saved, "summary": cmd_summary, "guard": cmd_guard,
            "beside-check": cmd_beside_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

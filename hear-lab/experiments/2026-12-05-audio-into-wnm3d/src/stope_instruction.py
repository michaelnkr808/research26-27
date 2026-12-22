from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
if str(HERE / "trainfs1_blocks") not in sys.path:
    sys.path.insert(0, str(HERE / "trainfs1_blocks"))

import instruction as FI

POLICY_MODULE = "gammanav.vln.model.wnm_3d.inference_policy"
TRANSFORM_MODULE = "gammanav.vln.model.wnm_3d.transform.wnm_3d_cotrain"
POLICY_CLASS = "WNM3DInferencePolicy"
TRANSFORM_CLASS = "WNM3DTransform"
PROBE_SESSION = "stope-instruction-probe"
KEYS = (FI.SWITCH, FI.SENTENCE, "variants", "probe_instruction")
LOG_NAME = "stope_server_instructions.jsonl"
REPORT_NAME = "stope_server_instruction.json"
PROBE_LOG_NAME = "stope_server_probe.jsonl"
ALLOWED_DIFF = ("plan_confirmed", "server.stopa_config_sha256", "server.trained_weights", "instruction", "episodes.n",
                "episodes.candidates_first_n", "episodes.recheck_n", "episodes.candidates_file", "episodes.candidates_sha256", "rental.machine", "rental.disk_gb",
                "rental.quote_usd", "rental.stop_after_create_h", "rental.run_name",
                "upstream.files_sha256.WNM-3D/scripts/inference/wnm_3d_common.py")


def settings(cfg: dict, variant: str, known_variants) -> dict | None:
    ins = cfg.get("instruction")
    if ins is None:
        return None
    if not isinstance(ins, dict) or set(ins) != set(KEYS):
        raise RuntimeError(f"the instruction section must hold exactly {list(KEYS)}, holds {ins!r}")
    try:
        sentence = FI.expected_instruction(cfg)
    except SystemExit as exc:
        raise RuntimeError(str(exc)) from None
    vs = ins["variants"]
    if not isinstance(vs, list) or not vs or len(set(vs)) != len(vs) or any(v not in known_variants for v in vs):
        raise RuntimeError(f"instruction.variants must be a list of distinct variants of {list(known_variants)}, is {vs!r}")
    probe = ins["probe_instruction"]
    if not isinstance(probe, str) or not probe.strip() or probe != probe.strip() or probe == sentence:
        raise RuntimeError(f"instruction.probe_instruction must be a sentence other than {sentence!r}, is {probe!r}")
    if variant not in vs:
        return None
    return {"sentence": sentence, "probe_instruction": probe, "variant": variant}


def text_of(value):
    if value is None:
        return None
    import numpy as np
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return ""
        value = value.item() if value.size == 1 else value.reshape(-1)[0]
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return str(value)


def wnm3d_transforms(composed) -> list:
    return [t for t in (getattr(composed, "transforms", None) or []) if type(t).__name__ == TRANSFORM_CLASS]


def set_on_policy(policy, s: dict) -> dict:
    found = wnm3d_transforms(getattr(policy, "eval_transform", None))
    if len(found) != 1:
        raise RuntimeError(f"the policy's eval transform holds {len(found)} {TRANSFORM_CLASS}, expected 1")
    t = found[0]
    before = {FI.SWITCH: getattr(t, FI.SWITCH), FI.SENTENCE: getattr(t, FI.SENTENCE)}
    setattr(t, FI.SWITCH, True)
    setattr(t, FI.SENTENCE, s["sentence"])
    after = {FI.SWITCH: getattr(t, FI.SWITCH), FI.SENTENCE: getattr(t, FI.SENTENCE)}
    if after[FI.SWITCH] is not True or after[FI.SENTENCE] != s["sentence"]:
        raise RuntimeError(f"{TRANSFORM_CLASS} holds {after} after setting, wanted the sentence {s['sentence']!r}")
    return {"variant": s["variant"], "n_transforms": len(found), "before": before, "after": after,
            "training": bool(getattr(t, "training", True))}


class Watch:
    def __init__(self, s: dict, out_dir, session):
        self.s = s
        self.session = session
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = open(self.out / LOG_NAME, "a", encoding="utf-8", buffering=1)
        self.armed = False
        self.report = None
        self.n = 0

    def seen(self, transform, data, out) -> None:
        key = getattr(transform, "_language_key", None)
        incoming = text_of(data.get(key)) if key is not None and isinstance(data, dict) else None
        ok = out == self.s["sentence"]
        row = {"session_id": self.session(), "n": self.n, "incoming": incoming, "passed_on": out,
               "passed_on_is_sentence": ok, "time_unix": time.time()}
        self.log.write(json.dumps(row) + "\n")
        self.n += 1
        if not ok:
            raise RuntimeError(f"the transform passed on {out!r}, the evaluation config says {self.s['sentence']!r}")

    def close(self) -> None:
        self.log.close()


def wrap_transform(module, watch: Watch) -> None:
    cls = getattr(module, TRANSFORM_CLASS)
    orig = cls._prepare_language

    def _prepare_language(self, data):
        out = orig(self, data)
        watch.seen(self, data, out)
        return out

    cls._prepare_language = _prepare_language
    watch.armed = True


def wrap_policy(module, watch: Watch, say) -> None:
    cls = getattr(module, POLICY_CLASS)
    orig = cls.__init__

    def __init__(self, *a, **k):
        orig(self, *a, **k)
        if not watch.armed:
            raise RuntimeError(f"{TRANSFORM_MODULE} was not imported through the hook, so the text passed on is not logged")
        rep = set_on_policy(self, watch.s)
        watch.report = rep
        (watch.out / REPORT_NAME).write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        say(f"instruction set on the policy's {TRANSFORM_CLASS}: {rep['after']} (was {rep['before']})")

    cls.__init__ = __init__


def targets(watch: Watch, say) -> dict:
    return {POLICY_MODULE: lambda m: wrap_policy(m, watch, say), TRANSFORM_MODULE: lambda m: wrap_transform(m, watch)}


def read_rows(path) -> list:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def probe_verdict(rows: list, s: dict) -> dict:
    mine = [r for r in rows if r.get("session_id") == PROBE_SESSION]
    others = [r for r in rows if r.get("session_id") != PROBE_SESSION]
    ok = (len(mine) == 1 and not others and mine[0].get("incoming") == s["probe_instruction"]
          and mine[0].get("passed_on") == s["sentence"])
    return {"passed": bool(ok), "n_probe_rows": len(mine), "n_other_rows": len(others), "sentence": s["sentence"],
            "probe_instruction": s["probe_instruction"], "probe_rows": mine}


def config_diff(cfg: dict, base: dict) -> dict:
    a, b = FI.leaves(cfg), FI.leaves(base)
    changed = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))
    bad = [k for k in changed if not any(k == x or k.startswith(x + ".") for x in ALLOWED_DIFF)]
    return {"passed": not bad, "changed": changed, "not_allowed": bad, "allowed": list(ALLOWED_DIFF)}


def main(argv=None) -> int:
    import argparse
    import yaml
    ap = argparse.ArgumentParser(description="the evaluation config's instruction (PLAN amendment 2026-12-12, F1)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("config-diff")
    d.add_argument("--config", type=Path, required=True)
    d.add_argument("--base", type=Path, required=True)
    t = sub.add_parser("training-instruction")
    t.add_argument("--config", type=Path, required=True)
    t.add_argument("--train-config", type=Path, required=True)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    if a.cmd == "config-diff":
        rep = config_diff(cfg, yaml.safe_load(a.base.read_text(encoding="utf-8")))
    else:
        tr = yaml.safe_load(a.train_config.read_text(encoding="utf-8")).get("instruction") or {}
        mine = {k: (cfg.get("instruction") or {}).get(k) for k in (FI.SWITCH, FI.SENTENCE)}
        theirs = {k: tr.get(k) for k in (FI.SWITCH, FI.SENTENCE)}
        rep = {"passed": mine == theirs and FI.expected_instruction(cfg) == theirs[FI.SENTENCE], "evaluation": mine,
               "training": theirs}
    return FI.verdict(a.cmd, rep)


if __name__ == "__main__":
    sys.exit(main())

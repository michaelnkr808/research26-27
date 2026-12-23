#!/usr/bin/env python3
"""The three samplers of PLAN amendment 2026-12-23 (config-sampler-diag.yaml), given to the open-loop measure and to the
closed-loop server, and the check that a run really used one. Ours.

WNM-3D's action head reads its sampler from the environment when it is built (wan_flow_matching_action_tf.py 64 to 76 and
288 to 330 at 7fe2d5f: NUM_INFERENCE_STEPS, ENABLE_DIT_CACHE, ENABLE_CFG, CFG_SCALE) and prints one "WNM-3D full inference"
line per forward (1983 to 1996). The server sets the same variables from its flags (wnm_3d_server.py 736 to 744).

  sampler_arms.py step1-config --config D --arm S1 --base <Step 1's config.yaml> --out F
  sampler_arms.py check-log --config D --arm S1 --log F [--n N]        exit 0 if every line is the arm's, else 5
"""
from __future__ import annotations

import argparse
import collections
import re
import sys
from pathlib import Path

LINE = re.compile(r"WNM-3D full inference: video=.*? steps=(\d+)/(\d+) model_forwards=(\d+) model_forwards_per_rank=\d+ "
                  r"cfg=(\S+) dit_cache=(on|off) ")
ANY = "WNM-3D full inference: video="
SERVER_KEYS = ("num_inference_steps", "enable_dit_cache", "enable_cfg", "cfg_scale")
EXIT_FAIL = 5


def arm(cfg: dict, name: str) -> dict:
    if name not in cfg["samplers"]:
        raise SystemExit(f"sampler {name!r} is not one of {sorted(cfg['samplers'])}")
    return dict(cfg["samplers"][name], name=name)


def env(a: dict) -> dict:
    flag = {True: "true", False: "false"}
    return {"NUM_INFERENCE_STEPS": str(int(a["steps"])), "ENABLE_DIT_CACHE": flag[a["cache"]],
            "ENABLE_CFG": flag[a["guidance"]], "CFG_SCALE": str(float(a["guidance_scale"])),
            "DYNAMIC_CACHE_SCHEDULE": "false"}


def server_values(a: dict) -> dict:
    return {"num_inference_steps": int(a["steps"]), "enable_dit_cache": bool(a["cache"]), "enable_cfg": bool(a["guidance"]),
            "cfg_scale": float(a["guidance_scale"])}


def check_head(head, a: dict) -> dict:
    ran = sum(head.dit_step_mask) if head.enable_dit_cache else int(head.num_inference_steps)
    got = {"steps": int(head.num_inference_steps), "model_steps": int(ran), "cache": bool(head.enable_dit_cache),
           "guidance": bool(head.enable_cfg), "guidance_scale": float(head.cfg_scale)}
    want = {k: a[k] for k in got}
    if got != want or getattr(head, "dynamic_cache_schedule", False):
        raise RuntimeError(f"sampler {a['name']}: the action head has {got}, the config says {want}")
    return dict(got, name=a["name"])


def expected(a: dict) -> tuple:
    forwards = int(a["model_steps"]) * (2 if a["guidance"] else 1)
    return (str(a["model_steps"]), str(a["steps"]), str(forwards),
            f"on(scale={float(a['guidance_scale']):g})" if a["guidance"] else "off", "on" if a["cache"] else "off")


def check_log(text: str, a: dict, n: int = None) -> dict:
    seen = collections.Counter(LINE.findall(text))
    lines, total = text.count(ANY), sum(seen.values())
    bad = []
    if not total:
        bad.append("no 'full inference' line")
    if total != lines:
        bad.append(f"{lines - total} 'full inference' lines could not be read")
    other = total - seen[expected(a)]
    if other:
        bad.append(f"{other} of {total} forwards ran another sampler")
    if n is not None and total != n:
        bad.append(f"{total} forwards, expected {n}")
    return {"sampler": a["name"], "forwards": total, "passed": not bad, "reasons": bad}


def step1_config(base: Path, a: dict, out: Path) -> dict:
    import yaml
    cfg = yaml.safe_load(Path(base).read_text(encoding="utf-8"))
    mask = cfg["server"]["dit_step_mask"][:int(a["steps"])]
    if (sum(mask) if a["cache"] else int(a["steps"])) != int(a["model_steps"]):
        raise SystemExit(f"sampler {a['name']}: model_steps {a['model_steps']} does not follow from Step 1's step mask")
    changed = {k: [cfg["server"][k], v] for k, v in server_values(a).items() if cfg["server"][k] != v}
    cfg["server"].update(server_values(a))
    Path(out).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return changed


def load(path) -> dict:
    import yaml
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the samplers of config-sampler-diag.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("step1-config", "check-log"):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, required=True)
        p.add_argument("--arm", required=True)
        if name == "step1-config":
            p.add_argument("--base", type=Path, required=True)
            p.add_argument("--out", type=Path, required=True)
        else:
            p.add_argument("--log", type=Path, required=True)
            p.add_argument("--n", type=int, default=None)
    a = ap.parse_args(argv)
    s = arm(load(a.config), a.arm)
    if a.cmd == "step1-config":
        print(f"[sampler {a.arm}] changed in Step 1's server settings: {step1_config(a.base, s, a.out)}")
        return 0
    rep = check_log(a.log.read_text(encoding="utf-8", errors="replace"), s, a.n)
    print(f"[sampler {a.arm}] {rep['forwards']} forwards: {'PASSED' if rep['passed'] else 'FAILED: ' + '; '.join(rep['reasons'])}")
    return 0 if rep["passed"] else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())

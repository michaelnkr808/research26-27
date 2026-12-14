from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import stope_analyze as AN
import stope_instruction as SI
import stope_lib as L
import stope_server as SV


def stopa_config(cfg: dict) -> dict:
    import yaml
    p = EXP / cfg["server"]["stopa_config"]
    if AN.sha256_file(p) != cfg["server"]["stopa_config_sha256"]:
        raise SystemExit(f"REFUSED: {p.name} differs from server.stopa_config_sha256")
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def payload(cfg: dict, scfg: dict, resolution, s: dict) -> dict:
    w, h = int(resolution[0]), int(resolution[1])
    a = scfg["audio"]
    tokens = np.zeros((int(a["n_tokens"]), int(a["feature_dim"])), np.float32)
    feats = None
    if cfg.get("features"):
        feats = np.zeros((int(cfg["features"]["n_bins"]), int(cfg["features"]["dim"])), np.float32)
    wire = L.wire_payload(tokens, 0.0, 0, 0, feats=feats)
    return {"endpoint": "infer", "images": np.zeros((1, h, w, 3), np.uint8), "instruction": s["probe_instruction"],
            "session_id": SI.PROBE_SESSION, **wire}


def describe(p: dict) -> dict:
    out = {}
    for k, v in p.items():
        out[k] = {"shape": list(v.shape), "dtype": str(v.dtype)} if isinstance(v, np.ndarray) else v
    return out


def run(cfg: dict, scfg: dict, variant: str, run_dir, client_factory) -> dict:
    s = SI.settings(cfg, variant, SV.VARIANTS)
    if s is None:
        return {"passed": True, "sent": False, "variant": variant, "why": "no instruction configured for this variant"}
    client = client_factory()
    try:
        resolution = client.metadata["input_format"]["raw_resolution"]
        p = payload(cfg, scfg, resolution, s)
        t0 = time.perf_counter()
        reply = client.request(p)
        t_request = time.perf_counter() - t0
    finally:
        client.close()
    v = SI.probe_verdict(SI.read_rows(Path(run_dir) / SI.LOG_NAME), s)
    replied = isinstance(reply, dict) and "error" not in reply and "actions" in reply
    v.update({"sent": True, "variant": variant, "replied_with_actions": replied, "t_request_s": t_request,
              "resolution": [int(x) for x in resolution], "payload": describe(p)})
    v["passed"] = bool(v["passed"] and replied)
    return v


def gn0_client(host: str, port: int):
    def make():
        from gn0.remote.client import RemoteNavClient
        return RemoteNavClient(host=host, port=port, request_timeout=600.0, connect_timeout=60.0)
    return make


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="check (v): one request whose instruction names an object, before the first episode")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--variant", required=True, choices=SV.VARIANTS)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    return ap


def main(argv=None, client_factory=None) -> int:
    a = build_parser().parse_args(argv)
    cfg = AN.load_config(a.config)
    scfg = stopa_config(cfg)
    v = run(cfg, scfg, a.variant, a.run_dir, client_factory or gn0_client(a.host, a.port))
    a.out.write_text(json.dumps(v, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    if not v["sent"]:
        print(f"[check (v)] not applicable: {v['why']} ({a.variant}); nothing sent")
        return 0
    word = "PASSED" if v["passed"] else "REFUSED"
    rows = v["probe_rows"]
    print(f"[check (v)] {word}: sent {v['probe_instruction']!r}; the server passed on "
          f"{rows[0]['passed_on'] if rows else None!r} ({v['n_probe_rows']} probe rows, {v['n_other_rows']} other rows, "
          f"actions returned {v['replied_with_actions']}); wanted {v['sentence']!r}")
    return 0 if v["passed"] else 5


if __name__ == "__main__":
    sys.exit(main())

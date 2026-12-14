#!/usr/bin/env python3
"""Stop E's bookkeeping and reading (PLAN.md section 6 "Stop E"; the PROPOSED amendment "2026-12-06: stop E build and
outcome check"). Values: ../config-stope.yaml; how to run: ../RUN-stope.md. Standard library, numpy and PyYAML only
(runs in GN0's bae environment on the machine and with /opt/homebrew/bin/python3.11 on the Mac).

  stope_analyze.py init-run RUN                              the run folder's .gitignore (allow list)
  stope_analyze.py pick --checked J --out IDS                the first n candidates whose scene builds (exit 6 if not n)
  stope_analyze.py check-config --ids IDS                    refusals before a pass (stope_run.sh calls it)
  stope_analyze.py end-record --variant-dir V --launch-id L --client-exit N
  stope_analyze.py report --run RUN [--step1-outcomes F] [--summary-out P]
                                                             the checks and the comparisons -> RUN/summary.json (or P)
  stope_analyze.py estimate                                  RUN-stope.md "Time" from config timing (low and high)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import stope_lib as L  # noqa: E402

DEFAULT_CONFIG = EXP / "config-stope.yaml"

RUN_GITIGNORE = """# Stop E run outputs (config-stope.yaml). Everything is ignored except the files listed below; folders are
# un-ignored so git can reach them. Written by src/stope_analyze.py init-run. Do not force-add anything.
*
!*/
!.gitignore
!manifest.sha256
!summary.json
!picked.json
!host_check.json
!env/*.txt
!env/*.sha256
!runs/*/run_meta.jsonl
!runs/*/rung1_episodes.jsonl
!runs/*/stope_server_install.json
!runs/*/launch_*/gpu.csv
!runs/*/launch_*/configs.sha256
!runs/*/launch_*/src.sha256
!runs/*/launch_*/hook_status.json
"""


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_jsonl(p) -> list:
    """jsonl; GN0 can write Infinity and NaN (json reads them as floats)."""
    out = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
    return out


def load_config(path=None, allow_pending: bool = False) -> dict:
    import yaml
    sys.path.insert(0, str(HERE))
    import stopa_common as SC
    p = Path(path) if path else DEFAULT_CONFIG
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not allow_pending:
        if not SC.confirmed_date(cfg.get("plan_confirmed")):
            raise SystemExit(f"{p}: plan_confirmed is not a date (the stop E amendment is not confirmed)")
        pend = SC.pending_values(cfg)
        if pend:
            raise SystemExit(f"{p}: values still pending: {pend}")
    cfg["_path"] = str(p)
    return cfg


def read_ids(p) -> list:
    ids = [x for x in Path(p).read_text(encoding="utf-8").split() if x]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{p}: duplicate ids")
    return ids


# ============================================================================================ commands
def cmd_init_run(a, cfg) -> int:
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    gi = run / ".gitignore"
    if gi.exists() and gi.read_text(encoding="utf-8") != RUN_GITIGNORE:
        raise SystemExit(f"{gi} exists with other content")
    gi.write_text(RUN_GITIGNORE, encoding="utf-8")
    print(f"[init-run] {gi}")
    return 0


def cmd_pick(a, cfg) -> int:
    checked = json.loads(Path(a.checked).read_text(encoding="utf-8"))
    res = L.pick_episodes(checked, int(cfg["episodes"]["n"]), cfg["episodes"]["allowed_failure_text"])
    Path(a.out).write_text("".join(i + "\n" for i in res["ids"]), encoding="utf-8")
    res["ids_sha256"] = sha256_file(a.out)
    (Path(a.out).parent / "picked.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[pick] {len(res['ids'])} ids, {len(res['skipped'])} skipped (ear clipping), "
          f"{len(res['other_failures'])} other failures; pass {res['pass']}")
    return 0 if res["pass"] else 6


def cmd_check_config(a, cfg) -> int:
    s1 = (EXP / cfg["step1"]["config"]).resolve()
    if sha256_file(s1) != cfg["step1"]["config_sha256"]:
        raise SystemExit("REFUSED: Step 1's config.yaml differs from config-stope.yaml step1.config_sha256")
    sa = EXP / cfg["server"]["stopa_config"]
    if sha256_file(sa) != cfg["server"]["stopa_config_sha256"]:
        raise SystemExit("REFUSED: config-stopa.yaml differs from config-stope.yaml server.stopa_config_sha256")
    ids = read_ids(a.ids)
    n = int(cfg["episodes"]["n"])
    counts = {n} | ({int(cfg["episodes"]["recheck_n"])} if cfg["episodes"].get("recheck_n") is not None else set())
    if getattr(a, "subset_of", None):
        whole = read_ids(a.subset_of)
        if len(whole) != n:
            raise SystemExit(f"REFUSED: the --subset-of file holds {len(whole)} ids, config says {n}")
        extra = [i for i in ids if i not in whole]
        if not ids or extra:
            raise SystemExit(f"REFUSED: {len(ids)} ids, {len(extra)} of them not in the --subset-of file")
    elif len(ids) not in counts:
        raise SystemExit(f"REFUSED: {len(ids)} ids, config says {' or '.join(str(c) for c in sorted(counts, reverse=True))}")
    if a.candidates:
        if sha256_file(a.candidates) != cfg["episodes"]["candidates_sha256"]:
            raise SystemExit("REFUSED: the candidates file differs from config-stope.yaml episodes.candidates_sha256")
        cand = read_ids(a.candidates)[: int(cfg["episodes"]["candidates_first_n"])]
        bad = [i for i in ids if i not in cand]
        if bad:
            raise SystemExit(f"REFUSED: ids not among the first candidates: {bad}")
    print(f"[check-config] ok: {len(ids)} ids")
    return 0


def finished_ids(log_dir: Path) -> set:
    done = set()
    for p in Path(log_dir).glob("*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("status") == "complete" and d.get("episode_complete") is True and d.get("id") == p.stem:
            done.add(p.stem)
    return done


def cmd_end_record(a, cfg) -> int:
    v = Path(a.variant_dir)
    wanted = set(read_ids(v / "episode_ids.txt"))
    done = finished_ids(v / "gn0" / "log")
    rec = {"kind": "end", "launch_id": a.launch_id, "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "client_exit": int(a.client_exit), "n_requested": len(wanted), "n_finished": len(done & wanted),
           "n_extra": len(done - wanted)}
    print(json.dumps(rec, sort_keys=True))
    return 3 if done - wanted else 0


def outcomes(variant_dir: Path) -> list:
    """GN0's per-episode metrics files (save_episode_metrics), the fields Step 1's repeatability check compared."""
    rows = []
    for p in sorted((variant_dir / "gn0" / "log").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("status") == "complete":
            rows.append({k: d.get(k) for k in ("id",) + L.OUTCOME_FIELDS})
    return rows


def variant_block(vdir: Path, ids: list, audio: bool, features: bool = False) -> dict:
    ev = read_jsonl(vdir / "rung1_episodes.jsonl") if (vdir / "rung1_episodes.jsonl").exists() else []
    out = {"finished": L.episodes_finished(ev, ids), "times": L.episode_times(ev, ids)}
    if audio:
        cq = read_jsonl(vdir / "stope_client_queries.jsonl") if (vdir / "stope_client_queries.jsonl").exists() else []
        sq = read_jsonl(vdir / "stope_server_queries.jsonl") if (vdir / "stope_server_queries.jsonl").exists() else []
        out["audio"] = L.join_queries(cq, sq, features=features)
        out["queries"] = L.queries_per_episode(cq, ids)
        if cq:
            import numpy as np
            for k in ("t_window_s", "t_encode_call_s", "t_request_s") + (("t_ref_s",) if features else ()):
                vals = [float(r[k]) for r in cq if k in r]
                out.setdefault("per_query_s", {})[k] = {"mean": float(np.mean(vals)), "max": float(np.max(vals))}
    return out


def cmd_report(a, cfg) -> int:
    run = Path(a.run)
    ids = read_ids(run / "ids.txt")
    present = {v: run / "runs" / v for v in ("R", "Z0", "Z", "T", "R2") if (run / "runs" / v).exists()}
    features = bool(cfg.get("features"))        # the evaluation config's second stream (config-eval.yaml)
    summ = {"ids": ids, "variants": {}, "comparisons": {}, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "rule_status": "PROPOSED (amendment 2026-12-06); reported, not a verdict, until confirmed"}
    outs = {}
    for v, d in present.items():
        summ["variants"][v] = variant_block(d, ids, v in ("Z0", "Z", "T"), features)
        outs[v] = outcomes(d)
    if "R" in outs:
        for v in ("Z0", "Z", "T", "R2"):
            if v in outs:
                summ["comparisons"][f"{v}_vs_R"] = L.compare_outcomes(outs["R"], outs[v], ids, labels=("R", v))
        if a.step1_outcomes:
            s1 = read_jsonl(a.step1_outcomes)
            summ["comparisons"]["R_vs_step1"] = L.compare_outcomes(s1, outs["R"], ids, labels=("Step1", "R"))
    if "Z0_vs_R" in summ["comparisons"]:
        summ["proposed_rule"] = L.proposed_rule(summ["comparisons"]["Z0_vs_R"], summ["comparisons"].get("R2_vs_R"))
    # the audio variants the config's order lists (stop E: Z0 and Z; the evaluation config: Z0 and T)
    want = [v for v in cfg["variants"]["order"] if v in ("Z0", "Z", "T")]
    plumbing = all(summ["variants"][v]["finished"]["pass"] and summ["variants"][v]["audio"]["pass"]
                   for v in want if v in summ["variants"])
    summ["plumbing_pass"] = bool(plumbing and all(v in summ["variants"] for v in want))
    # The run's own summary.json is written on the machine and listed in its manifest; a reading again elsewhere (the
    # Mac, with --step1-outcomes) writes beside it with --summary-out (stope-v1: the Mac re-report rewrote summary.json
    # and the manifest check failed until the machine's copy was put back).
    out_path = Path(a.summary_out) if a.summary_out else run / "summary.json"
    out_path.write_text(json.dumps(summ, indent=1, default=float), encoding="utf-8")
    for v, b in summ["variants"].items():
        line = f"[{v}] finished {b['finished']['n_finished']} of {b['finished']['n_requested']}"
        if "audio" in b:
            line += f"; queries {b['audio']['n_client_queries']}, audio problems {b['audio']['n_problems']}"
        print(line)
    for k, c in summ["comparisons"].items():
        print(L.comparison_header(k, c))
        print(f"[{k}] per field: " + ", ".join(f"{f} {n}" for f, n in c["n_per_field"].items()))
        for line in L.episode_lines(k, c):          # every episode: which of the six fields differ (summary.json too)
            print(line)
    if "proposed_rule" in summ:
        print(f"[proposed rule] {summ['proposed_rule']['outcome']}: {summ['proposed_rule']['why']}")
    print(f"[plumbing] {'pass' if summ['plumbing_pass'] else 'FAIL'}")
    return 0


def cmd_estimate(a, cfg) -> int:
    res = {"low": L.estimate(cfg["timing"] | {"clock": cfg["clock"]}, True),
           "high": L.estimate(cfg["timing"] | {"clock": cfg["clock"]}, False)}
    for k, r in res.items():
        parts = ", ".join(f"{n} {h:.2f} h" for n, h in r["parts_h"].items())
        print(f"[{k}] {r['total_h']:.2f} h ({parts}; GPU factor {r['gpu_factor']})")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init-run")
    p.add_argument("run", type=Path)
    p = sub.add_parser("pick")
    p.add_argument("--checked", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("check-config")
    p.add_argument("--ids", type=Path, required=True)
    p.add_argument("--candidates", type=Path, default=None)
    p.add_argument("--subset-of", type=Path, default=None)
    p = sub.add_parser("end-record")
    p.add_argument("--variant-dir", type=Path, required=True)
    p.add_argument("--launch-id", required=True)
    p.add_argument("--client-exit", type=int, required=True)
    p = sub.add_parser("report")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--step1-outcomes", type=Path, default=None)
    p.add_argument("--summary-out", type=Path, default=None, help="default: <run>/summary.json")
    p = sub.add_parser("estimate")
    p.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    # the Mac-side commands read the committed config as it is (values may still be pending)
    lenient = a.cmd in ("init-run", "estimate", "report", "end-record")
    cfg = load_config(a.config, allow_pending=lenient)
    return {"init-run": cmd_init_run, "pick": cmd_pick, "check-config": cmd_check_config, "end-record": cmd_end_record,
            "report": cmd_report, "estimate": cmd_estimate}[a.cmd](a, cfg)


if __name__ == "__main__":
    sys.exit(main())

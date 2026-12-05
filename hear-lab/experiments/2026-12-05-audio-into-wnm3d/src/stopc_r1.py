#!/usr/bin/env python3
"""Stop C, the still-scene part (PLAN.md section 6 "Stop C", descriptive, no bar): 100 R1 test scenes of the
encoder check at 10 s, rendered with indirect sound on (as main-v1) and off; then the encoder check's cue_table.py,
unchanged, on each render (run as its own command, RUN-stopc.md).

Reused unchanged (imported): the encoder check's still_scenes.py (placement check, the scored clips with their
sha256 and level rule, the RlrResponder, render_run, render_settings) and the scene generator's rlr_tracks.preflight,
all as still_scenes.cmd_render uses them. The only change is the variant's RLR overrides (the generator's overrides,
with the indirect flag set for indirect_off). cmd_render itself is not called because it reads the overrides from
the generator's config; render() below is its body with the overrides passed in (ours).

Subcommands:
  pick    (Mac)       the uid list (config r1), checked equal to the first n R1 uids cue_table.py reads
  render  (machine)   one variant into its own run folder (scenes.jsonl and placements.jsonl copied in first)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
EC_SRC = EXP.parent / "2026-12-03-encoder-check" / "src"
for _p in (str(HERE), str(EC_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stopc_lib as lib  # noqa: E402
import stopc_paths as sp  # noqa: E402


def read_jsonl(p: Path) -> list:
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def pick(cfg: dict) -> list:
    import step2lib as s2
    r = cfg["r1"]
    p = EXP / r["scenes_jsonl"]
    if s2.sha256_file(p) != r["scenes_jsonl_sha256"]:
        raise SystemExit("REFUSED: scenes.jsonl sha256 differs from config r1.scenes_jsonl_sha256")
    rows = read_jsonl(p)
    uids = lib.r1_pick(rows, r["level"], r["set"], float(r["length_s"]), int(r["n"]))
    cue_first = sorted(x["uid"] for x in rows if x["level"] == "R1")[: int(r["n"])]   # cue_table.r1_uids, then --limit
    if uids != cue_first:
        raise SystemExit("STOP: the picked uids are not the first R1 uids cue_table.py reads with --limit")
    return uids


def variant_overrides(gen_overrides: dict, variant: dict) -> dict:
    out = dict(gen_overrides)
    if variant.get("indirect") is not None:
        out["indirect"] = bool(variant["indirect"])
    return out


def cmd_pick(a, cfg) -> int:
    uids = pick(cfg)
    text = "".join(f"{u}\n" for u in uids)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"[pick] {len(uids)} uids, {uids[0]} to {uids[-1]} -> {a.out}")
    else:
        sys.stdout.write(text)
    return 0


def cmd_render(a, cfg) -> int:
    import common
    import rlr_binding as rlr
    import rlr_tracks
    import still_scenes as ss
    import step2lib as s2

    bad_thr = {k: os.environ.get(k) for k in sp.THREAD_VARS if os.environ.get(k) != "1"}
    if bad_thr:
        print(f"REFUSED: thread caps must be 1 in every render worker: {bad_thr}", file=sys.stderr)
        return 2
    r = cfg["r1"]
    if s2.sha256_file(EXP / r["encoder_check_config"]) != r["encoder_check_config_sha256"]:
        raise SystemExit("REFUSED: the encoder check's config.yaml differs from config r1.encoder_check_config_sha256")
    ecfg = common.load_config(EXP / r["encoder_check_config"])
    gcfg = ss.generator_config(ecfg)
    v = r["variants"][a.variant]
    ov = variant_overrides(gcfg["rlr"]["overrides"], v)
    uids = pick(cfg)
    run = Path(a.run)
    if run.exists():
        raise SystemExit(f"{run} exists; results are never overwritten")
    run.mkdir(parents=True)
    shutil.copyfile(Path(a.place_dir) / "scenes.jsonl", run / "scenes.jsonl")
    shutil.copyfile(Path(a.place_dir) / "placements.jsonl", run / "placements.jsonl")
    if s2.sha256_file(run / "scenes.jsonl") != r["scenes_jsonl_sha256"]:
        raise SystemExit("REFUSED: the uploaded scenes.jsonl differs from the committed one")
    scenes, placements = ss.check_placements(run / "scenes.jsonl", run / "placements.jsonl")
    hashes = {"library": s2.sha256_file(rlr_tracks.library_path(a.rlr_root)), "hrtf": s2.sha256_file(a.hrtf)}
    want = {"library": gcfg["pins"]["rlr_library_sha256"], "hrtf": gcfg["rlr"]["hrtf"]["sha256"]}
    if hashes != want:
        raise SystemExit(f"REFUSED: sha256 mismatch {hashes} against {want}")
    if rlr.struct_sizes() != rlr.EXPECTED_SIZES:
        raise SystemExit(f"REFUSED: ctypes struct sizes {rlr.struct_sizes()}")
    with rlr.RLRContext(rlr_tracks.lib(a.rlr_root), ov, log=lambda *x: None) as ctx:
        used = ctx.config_used
    want_ind = True if v.get("indirect") is None else bool(v["indirect"])
    if bool(used["indirect"]) != want_ind:
        raise SystemExit(f"REFUSED: variant {a.variant} wants indirect {want_ind}, the library is given {used['indirect']}")
    pf = rlr_tracks.preflight(a.rlr_root, ov, a.hrtf, gcfg["rlr"]["preflight"], gcfg["rlr"]["direction_check"],
                              float(gcfg["rlr"]["sample_rate_hz"]))
    (run / "preflight.json").write_text(json.dumps(pf, indent=2, default=float), encoding="utf-8")
    (run / "run_config.json").write_text(json.dumps({
        "argv": sys.argv, "variant": a.variant, "rlr_overrides": ov, "rlr_config_used": used, "uids": uids,
        "hashes": hashes, "workers": a.workers, "repo_commit": os.environ.get("REPO_COMMIT", "not set"),
        "thread_env": {k: os.environ.get(k) for k in sp.THREAD_VARS},
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2, default=float), encoding="utf-8")
    if not pf["pass"]:
        print("[preflight] FAIL: nothing rendered", file=sys.stderr)
        return 3
    passing, _e, _x, _i = ss.load_clips(ecfg, gcfg, Path(a.clips_root))
    clips = {c.clip_id: c.signal for c in passing}
    resp = ss.RlrResponder(a.rlr_root, ov, a.hrtf, a.scenes_root, ss.material_config_path(gcfg, a.rlr_root, None),
                           gcfg["placement"]["los_end_margin_m"])
    t0 = time.perf_counter()
    res = ss.render_run(run, scenes, placements, clips, resp, ss.render_settings(gcfg, ecfg), uids, int(a.workers))
    res["wall_s"] = time.perf_counter() - t0
    with open(run / "render_runs.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({**res, "variant": a.variant, "workers": int(a.workers),
                             "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
    print(f"[r1 {a.variant}] {res}")
    return 0 if not (res.get("failed") or res.get("error")) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick")
    p.add_argument("--out", type=Path, default=None)
    p = sub.add_parser("render")
    p.add_argument("--variant", required=True, choices=["indirect_on", "indirect_off"])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--place-dir", type=Path, required=True, help="the encoder check's place-v1 (scenes.jsonl, placements.jsonl)")
    p.add_argument("--scenes-root", type=Path, required=True)
    p.add_argument("--clips-root", type=Path, required=True)
    p.add_argument("--rlr-root", type=Path, required=True)
    p.add_argument("--hrtf", type=Path, required=True)
    p.add_argument("--workers", type=int, required=True)
    a = ap.parse_args(argv)
    cfg = sp.load_cfg(a.config)
    return {"pick": cmd_pick, "render": cmd_render}[a.cmd](a, cfg)


if __name__ == "__main__":
    sys.exit(main())

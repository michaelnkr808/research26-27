#!/usr/bin/env python3
"""Stop C, the path part: Step 2's render and direction check along Step 2's reference paths, in three renders
(indirect sound on as Step 2, indirect sound off, and on with S3-9's mesh rule), and the episode selection.

PLAN.md section 6 "Stop C" and the amendment of 2026-12-05, change 2. Values: ../config-stopc.yaml. How to run:
../RUN-stopc.md. Reused unchanged (imported, not copied): Step 2's render_audio.py (preflight, load_source,
render_episode: scene mesh, RLR context, per-step impulse response, line-of-sight ray test, ITD estimate, Step 2's
counting rule, steps.jsonl and episode.json) and the shared hear-lab/src (rlr_binding, geometry, poses, c3lib).
What this file adds (ours):
- a variant's settings: the indirect flag set in Step 2's RLR overrides (indirect_off), or S3-9's mesh rule;
- S3-9's mesh rule as a wrapper around geometry.build_scene_mesh, installed in the render worker only: every box
  that contains the source point (geometry.boxes_containing, the test Step 2 records as source_inside_other_boxes)
  is left out beside the target's own box;
- after each episode, the impulse responses are deleted, and the clips unless the episode is one of the first
  keep_clips_first_n of the order (config renders.keep_*);
- the selection of the episodes (stopc_lib.select_episodes) from the indirect_on render's steps.jsonl.

Subcommands:
  ids      --first N [--scenes]       the first N ids of Step 2's order (or their scenes, in order); Mac or machine
  render   --variant V --ids-file F   one render of the listed ids (Linux x86-64, RLR; thread caps must be 1)
  select   --render-dir D --out F     the selection from a render's per-step records; Mac or machine
  init-run RUN                        writes RUN/.gitignore, the allow list of what a stop C run commits
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
EXPERIMENTS = EXP.parent
S2_SRC = EXPERIMENTS / "2026-11-26-step2-audio-check" / "src"
SHARED = EXPERIMENTS.parent / "src"
for _p in (str(HERE), str(S2_SRC), str(SHARED)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stopc_lib as lib  # noqa: E402

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")

# The allow list of a stop C run folder (written by init-run as RUN/.gitignore; hear-lab STANDARDS "Results storage").
RUN_GITIGNORE = """# Stop C run outputs (Step 3, config-stopc.yaml). Everything is ignored except the files listed below; folders are
# un-ignored so git can reach them. Written by src/stopc_paths.py init-run. Do not force-add anything.
*
!*/
!.gitignore
!manifest.sha256
!env/*.txt
!env/*.sha256
!selection.json
!summary.json
!export/export_meta.json
!paths/*/run_config.json
!paths/*/episode_records.jsonl
!paths/*/timing.json
!paths/*/preflight.json
!r1/*/render.jsonl
!r1/*/render_runs.jsonl
!r1/*/preflight.json
!r1/*/run_config.json
!start/start_counts.json
# NOT listed (local only): export/poses/ and export/videos/ (scene coordinates, renders), paths/*/episodes/ (per-step
# records, box-derived values), paths/*/clips/ and r1/*/audio/ (rendered audio), r1/*/placements.jsonl (scene
# coordinates), r1/*/cues/ and episode_table.csv (per-file and per-episode values; the summary holds the counts),
# r1/*/ground_truth/, start/start_records.jsonl and start_lists.jsonl (per-episode, box-derived), logs.
"""


def load_cfg(path: Path | None = None) -> dict:
    import yaml
    p = Path(path) if path else EXP / "config-stopc.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def load_step2(cfg: dict) -> tuple:
    """Step 2's config (refused if its sha256 differs from config-stopc.yaml) and its frozen order (refused the same way)."""
    import yaml
    import step2lib as s2
    p = EXP / cfg["step2"]["config"]
    if s2.sha256_file(p) != cfg["step2"]["config_sha256"]:
        raise SystemExit(f"REFUSED: {p.name} sha256 differs from config-stopc.yaml step2.config_sha256")
    s2cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    text = (EXP / cfg["step2"]["order_file"]).read_text(encoding="utf-8")
    if s2.sha256_text(text) != cfg["step2"]["order_sha256"] or s2cfg["episodes"]["order_sha256"] != cfg["step2"]["order_sha256"]:
        raise SystemExit("REFUSED: Step 2 episode order sha256 differs from config-stopc.yaml")
    return s2cfg, [x for x in text.split() if x]


def variant_cfg(s2cfg: dict, variant: dict) -> dict:
    """Step 2's config with one variant's change: indirect None keeps Step 2's overrides untouched (the library default),
    True/False sets RLR's indirect flag; the mesh rule needs Step 2's target-box exclusion (the wrapper extends it)."""
    out = copy.deepcopy(s2cfg)
    if variant.get("indirect") is not None:
        out["rlr"]["overrides"]["indirect"] = bool(variant["indirect"])
    if variant.get("mesh_rule") and not out["source"]["exclude_target_box_from_mesh"]:
        raise ValueError("the mesh rule extends Step 2's target-box exclusion, which is off in this config")
    return out


# ----------------------------------------------------------------------------- S3-9's mesh rule
_MESH_RULE_LAST: dict = {}


def install_mesh_rule(geometry_mod, c3lib_mod, rule=True) -> None:
    """Wrap geometry_mod.build_scene_mesh (once per process): the target's box (the one id render_episode passes) and
    every box containing the target box's centre are left out. The centre is computed as render_episode computes the
    source (mean of the 8 corners of the first labels.json entry with the target's ins_id). rule "repair" also leaves
    out the boxes that fill door openings (geometry.repaired_excludes); True is S3-9's rule as stop C ran it."""
    if rule not in (True, "repair"):
        raise ValueError(f"unknown mesh rule {rule!r}")
    orig = geometry_mod.build_scene_mesh
    if getattr(orig, "_stopc_mesh_rule", False):
        if orig._stopc_mesh_rule != rule:
            raise RuntimeError("another mesh rule is already installed in this process")
        return

    def build(scene_dir, material_config, gs_to_world, exclude_ins_ids=()):
        excl = [str(x) for x in exclude_ins_ids]
        if len(excl) != 1:
            raise RuntimeError(f"mesh rule: expected the target's id only, got {excl}")
        structure, labels = geometry_mod.load_scene_files(Path(scene_dir))
        entries = [e for e in labels if str(e.get("ins_id")) == excl[0]]
        corners = c3lib_mod.box_corners(entries[0]) if entries else None
        if corners is None:
            raise RuntimeError("mesh rule: target box not found")
        src = corners.mean(axis=0)
        extra = (geometry_mod.repaired_excludes(structure, labels, excl[0], src)[1:] if rule == "repair"
                 else [str(x) for x in geometry_mod.boxes_containing(src, labels, excl)])
        _MESH_RULE_LAST.clear()
        _MESH_RULE_LAST.update({"scene_dir": str(scene_dir), "extra_excluded": extra})
        return orig(scene_dir, material_config, gs_to_world, exclude_ins_ids=excl + extra)

    build._stopc_mesh_rule = rule
    geometry_mod.build_scene_mesh = build


def render_job(job: dict) -> dict:
    """One episode of one variant in a worker process: render_audio.render_episode, then the deletions."""
    import c3lib
    import geometry
    import render_audio as ra
    st = job["stopc"]
    if st["mesh_rule"]:
        install_mesh_rule(geometry, c3lib, st["mesh_rule"])
    _MESH_RULE_LAST.clear()
    rec = ra.render_episode(job)
    edir = Path(job["out"]) / "episodes" / job["episode_id"]
    if st["mesh_rule"]:
        extra = _MESH_RULE_LAST.get("extra_excluded")
        if extra is None:
            raise RuntimeError("mesh rule was not applied")
        (edir / "mesh_rule.json").write_text(json.dumps({"extra_excluded": extra}) + "\n", encoding="utf-8")
        rec["mesh_rule_n_extra_excluded"] = len(extra)
    if not st["keep_brirs"]:
        (edir / "brirs.npy").unlink()
    if int(job["order_position"]) >= int(st["keep_clips_first_n"]):
        for suffix in ("_two_ear.wav", "_one_channel.wav"):
            (Path(job["out"]) / "clips" / f"{job['episode_id']}{suffix}").unlink()
    rec["stopc_variant"] = st["variant"]
    return rec


# ----------------------------------------------------------------------------- per-step records
def read_steps(render_dir: Path, eid: str) -> list:
    p = Path(render_dir) / "episodes" / eid / "steps.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def rendered_ids(render_dir: Path) -> list:
    p = Path(render_dir) / "episode_records.jsonl"
    return [json.loads(l)["episode_id"] for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def occluded_counts(render_dir: Path, ids, min_lateral_deg: float) -> dict:
    return {eid: sum(lib.unit_mask(read_steps(render_dir, eid), min_lateral_deg)) for eid in ids}


# ----------------------------------------------------------------------------- subcommands
def cmd_ids(a, cfg) -> int:
    import step2lib as s2
    _s2cfg, order = load_step2(cfg)
    ids = order[: a.first]
    if len(ids) < a.first:
        raise SystemExit(f"the order has {len(order)} ids, {a.first} asked")
    lines = ids
    if a.scenes:
        lines = []
        for x in ids:
            if s2.scene_of(x) not in lines:
                lines.append(s2.scene_of(x))
    text = "".join(f"{x}\n" for x in lines)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"[ids] {len(lines)} lines -> {a.out}")
    else:
        sys.stdout.write(text)
    return 0


def cmd_select(a, cfg) -> int:
    s2cfg, order = load_step2(cfg)
    sel_cfg = cfg["selection"]
    target = a.target or int(sel_cfg["target_episodes"])
    cap = a.cap or int(sel_cfg["cap_ids"])
    min_lat = float(s2cfg["direction_check"]["min_lateral_deg"])
    done = rendered_ids(a.render_dir)
    counts = occluded_counts(a.render_dir, done, min_lat)
    sel = lib.select_episodes(order, counts, target, cap, skip_failed=a.skip_failed)
    out = {**sel, "render_dir": str(a.render_dir), "min_lateral_deg": min_lat, "skip_failed": bool(a.skip_failed),
           "dry_overrides": {"target": a.target, "cap": a.cap},
           "n_occluded_counted": {eid: counts[eid] for eid in order[: sel["n_scanned"]] if eid in counts},
           "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists; results are never overwritten")
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    if a.ids_out:
        Path(a.ids_out).write_text("".join(f"{x}\n" for x in sel["selected"]), encoding="utf-8")
    print(f"[select] {sel['n_selected']} episodes with a counted occluded step among the first {sel['n_scanned']} ids "
          f"(target {target}, cap {cap}); reached target: {sel['reached_target']}; failed skipped: {len(sel['failed_skipped'])}")
    return 0


def cmd_init_run(a, cfg) -> int:
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    gi = run / ".gitignore"
    if gi.exists() and gi.read_text(encoding="utf-8") != RUN_GITIGNORE:
        raise SystemExit(f"{gi} exists and differs; not overwritten")
    gi.write_text(RUN_GITIGNORE, encoding="utf-8")
    print(f"[init-run] wrote {gi}")
    return 0


def cmd_render(a, cfg) -> int:
    import numpy as np
    import render_audio as ra
    import rlr_binding as rlr
    import step2lib as s2

    bad_thr = {k: os.environ.get(k) for k in THREAD_VARS if os.environ.get(k) != "1"}
    if bad_thr:
        print(f"REFUSED: thread caps must be 1 in every render worker (container pid limit, main-v1): {bad_thr}",
              file=sys.stderr)
        return 2
    s2cfg, order = load_step2(cfg)
    pend = ra.pending_values(s2cfg)
    if pend:
        print(f"REFUSED: Step 2 config values pending: {pend}", file=sys.stderr)
        return 2
    if a.variant not in cfg["renders"] or not isinstance(cfg["renders"][a.variant], dict):
        raise SystemExit(f"unknown variant {a.variant}")
    v = cfg["renders"][a.variant]
    vcfg = variant_cfg(s2cfg, v)
    if a.out.exists():
        raise SystemExit(f"--out {a.out} exists; results are never overwritten")
    ids = [x for x in Path(a.ids_file).read_text(encoding="utf-8").split() if x]
    pos = {eid: i for i, eid in enumerate(order)}
    unknown = [x for x in ids if x not in pos]
    if unknown or len(set(ids)) != len(ids):
        raise SystemExit(f"REFUSED: ids not in Step 2's order or repeated: {unknown[:5]}")
    lib_path = a.rlr_root / "RLRAudioPropagationPkg/libs/linux/x64/libRLRAudioPropagation.so"
    hashes = {"library": s2.sha256_file(lib_path), "hrtf": s2.sha256_file(a.hrtf), "sound_wav": s2.sha256_file(a.sound)}
    want = {"library": s2cfg["pins"]["rlr_library_sha256"], "hrtf": s2cfg["rlr"]["hrtf"]["sha256"],
            "sound_wav": s2cfg["sound"]["wav_sha256"]}
    bad = {k: (hashes[k], want[k]) for k in hashes if hashes[k] != want[k]}
    if bad:
        print(f"REFUSED: sha256 mismatch {bad}", file=sys.stderr)
        return 2
    if rlr.struct_sizes() != rlr.EXPECTED_SIZES:
        print(f"REFUSED: ctypes struct sizes {rlr.struct_sizes()}", file=sys.stderr)
        return 2
    # the configuration the library is given in this variant, read back from a context (no mesh, no simulate)
    with rlr.RLRContext(ra._lib(a.rlr_root), dict(vcfg["rlr"]["overrides"]), log=lambda *x: None) as ctx:
        used = ctx.config_used
    want_indirect = True if v.get("indirect") is None else bool(v["indirect"])
    if bool(used["indirect"]) != want_indirect:
        print(f"REFUSED: variant {a.variant} wants indirect {want_indirect}, the library is given {used['indirect']}",
              file=sys.stderr)
        return 2
    a.out.mkdir(parents=True)
    log = open(a.out / "render.log", "a", buffering=1, encoding="utf-8")

    def say(*x):
        s = " ".join(str(y) for y in x)
        print(s, flush=True)
        log.write(s + "\n")

    sr = int(vcfg["rlr"]["sample_rate_hz"])
    source, src_info = ra.load_source(a.sound, sr, float(vcfg["sound"]["loudness"]["target_dbfs"]))
    t_pf = time.perf_counter()
    pf = ra.preflight(vcfg, a.rlr_root, a.hrtf)
    pf["wall_s"] = time.perf_counter() - t_pf
    (a.out / "preflight.json").write_text(json.dumps(pf, indent=2, default=float), encoding="utf-8")
    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity = None
    run_config = {"argv": sys.argv, "variant": a.variant, "variant_settings": v, "stopc_config": cfg,
                  "step2_config_sha256": cfg["step2"]["config_sha256"], "rlr_overrides": vcfg["rlr"]["overrides"],
                  "rlr_config_used": used, "n": len(ids), "episode_ids": ids, "hashes": hashes, "source": src_info,
                  "repo_commit": os.environ.get("REPO_COMMIT", "not set"), "python": sys.version,
                  "numpy": np.__version__, "platform": platform.platform(), "cpu_count": os.cpu_count(),
                  "cpu_affinity": affinity, "workers": a.workers, "thread_env": {k: os.environ.get(k) for k in THREAD_VARS},
                  "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (a.out / "run_config.json").write_text(json.dumps(run_config, indent=2, default=float), encoding="utf-8")
    if not pf["pass"]:
        say("[preflight] FAIL: the side sign is wrong in free field; no episode rendered. Stop and tell the lead.")
        return 3
    st = {"variant": a.variant, "mesh_rule": v.get("mesh_rule") or False, "keep_brirs": bool(cfg["renders"]["keep_brirs"]),
          "keep_clips_first_n": int(cfg["renders"]["keep_clips_first_n"])}
    jobs = [{"cfg": vcfg, "episode_id": eid, "order_position": pos[eid], "out": str(a.out),
             "poses_file": str(a.poses_dir / "poses" / f"{eid}.json"), "scenes_root": str(a.scenes_root),
             "rlr_root": str(a.rlr_root), "hrtf": str(a.hrtf), "source": source, "stopc": st} for eid in ids]
    t_all = time.perf_counter()
    records, failed = [], {}
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(render_job, j): j["episode_id"] for j in jobs}
        for f in as_completed(futs):
            eid = futs[f]
            try:
                r = f.result()
                records.append(r)
                say(f"[{a.variant}] {eid}: {r['n_steps']} steps, occluded {r['n_occluded']}, counted {r['n_counted']}, "
                    f"correct {r['n_correct']}, {r['timing_s']['episode_total']:.1f} s")
            except Exception as exc:  # noqa: BLE001 - recorded; a failed episode is reported, never hidden
                failed[eid] = repr(exc)
                say(f"[{a.variant}] {eid}: FAILED {exc!r}")
    wall = time.perf_counter() - t_all
    records.sort(key=lambda r: r["order_position"])
    with open(a.out / "episode_records.jsonl", "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, default=float) + "\n")
    timing = {"wall_s_all_episodes": wall, "workers": a.workers, "n_done": len(records), "failed": failed,
              "preflight_s": pf["wall_s"], "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "per_episode_total_s": {r["episode_id"]: r["timing_s"]["episode_total"] for r in records}}
    (a.out / "timing.json").write_text(json.dumps(timing, indent=2, default=float), encoding="utf-8")
    say(f"[done] {a.variant}: {len(records)} episodes in {wall:.1f} s with {a.workers} workers; {len(failed)} failed")
    return 0 if not failed else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ids")
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--scenes", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    p = sub.add_parser("render")
    p.add_argument("--variant", required=True)
    p.add_argument("--ids-file", type=Path, required=True)
    p.add_argument("--poses-dir", type=Path, required=True)
    p.add_argument("--scenes-root", type=Path, required=True)
    p.add_argument("--rlr-root", type=Path, required=True)
    p.add_argument("--hrtf", type=Path, required=True)
    p.add_argument("--sound", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, required=True)
    p = sub.add_parser("select")
    p.add_argument("--render-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ids-out", type=Path, default=None)
    p.add_argument("--skip-failed", action="store_true")
    p.add_argument("--target", type=int, default=None, help="dry pass only: overrides config selection.target_episodes")
    p.add_argument("--cap", type=int, default=None, help="dry pass only: overrides config selection.cap_ids")
    p = sub.add_parser("init-run")
    p.add_argument("run", type=Path)
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    return {"ids": cmd_ids, "render": cmd_render, "select": cmd_select, "init-run": cmd_init_run}[a.cmd](a, cfg)


if __name__ == "__main__":
    sys.exit(main())

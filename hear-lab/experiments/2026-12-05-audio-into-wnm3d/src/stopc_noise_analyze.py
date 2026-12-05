#!/usr/bin/env python3
"""Stop C follow-up, the render noise test's reading (PLAN note "2026-12-05: stop C follow-up, render noise test").
Prints the note's measures, separately for the path episodes (one RLR context per episode, temporal coherence on, so
a step can carry earlier steps) and for the R1 still scenes (one context per source position, no carry-over).

  stopc_noise_analyze.py arm-a  --run RUN [--draw2-out RUN/draw2.env]   # arm A: each condition against a-w21
  stopc_noise_analyze.py report --run RUN [--summary-name summary.json]  # arms A and B, the measures, the reading
  stopc_noise_analyze.py pair   --paths A B | --r1 A B                   # one comparison (also the dry run)
  stopc_noise_analyze.py crosshost --run RUN --stopc STOPC_RUN [--step2 STEP2_RENDER] --out FILE   # on the Mac, after
                                                                          # copy-off: this host's 1x against stop C's

Run layout (RUN-noise.md): RUN/paths/<condition>/ (stopc_paths render output) and RUN/r1/<condition>/ (stopc_noise r1
output, cues/r1_cues.csv from cue_table.py). Conditions: arm A a-w1, a-w12, a-w21, a-w30, a-w21rev (1x rays); arm B
b-x<k>-d1 and b-x<k>-d2 for k in 4, 16, with b-x1-d1 = a-w21 and b-x1-d2 the second draw at 1x.

The reading "more rays close the gap" (ours, written before any render): the share of occluded path steps whose side
differs between the two draws (paths), or the median |ILD| difference between the two draws (R1), falls from 1x to 4x
and from 4x to 16x, and at 16x is at most half its 1x value. A gap of exactly 0 at 1x is read as "no gap".

The level of agreement at 1x (ours, written before any render; the PLAN note states the same numbers): over the path
episodes' occluded steps, the share whose side agrees between the two draws at 1x is "about as low as across hosts" at
or below LOW_AGREE (0.60; across hosts it was 568 of 1,169, 0.486, on the same 12 episodes) and "already high at 500
rays" at or above HIGH_AGREE (0.90); in between, "between". For R1, the median |ILD| difference between the two draws
at 1x is "about as large as across hosts" at or above R1_LARGE_DB (0.5 dB; across hosts 0.73 dB) and "small" at or
below R1_SMALL_DB (0.1 dB); in between, "between".

The guard (the planning lead's, 2026-12-05, written before the run): the readings apply only when arm B's two draws
differ in their audio. The audio files of the two draws are compared by sha256 first (paths clips/*.wav, R1
audio/*.wav). If the two draws are bit-identical at every ray count, or agree on every step (paths: the side on every
step) or every file (R1: ILD equal to 4 decimals) at every ray count, or are bit-identical at 1x, or no audio was
compared at 1x, every reading of that part is "no_second_draw" (no second draw was obtained), never "already high at 500
rays", and S3-9 is not released.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import stopc_lib as lib  # noqa: E402

FIELDS = ("itd_ms", "ild_db", "cue_side", "onset_index", "ir_samples")
ARM_A = ("a-w1", "a-w12", "a-w30", "a-w21rev")
REF = "a-w21"
RAYS = (1, 4, 16)
LOW_AGREE = 0.60           # paths, occluded side agreement at 1x: at or below, "about as low as across hosts"
HIGH_AGREE = 0.90          # at or above, "already high at 500 rays"
R1_LARGE_DB = 0.5          # R1, median |ILD| difference at 1x: at or above, "about as large as across hosts"
R1_SMALL_DB = 0.1          # at or below, "small"
ACROSS_HOSTS_OCCLUDED_AGREE = (568, 1169)   # Step 2's host against stop C's, the same 12 episodes (LOG stopc-v1)
MIN_LATERAL_DEG = 20.0      # Step 2's lateral rule (the stop rule's unit)
LATERAL_EXCLUDE_DEG = 10.0  # the encoder check's left/right rule for R1 files


# ----------------------------------------------------------------------------- reading files
def read_steps(render_dir: Path) -> dict:
    out = {}
    ed = Path(render_dir) / "episodes"
    for d in sorted(p for p in ed.iterdir() if p.is_dir()):
        f = d / "steps.jsonl"
        if f.exists():
            out[d.name] = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return out


def read_cues(run: Path) -> dict:
    with open(Path(run) / "cues" / "r1_cues.csv", newline="", encoding="utf-8") as fh:
        return {r["uid"]: r for r in csv.DictReader(fh)}


def sha256_file(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audio_hashes_equal(dir_a: Path, dir_b: Path) -> dict:
    """sha256 of every *.wav present under both folders (by file name): how many compared, how many bit-identical."""
    a = {p.name: p for p in Path(dir_a).glob("*.wav")} if Path(dir_a).is_dir() else {}
    b = {p.name: p for p in Path(dir_b).glob("*.wav")} if Path(dir_b).is_dir() else {}
    common = sorted(set(a) & set(b))
    same = sum(sha256_file(a[n]) == sha256_file(b[n]) for n in common)
    return {"n_compared": len(common), "n_identical": same, "all_identical": bool(common) and same == len(common)}


def wav_max_abs_diff(a: Path, b: Path):
    import numpy as np
    from scipy.io import wavfile
    x, y = wavfile.read(str(a))[1], wavfile.read(str(b))[1]
    if x.shape != y.shape:
        return None
    return float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)))) if x.size else 0.0


# ----------------------------------------------------------------------------- comparisons (pure on records)
def compare_steps(A: dict, B: dict, min_lateral_deg: float = MIN_LATERAL_DEG) -> dict:
    """Two draws of the same episodes, step by step. Occluded and line-of-sight steps are taken from draw A's ray test
    (the physical occlusion does not change between draws; as stop C's plain_mesh step set)."""
    common = sorted(set(A) & set(B))
    if not common:
        raise SystemExit("no episode in common")
    g = {k: {"n": 0, "side_agree": 0, "itd_equal": 0, "all_fields_equal": 0, "ild_abs_diff": []}
         for k in ("occluded", "los")}
    kinds = {"A": {"right": 0, "wrong": 0, "no_cue": 0}, "B": {"right": 0, "wrong": 0, "no_cue": 0}}
    unit_side_agree, unit_n = 0, 0
    for e in common:
        a, b = A[e], B[e]
        if len(a) != len(b) or any(s["step"] != t["step"] for s, t in zip(a, b)):
            raise SystemExit(f"{e}: the two draws do not have the same steps")
        mask = lib.unit_mask(a, min_lateral_deg)
        for s, t, m in zip(a, b, mask):
            k = "los" if s["los"] else "occluded"
            g[k]["n"] += 1
            g[k]["side_agree"] += int(s["cue_side"] == t["cue_side"])
            g[k]["itd_equal"] += int(s["itd_ms"] == t["itd_ms"])
            g[k]["all_fields_equal"] += int(all(s[f] == t[f] for f in FIELDS))
            if s["ild_db"] is not None and t["ild_db"] is not None:
                g[k]["ild_abs_diff"].append(abs(float(s["ild_db"]) - float(t["ild_db"])))
            if m:
                unit_n += 1
                unit_side_agree += int(s["cue_side"] == t["cue_side"])
                kinds["A"][lib.cue_kind(s)] += 1
                kinds["B"][lib.cue_kind(t)] += 1
    for k in g:
        d = g[k].pop("ild_abs_diff")
        g[k]["ild_abs_diff_db_median"] = statistics.median(d) if d else None
        g[k]["ild_abs_diff_db_max"] = max(d) if d else None
        g[k]["side_disagree_share"] = (1 - g[k]["side_agree"] / g[k]["n"]) if g[k]["n"] else None
    n_all = g["occluded"]["n"] + g["los"]["n"]
    return {"n_episodes": len(common), "n_steps": n_all,
            "identical": g["occluded"]["all_fields_equal"] + g["los"]["all_fields_equal"] == n_all,
            "occluded": g["occluded"], "los": g["los"],
            "unit": {"n": unit_n, "side_agree": unit_side_agree, "draw_A": kinds["A"], "draw_B": kinds["B"]}}


def compare_cues(A: dict, B: dict, lateral_exclude_deg: float = LATERAL_EXCLUDE_DEG, col: str = "ild_db_all") -> dict:
    common = sorted(set(A) & set(B))
    if not common:
        raise SystemExit("no R1 file in common")
    d = [abs(float(A[u][col]) - float(B[u][col])) for u in common]
    lat = [u for u in common if lib.is_lateral(float(A[u]["azimuth_deg"]), lateral_exclude_deg)]
    med = lambda rows, us: statistics.median(abs(float(rows[u][col])) for u in us) if us else None
    return {"n_files": len(common), "n_lateral": len(lat), "ild_abs_diff_db_median": statistics.median(d),
            "ild_abs_diff_db_max": max(d), "n_ild_equal_4dp": sum(x < 5e-5 for x in d),
            "median_abs_ild_db_A_lateral": med(A, lat), "median_abs_ild_db_B_lateral": med(B, lat),
            "sign_agree_lateral": sum(lib.sign(float(A[u][col])) == lib.sign(float(B[u][col])) for u in lat)}


def compare_audio(run_a: Path, run_b: Path, uids) -> dict:
    diffs = {}
    for u in uids:
        fa, fb = Path(run_a) / "audio" / f"{u}.wav", Path(run_b) / "audio" / f"{u}.wav"
        if fa.exists() and fb.exists():
            diffs[u] = wav_max_abs_diff(fa, fb)
    vals = [v for v in diffs.values() if v is not None]
    return {"n_compared": len(diffs), "n_bit_identical": sum(v == 0.0 for v in vals),
            "max_abs_diff": max(vals) if vals else None}


def gap_closes(gaps: dict) -> str:
    """gaps: {1: g1, 4: g4, 16: g16} (None where not measured). The reading written in the module docstring."""
    g1, g4, g16 = (gaps.get(k) for k in RAYS)
    if g1 is None:
        return "not_measured"
    if g1 == 0:
        return "no_gap_at_1x"
    if g4 is None or g16 is None:
        return "incomplete"
    return "closes" if (g4 < g1 and g16 < g4 and g16 <= g1 / 2) else "does_not_close"


def level_paths(c: dict | None) -> str:
    """The 1x paths comparison's level (module docstring)."""
    if not c or not c["occluded"]["n"]:
        return "not_measured"
    s = c["occluded"]["side_agree"] / c["occluded"]["n"]
    return "as_low_as_across_hosts" if s <= LOW_AGREE else ("high_at_500_rays" if s >= HIGH_AGREE else "between")


def level_r1(c: dict | None) -> str:
    if not c:
        return "not_measured"
    m = c["ild_abs_diff_db_median"]
    return "as_large_as_across_hosts" if m >= R1_LARGE_DB else ("small" if m <= R1_SMALL_DB else "between")


def second_draw_obtained(per_k: dict, part: str) -> bool:
    """The guard (module docstring), on one part's per-ray-count comparisons, each carrying "audio_hash"."""
    if not per_k:
        return False
    if all(c["audio_hash"]["all_identical"] for c in per_k.values()):
        return False
    if part == "paths":
        every = all(c["occluded"]["side_agree"] == c["occluded"]["n"] and c["los"]["side_agree"] == c["los"]["n"]
                    for c in per_k.values())
    else:
        every = all(c["n_ild_equal_4dp"] == c["n_files"] for c in per_k.values())
    if every:
        return False
    one = per_k.get(1)
    return bool(one) and one["audio_hash"]["n_compared"] > 0 and not one["audio_hash"]["all_identical"]


# ----------------------------------------------------------------------------- arm A, arm B
def arm_a(run: Path) -> dict:
    out = {"paths": {}, "r1": {}}
    ref_p, ref_r = run / "paths" / REF, run / "r1" / REF
    for c in ARM_A:
        if (run / "paths" / c).exists():
            out["paths"][c] = compare_steps(read_steps(ref_p), read_steps(run / "paths" / c))
        if (run / "r1" / c).exists():
            A, B = read_cues(ref_r), read_cues(run / "r1" / c)
            out["r1"][c] = {**compare_cues(A, B), "audio": compare_audio(ref_r, run / "r1" / c, sorted(A))}
    return out


def r1_identical(cmp: dict) -> bool:
    """Bit-identical audio when audio was compared; otherwise (cue tables only) every ILD equal to 4 decimals."""
    if cmp["audio"]["n_compared"] > 0:
        return cmp["audio"]["n_bit_identical"] == cmp["audio"]["n_compared"]
    return cmp["n_ild_equal_4dp"] == cmp["n_files"]


def draw2_choice(a: dict) -> dict:
    """The second draw of arm B (PLAN note): the first arm A condition that differs from a-w21, separately for paths and
    R1; if none differs, the 1 mm lift at a-w21's settings."""
    settings = {"a-w1": (1, 0), "a-w12": (12, 0), "a-w30": (30, 0), "a-w21rev": (21, 1)}
    out = {}
    for part, same in (("paths", lambda c: c["identical"]), ("r1", r1_identical)):
        diff = [c for c in ARM_A if c in a[part] and not same(a[part][c])]
        if diff:
            w, rev = settings[diff[0]]
            out[part] = {"from": diff[0], "workers": w, "reverse": rev, "lift_mm": 0}
        else:
            out[part] = {"from": "lift", "workers": 21, "reverse": 0, "lift_mm": 1}
    return out


def arm_b(run: Path) -> dict:
    out = {"paths": {}, "r1": {}}
    for k in RAYS:
        d1 = REF if k == 1 else f"b-x{k}-d1"
        d2 = f"b-x{k}-d2"
        if (run / "paths" / d1).exists() and (run / "paths" / d2).exists():
            out["paths"][k] = {**compare_steps(read_steps(run / "paths" / d1), read_steps(run / "paths" / d2)),
                               "audio_hash": audio_hashes_equal(run / "paths" / d1 / "clips", run / "paths" / d2 / "clips")}
        if (run / "r1" / d1).exists() and (run / "r1" / d2).exists():
            out["r1"][k] = {**compare_cues(read_cues(run / "r1" / d1), read_cues(run / "r1" / d2)),
                            "audio_hash": audio_hashes_equal(run / "r1" / d1 / "audio", run / "r1" / d2 / "audio")}
    out["second_draw_obtained"] = {p: second_draw_obtained(out[p], p) for p in ("paths", "r1")}
    nd = lambda p, v: v if out["second_draw_obtained"][p] else "no_second_draw"
    out["paths_reading"] = nd("paths", gap_closes({k: v["occluded"]["side_disagree_share"] for k, v in out["paths"].items()}))
    out["r1_reading"] = nd("r1", gap_closes({k: v["ild_abs_diff_db_median"] for k, v in out["r1"].items()}))
    out["paths_level_1x"] = nd("paths", level_paths(out["paths"].get(1)))
    out["r1_level_1x"] = nd("r1", level_r1(out["r1"].get(1)))
    out["s3_9_released"] = out["paths_level_1x"] == "high_at_500_rays"
    out["thresholds"] = {"low_agree": LOW_AGREE, "high_agree": HIGH_AGREE, "r1_large_db": R1_LARGE_DB,
                         "r1_small_db": R1_SMALL_DB}
    return out


def crosshost(run: Path, stopc: Path, step2: Path | None = None) -> dict:
    """The stated cross-host measure (PLAN note): this host's 1x render (a-w21) against stop C's indirect_on on the same
    12 episodes and 10 R1 files, beside Step 2's host against stop C's (ACROSS_HOSTS_OCCLUDED_AGREE)."""
    mine_p, mine_r = Path(run) / "paths" / REF, Path(run) / "r1" / REF
    sc_p, sc_r = Path(stopc) / "paths" / "indirect_on", Path(stopc) / "r1" / "indirect_on"
    p = compare_steps(read_steps(sc_p), read_steps(mine_p))
    out = {"what": "this host's 1x render (a-w21) against stop C's indirect_on; counts only",
           "paths_vs_stopc": {**p, "occluded_side_agree_share": p["occluded"]["side_agree"] / p["occluded"]["n"]
                              if p["occluded"]["n"] else None,
                              "audio_hash": audio_hashes_equal(sc_p / "clips", mine_p / "clips")},
           "across_hosts_step2_vs_stopc": {"side_agree": ACROSS_HOSTS_OCCLUDED_AGREE[0],
                                           "n": ACROSS_HOSTS_OCCLUDED_AGREE[1],
                                           "share": ACROSS_HOSTS_OCCLUDED_AGREE[0] / ACROSS_HOSTS_OCCLUDED_AGREE[1]}}
    A = read_cues(mine_r)
    out["r1_vs_stopc"] = {**compare_cues(A, read_cues(sc_r)), "audio": compare_audio(mine_r, sc_r, sorted(A))}
    if step2:
        q = compare_steps(read_steps(step2), read_steps(mine_p))
        out["paths_vs_step2"] = {**q, "occluded_side_agree_share": q["occluded"]["side_agree"] / q["occluded"]["n"]
                                 if q["occluded"]["n"] else None}
    return out


def crosshost_lines(res: dict) -> list:
    x = res["across_hosts_step2_vs_stopc"]
    lines = [f"[crosshost paths] " + fmt_paths("this host vs stop C, 1x", res["paths_vs_stopc"]),
             f"[crosshost paths] occluded side agreement, this host vs stop C: "
             f"{res['paths_vs_stopc']['occluded_side_agree_share']}; Step 2's host vs stop C: {x['side_agree']} of "
             f"{x['n']} ({x['share']:.3f}); clips bit-identical {res['paths_vs_stopc']['audio_hash']['n_identical']} of "
             f"{res['paths_vs_stopc']['audio_hash']['n_compared']}",
             "[crosshost r1] " + fmt_r1("this host vs stop C, 1x", res["r1_vs_stopc"])]
    if "paths_vs_step2" in res:
        lines.append("[crosshost paths] " + fmt_paths("this host vs Step 2's host, 1x", res["paths_vs_step2"]))
    return lines


# ----------------------------------------------------------------------------- printing
def fmt_paths(name: str, c: dict) -> str:
    o, l, u = c["occluded"], c["los"], c["unit"]
    return (f"{name}: {c['n_episodes']} episodes, {c['n_steps']} steps, identical {c['identical']}; occluded: side agrees "
            f"{o['side_agree']} of {o['n']}, |ILD diff| median {o['ild_abs_diff_db_median']}, max {o['ild_abs_diff_db_max']}; "
            f"line of sight: side agrees {l['side_agree']} of {l['n']}, |ILD diff| max {l['ild_abs_diff_db_max']}; "
            f"unit right/wrong/no cue: draw 1 {u['draw_A']}, draw 2 {u['draw_B']}")


def fmt_r1(name: str, c: dict) -> str:
    s = (f"{name}: {c['n_files']} files, |ILD diff| median {c['ild_abs_diff_db_median']:.4f} dB, max "
         f"{c['ild_abs_diff_db_max']:.4f} dB, equal to 4 decimals {c['n_ild_equal_4dp']}; lateral {c['n_lateral']}: median "
         f"|ILD| {c['median_abs_ild_db_A_lateral']} and {c['median_abs_ild_db_B_lateral']}, same sign {c['sign_agree_lateral']}")
    if "audio" in c:
        s += f"; audio bit-identical {c['audio']['n_bit_identical']} of {c['audio']['n_compared']}"
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("arm-a")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--draw2-out", type=Path, default=None)
    p = sub.add_parser("report")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--summary-name", default="summary.json")
    p = sub.add_parser("crosshost")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--stopc", type=Path, required=True)
    p.add_argument("--step2", type=Path, default=None, help="Step 2's batch1-v1/render folder")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("pair")
    p.add_argument("--paths", nargs=2, type=Path, default=None)
    p.add_argument("--r1", nargs=2, type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "crosshost":
        if a.out.exists():
            raise SystemExit(f"{a.out} exists; never overwritten")
        res = crosshost(a.run, a.stopc, a.step2)
        for line in crosshost_lines(res):
            print(line)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
        return 0
    if a.cmd == "pair":
        if a.paths:
            print("[paths] " + fmt_paths("pair", compare_steps(read_steps(a.paths[0]), read_steps(a.paths[1]))))
        if a.r1:
            A = read_cues(a.r1[0])
            c = {**compare_cues(A, read_cues(a.r1[1])), "audio": compare_audio(a.r1[0], a.r1[1], sorted(A))}
            print("[r1] " + fmt_r1("pair", c))
        return 0
    if a.cmd == "arm-a":
        res = arm_a(a.run)
        for part, f in (("paths", fmt_paths), ("r1", fmt_r1)):
            for c, v in res[part].items():
                print(f"[arm A {part}] " + f(f"{c} vs {REF}", v))
        ch = draw2_choice(res)
        print(f"[arm A] second draw for arm B: {ch}")
        if a.draw2_out:
            a.draw2_out.write_text("".join(f"D2_{p.upper()}_WORKERS={v['workers']}\nD2_{p.upper()}_REVERSE={v['reverse']}\n"
                                           f"D2_{p.upper()}_LIFT={v['lift_mm']}\n" for p, v in ch.items()), encoding="utf-8")
        return 0
    out_p = a.run / a.summary_name
    if out_p.exists():
        raise SystemExit(f"{out_p} exists; never overwritten")
    A, B = arm_a(a.run), arm_b(a.run)
    for part, f in (("paths", fmt_paths), ("r1", fmt_r1)):
        for c, v in A[part].items():
            print(f"[arm A {part}] " + f(f"{c} vs {REF}", v))
        for k, v in B[part].items():
            print(f"[arm B {part}] " + f(f"{k}x, draw 1 vs draw 2", v))
    print(f"[arm B paths] more rays close the gap between two draws: {B['paths_reading']}")
    print(f"[arm B r1] more rays close the gap between two draws: {B['r1_reading']}")
    print(f"[arm B] second draw obtained (the two draws differ in their audio): {B['second_draw_obtained']}; "
          f"S3-9 released by this test: {B['s3_9_released']}")
    print(f"[arm B paths] agreement at 1x: {B['paths_level_1x']} (at or below {LOW_AGREE}: as low as across hosts; "
          f"at or above {HIGH_AGREE}: high at 500 rays)")
    print(f"[arm B r1] |ILD| difference at 1x: {B['r1_level_1x']} (at or above {R1_LARGE_DB} dB: as large as across "
          f"hosts; at or below {R1_SMALL_DB} dB: small)")
    summary = {"what": "stop C follow-up, render noise test; counts only", "arm_a": A, "arm_b": B,
               "draw2": draw2_choice(A), "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out_p.write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"[done] {out_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

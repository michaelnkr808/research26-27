"""Check of the volume-read pod log of one LIBERO-Plus t_d = 1 cell against the cell's saved shard pod logs.
Run (Mac): /opt/homebrew/bin/python3.11 -I jobs/check_volume_read.py --cell-dir DIR --volume-log LOG \\
               --expect-rows 7:1881,13:1880,14:1880
Exit 0: every saved shard's records on the volume equal what its pod printed, and the wanted shards' blocks, sidecars
and the model file check. Exit 1: a difference (named); nothing is counted from the cell then.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys

FILE = re.compile(r"^=== FILE (\S+) sha256 (\w+) bytes (\d+) lines (\d+)\n(.*?)^=== END \1$", re.S | re.M)
VOL = re.compile(r"^=== VOLUME (\S+) sha256 (\w+) bytes (\d+) lines (\d+) mtime (\S+)$", re.M)
SIDE = re.compile(r"^=== SIDECAR (\S+) sha256 (\w+) bytes (\d+) mtime (\S+)\n(.*?)^=== SIDECAR-END \1$", re.S | re.M)
LIST = re.compile(r"^=== LIST (\S+) bytes (\d+) mtime (\S+)$", re.M)
VMODEL = re.compile(r"^=== VOLUME-MODEL sha256 (\w+) bytes (\d+) mtime (\S+) (\S+)$", re.M)
RUNCFG = re.compile(r"RUN CONFIG (\{.*\})\s*$", re.M)
N = 16


def shard_of(name):
    m = re.search(r"shard(\d+)of(\d+)", name)
    return int(m.group(1)) if m and int(m.group(2)) == N else None


def check(cell_dir, volume_log, expect_rows):
    want = sorted(expect_rows)
    bad, notes = [], []
    vt = open(volume_log, encoding="utf-8").read()
    if not re.search(r"^=== exit 0", vt, re.M):
        bad.append("the volume log has no '=== exit 0'")
    vol = {}
    if len(VOL.findall(vt)) != N or len(SIDE.findall(vt)) != N:
        bad.append(f"{len(VOL.findall(vt))} VOLUME lines and {len(SIDE.findall(vt))} SIDECAR blocks, need {N} of each")
    listed = [m[0] for m in LIST.findall(vt)]
    if not listed:
        bad.append("the volume log has no LIST lines")
    for i in want:
        own = {f"lp-td1-shard{i}of{N}-try1.jsonl", f"lp-td1-shard{i}of{N}-try1.jsonl.run-config.json"}
        other = sorted(n for n in listed if shard_of(n) == i and n not in own)
        if other:
            bad.append(f"shard {i}: the volume folder holds other files of this shard: {other}")
    for name, sha, nb, nl, mtime in VOL.findall(vt):
        vol[shard_of(name)] = {"name": name, "sha": sha, "bytes": int(nb), "lines": int(nl), "mtime": mtime}
    if sorted(k for k in vol if k is not None) != list(range(N)) or None in vol:
        bad.append(f"VOLUME lines for shards {sorted(str(k) for k in vol)}, need 0..{N - 1} once each")
    side = {}
    for name, sha, nb, mtime, body in SIDE.findall(vt):
        raw = body.encode()
        if hashlib.sha256(raw).hexdigest() != sha and hashlib.sha256(raw[:-1]).hexdigest() != sha:
            bad.append(f"sidecar {name}: body sha256 differs from its SIDECAR line")
        try:
            side[shard_of(name)] = {"cfg": json.loads(body), "mtime": mtime}
        except ValueError:
            bad.append(f"sidecar {name}: not JSON")
    if sorted(k for k in side if k is not None) != list(range(N)):
        bad.append(f"SIDECAR blocks for shards {sorted(str(k) for k in side)}, need 0..{N - 1} once each")
    logs = [f for f in sorted(glob.glob(os.path.join(cell_dir, "*.log")))
            if os.path.abspath(f) != os.path.abspath(volume_log)]
    saved, pins, cfgs, ckpts, tseeds = {}, set(), {}, set(), set()
    for f in logs:
        t = open(f, encoding="utf-8").read()
        blocks = FILE.findall(t)
        if len(blocks) != 1 or shard_of(blocks[0][0]) is None:
            bad.append(f"{os.path.basename(f)}: {len(blocks)} records blocks, need one shard block")
            continue
        name, sha, nb, nl, body = blocks[0]
        i = shard_of(name)
        if i in saved:
            bad.append(f"shard {i}: two saved pod logs")
        if hashlib.sha256(body.encode()).hexdigest() != sha:
            bad.append(f"{os.path.basename(f)}: body sha256 differs from its FILE line")
        saved[i] = {"name": name, "sha": sha, "bytes": int(nb), "lines": int(nl), "log": os.path.basename(f)}
        for ln in body.split("\n"):
            if ln.strip():
                r = json.loads(ln)
                ckpts.add(str(r.get("checkpoint")).rstrip("/"))
                tseeds.add(r.get("train_seed"))
        pins |= set(re.findall(r"^=== MODEL (\w+)", t, re.M))
        rc = [json.loads(s) for s in RUNCFG.findall(t)]
        if len(rc) != 1:
            bad.append(f"{os.path.basename(f)}: {len(rc)} run config lines, need 1")
        else:
            cfgs[i] = rc[0]
    need = [i for i in range(N) if i not in want]
    if sorted(saved) != need:
        bad.append(f"saved pod logs hold shards {sorted(saved)}, need {need}")
    agree = 0
    for i in sorted(saved):
        v = vol.get(i)
        if v is None:
            continue
        s = saved[i]
        diff = [k for k in ("name", "sha", "bytes", "lines") if s[k] != v[k]]
        if diff:
            bad.append(f"shard {i}: the volume file differs from what the pod printed in {diff} "
                       f"(pod {s['sha'][:12]} {s['bytes']} B {s['lines']} lines; volume {v['sha'][:12]} {v['bytes']} B "
                       f"{v['lines']} lines)")
        else:
            agree += 1
        if i in side and i in cfgs and side[i]["cfg"] != cfgs[i]:
            bad.append(f"shard {i}: the sidecar on the volume differs from the run config line of its pod log")
    if len(ckpts) != 1 or len(tseeds) != 1:
        bad.append(f"the saved shards' rows carry checkpoints {sorted(ckpts)} and train seeds {sorted(str(s) for s in tseeds)}, "
                   f"need one of each")
    if len(pins) != 1:
        bad.append(f"model pins in the saved pod logs: {sorted(pins)}, need one")
    vm = VMODEL.findall(vt)
    if len(vm) != 1:
        bad.append(f"{len(vm)} VOLUME-MODEL lines, need 1")
    elif len(pins) == 1 and vm[0][0] != next(iter(pins)):
        bad.append(f"the model file on the volume has sha256 {vm[0][0][:12]}, the pods loaded {next(iter(pins))[:12]}")
    ref = cfgs[min(cfgs)] if cfgs else None
    blocks = {shard_of(m[0]): m for m in FILE.findall(vt)}
    if vt.count("=== FILE ") != len(blocks) or sorted(blocks) != sorted(want):
        bad.append(f"the volume log prints shards {sorted(str(k) for k in blocks)} in full, need {sorted(want)}")
    if "[errors] no .errors.jsonl" not in vt:
        bad.append("the volume log has no '[errors] no .errors.jsonl' line")
    rows_of = {}
    for i in sorted(k for k in blocks if k in want):
        name, sha, nb, nl, body = blocks[i]
        raw = body.encode()
        v = vol.get(i, {})
        if hashlib.sha256(raw).hexdigest() != sha or len(raw) != int(nb) or sha != v.get("sha"):
            bad.append(f"shard {i}: the printed body does not match its FILE line or its VOLUME line")
        rows = [json.loads(ln) for ln in body.split("\n") if ln.strip()]
        rows_of[i] = len(rows)
        if len(rows) != int(nl):
            bad.append(f"shard {i}: {len(rows)} rows, its FILE line says {nl}")
        if len(rows) != expect_rows[i]:
            bad.append(f"shard {i}: {len(rows)} rows, the full shard has {expect_rows[i]}")
        keys = [(r.get("suite"), r.get("episode_id"), r.get("eval_seed")) for r in rows]
        if len(keys) != len(set(keys)):
            bad.append(f"shard {i}: {len(keys) - len(set(keys))} duplicated (suite, episode, eval seed) keys")
        if any(r.get("error") for r in rows):
            bad.append(f"shard {i}: rows with an error field")
        got_ck = {str(r.get("checkpoint")).rstrip("/") for r in rows}
        got_ts = {r.get("train_seed") for r in rows}
        if got_ck != ckpts:
            bad.append(f"shard {i}: rows carry checkpoint {sorted(got_ck)}, the saved shards' rows carry {sorted(ckpts)}")
        if got_ts != tseeds:
            bad.append(f"shard {i}: rows carry train seed {sorted(str(s) for s in got_ts)}, the saved shards' rows carry "
                       f"{sorted(str(s) for s in tseeds)}")
        if ref is not None:
            if {r.get("t_d") for r in rows} != {ref.get("t_d")}:
                bad.append(f"shard {i}: rows carry t_d {sorted({str(r.get('t_d')) for r in rows})}, the cell is t_d {ref.get('t_d')}")
            if {r.get("config") for r in rows} != {ref.get("config")}:
                bad.append(f"shard {i}: rows of config {sorted({str(r.get('config')) for r in rows})}")
            seeds = {int(s) for s in str(ref.get("eval_seeds", "")).split(",") if s}
            if not {int(r.get("eval_seed")) for r in rows} <= seeds:
                bad.append(f"shard {i}: an eval seed outside {sorted(seeds)}")
            want_cfg = dict(ref)
            want_cfg["shard"] = f"{i}/{N}"
            want_cfg["out"] = re.sub(r"shard\d+of", f"shard{i}of", str(ref.get("out")))
            got = side.get(i, {}).get("cfg")
            if got != want_cfg:
                d = sorted(k for k in set(want_cfg) | set(got or {}) if (got or {}).get(k) != want_cfg.get(k))
                bad.append(f"shard {i}: its sidecar differs from the saved shards' run config in {d}")
    for i in range(N):
        v = vol.get(i)
        if v:
            src = "volume" if i in want else "pod log"
            notes.append(f"shard {i}: {v['lines']} lines, sha256 {v['sha'][:12]}, volume mtime {v['mtime']}, "
                         f"sidecar mtime {side.get(i, {}).get('mtime')}, records read from the {src}")
    if vm:
        notes.append(f"model file on the volume: sha256 {vm[0][0][:12]}, {vm[0][1]} bytes, mtime {vm[0][2]}, {vm[0][3]}")
    return bad, notes, agree, len(saved), rows_of


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--cell-dir", required=True)
    p.add_argument("--volume-log", required=True)
    p.add_argument("--expect-rows", required=True, help="shard:rows of each shard read from the volume, e.g. 7:1881,13:1880")
    a = p.parse_args(argv)
    expect_rows = {int(k): int(v) for k, v in (x.split(":") for x in a.expect_rows.split(","))}
    want = sorted(expect_rows)
    bad, notes, agree, nsaved, rows_of = check(a.cell_dir, a.volume_log, expect_rows)
    for n in notes:
        print(n)
    print(f"saved shards whose volume file equals what the pod printed: {agree} of {nsaved}")
    if bad:
        for b in bad:
            print("DIFFERENCE:", b)
        print("VOLUME READ CHECK FAILED: nothing is counted from this cell")
        return 1
    print(f"VOLUME READ CHECK PASSED: shards {want} are taken from the volume ({rows_of})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

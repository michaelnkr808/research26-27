"""Helpers for split_check.sh, the in-pod driver of the two-card check (experiments/2026-12-02-full-depth-sizing/PLAN.md,
amendment 2026-12-10, sections 3 and 5; RUN-two-card-check.md in this folder). Every subcommand reads files the src
scripts wrote and writes one JSON; none changes a src file or trains anything.

  cards           --devices cuda:0,cuda:1 --out F        name and torch total of each card; exit 21 if they differ
  resume-compare  --resumed R --reference U --verdict V --out F
                  the harness resume: the steps after loading one saved state, split (R) against one card (U), by
                  part 1's loss rule (F from the part 1 verdict V), from the two record.json files only
  model-check     --model-pt M [--ckpt C] --device D --out F
                  M through the model part of rollout.Policy.load (lines 300 to 302: build_model from M's config, then
                  load_state_dict, strict); with --ckpt every tensor of M bit-equal to C["model"]
  trainer-compare --straight S --resumed R --verdict V --step K --out F
                  pretrained_train.py resume across layouts: R's step K loss and parts by part 1's loss rule, R's
                  parameters by part 1's update rule, both against the straight run S; the start is rebuilt with
                  pretrained_train.build_and_init from S's config.json on S's device
  p2-report       --measure M --config C --gpu-csv G --timed-start T --sanity J --out F
                  part 2's figures per card from measure-<config>.json, GPU use per card over the timed steps
  p2-checks       --report R --config C --checks K        part 2's pass lines from the report, appended to K
  layout-checks   --records D --verdict V --steps N --resume-steps K --trainer T --split-devices X --split-layer L
                  --prefix P --checks K --out F
                  each part 1 run's layout from what the run recorded (record.json meta, the trainer's config.json and
                  config-resume-step2.json), the verdict's step count; pass lines appended to K; exit 4 if one fails
  gpu-summary     --csv G --start T0 --end T1             GPU use per card between two Unix times
  verdict-table   --verdict V [--top N]                   the worst tensors of a part 1 verdict, as text
  summary         --part P --checks K --res R --configs "a b"   the SUMMARY block of Job P

The re-check of 2026-12-14 (PLAN.md amendment of that date, sections 4 to 6 and 9; PART=recheck of split_check.sh):
  resume-compare  as above, with --pairs PAIRS instead of --verdict for the repeats arm (F of each scalar the largest
                  difference among the one-card pairs of pairs_rule.py's table, over its steps), or with neither for the
                  primary arm (F = 0: P3's loss, part and gradient-norm floors)
  trainer-compare as above, with --p3: no F, and the gradient norm judged by P3's floor too (the primary arm's legs)
  trainer-bitequal --runs D1 D2 [--steps 0,1] [--no-params] --out F
                  two trainer runs bit-equal in every computed scalar of history.jsonl (loss, each part, grad_norm, lr
                  and micro_batch of each step, or only --steps) and, without --no-params, in every key of model.pt
  trainer-start   --straight D --runs D1 .. D9 --out-start START.pt --out F
                  the --start file of pairs_rule.py trainer: the 463 trained tensors rebuilt with
                  pretrained_train.build_and_init from D's config.json on its device, their sha256 in parameter order,
                  and, per run, whether the start_params_sha256 the run wrote into its load.json (--start-hash) equals
                  it (start_match_shown; the hard item; a missing value or a mismatch fails it)
  recheck-layouts --records D --steps N --resume-steps K --runs "A1 S1 .." --trainer T --trainer-runs "T1 a b .."
                  --split-devices X --split-layer L --prefix P --checks K --out F
                  each run's layout from what it recorded (names: A*, R*one, W one card; S*, R*split split; trainer
                  T* straight one card, a* split then one card, b* one card then split); exit 4 if one fails
  dry-fault       --kind p2|hard|scale|start --record DIR
                  SPLIT_CHECK_DRY_RUN=1 only: p2 moves one gradient element of DIR by one unit in the last place and
                  rewrites its sha256 (S1 and S2 then differ, inside P3's floors); hard changes DIR's step-1 batch hash
                  (a hard item fails); scale multiplies one gradient tensor of DIR by 1.01 and rewrites its sha256;
                  start changes the start_params_sha256 in the trainer run folder DIR's load.json
  recheck-summary --checks K --res R --configs "a b" --out-json F --out-text T
                  the re-check's verdict (Outcomes (a) to (e), Sign-off 12 option (ii) and 13) and its SUMMARY text
"""

import argparse
import datetime
import json
import math
import sys
from pathlib import Path

LOSS_FLOOR, UPDATE_FLOOR, FACTOR, UPDATE_DEN_FLOOR = 1e-6, 1e-3, 2.0, 1e-10
FIT_FRACTION = 0.9
MARGIN_FLAG_BYTES = 1.5e9


def _write(path, obj):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def _load(path):
    return json.loads(Path(path).read_text())


def _refuse_non_finite(named):
    """named: [(run, [what is non-finite, ...])]. Raises ValueError naming every run that holds a non-finite value and
    every run that holds none; the tool then exits nonzero and writes nothing."""
    bad = [(n, b) for n, b in named if b]
    if bad:
        held = "; ".join(f"{n}: {b[0]}" + (f" and {len(b) - 1} more" if len(b) > 1 else "") for n, b in bad)
        clean = ", ".join(n for n, b in named if not b) or "none"
        raise ValueError(f"non-finite values; the runs are not compared. Runs holding one: {held}. "
                         f"Runs with none: {clean}")


def _history_non_finite(hist):
    return [f"step index {s} {k} is {v}" for s, h in sorted(hist.items()) for k, v in _history_computed(h).items()
            if isinstance(v, float) and not math.isfinite(v)]


def _f_scalars(verdict):
    """F per scalar quantity of a part 1 verdict, the largest over its steps; {} without a verdict."""
    if not verdict:
        return {}
    return {q: max(v["F_by_step"]) if v.get("F_by_step") else 0.0
            for q, v in verdict["quantities"].items() if "F_by_step" in v}


def cmd_cards(a):
    import torch
    devs = [d.strip() for d in a.devices.split(",")]
    cards = []
    for d in devs:
        p = torch.cuda.get_device_properties(torch.device(d))
        cards.append({"device": d, "name": p.name, "total_memory_bytes": int(p.total_memory),
                      "line_bytes": FIT_FRACTION * int(p.total_memory)})
    same = len(cards) == 2 and cards[0]["name"] == cards[1]["name"]
    out = {"visible": torch.cuda.device_count(), "cards": cards, "same_name": same}
    _write(a.out, out)
    for c in cards:
        print(f"[cards] {c['device']}: {c['name']}, torch total {c['total_memory_bytes']} B, 0.9 line "
              f"{c['line_bytes']:.0f} B")
    return 0 if same else 21


def _record_path(p):
    p = Path(p)
    return p / "record.json" if p.is_dir() else p


def _scalar_rows(steps):
    rows = []
    for s in steps:
        r = {"loss": s["loss"], "grad_norm_pre_clip": s["grad_norm_pre_clip"]}
        r.update({f"parts/{k}": v for k, v in s["parts"].items()})
        rows.append(r)
    return rows


def _f_pairs(pairs):
    """F per scalar quantity from a pairs_rule.py table: the largest absolute difference among the one-card pairs
    (both runs inside the first n_reference), over its steps."""
    k = pairs["n_reference"]
    idx = [i for i, (x, y) in enumerate(pairs["pairs"]) if x < k and y < k]
    return {q: max(max(rows[i]) for i in idx) for q, rows in pairs["scalars"]["abs_diff"].items()}


def cmd_resume_compare(a):
    import step_records as SR
    rr, ru = _load(_record_path(a.resumed)), _load(_record_path(a.reference))
    _refuse_non_finite([(str(p), [f"step {s} {q} is {v}" for s, q, v in SR.non_finite(rec)])
                        for p, rec in ((a.resumed, rr), (a.reference, ru))])
    if a.pairs:
        f = _f_pairs(_load(a.pairs))
    else:
        f = _f_scalars(_load(a.verdict) if a.verdict and Path(a.verdict).exists() else None)
    sr, su = _scalar_rows(rr["steps"]), _scalar_rows(ru["steps"])
    n = min(len(sr), len(su))
    per = []
    ok = n > 0 and len(sr) == len(su)
    for i in range(n):
        row = {"step_after_resume": i + 1}
        for q in su[i]:
            d = abs(sr[i][q] - su[i][q])
            scale = abs(su[i]["grad_norm_pre_clip"] if q == "grad_norm_pre_clip" else su[i]["loss"])
            rule = max(FACTOR * f.get(q, 0.0), LOSS_FLOOR * scale)
            row[q] = {"resumed": sr[i][q], "reference": su[i][q], "D": d, "F": f.get(q, 0.0), "rule": rule,
                      "pass": d <= rule}
            ok = ok and d <= rule
        per.append(row)
    hashes = {"start": rr["meta"].get("start_params_sha256") == ru["meta"].get("start_params_sha256")
              and rr["meta"].get("start_params_sha256") is not None,
              "batch": [x["batch_sha256"] == y["batch_sha256"] for x, y in zip(rr["steps"], ru["steps"])],
              "draws": [x["draws_sha256"] == y["draws_sha256"] for x, y in zip(rr["steps"], ru["steps"])]}
    ok = ok and hashes["start"] and all(hashes["batch"]) and all(hashes["draws"])
    out = {"resumed": str(a.resumed), "reference": str(a.reference), "layouts": [rr["meta"]["layout"], ru["meta"]["layout"]],
           "state_file": [rr["meta"].get("state_file"), ru["meta"].get("state_file")],
           "rule": "D <= max(2 x F, 1e-6 x |reference|) per step; F from the part 1 verdict, largest over its steps; "
                   "the gradient norm on its own scale",
           "F_source": (f"{a.pairs}: the largest difference among the one-card pairs" if a.pairs
                        else (str(a.verdict) if f else "no verdict: F taken as 0 (P3's floors)")),
           "steps": per, "hashes": hashes,
           "clip_active": {"resumed": [s["clip_active"] for s in rr["steps"]],
                           "reference": [s["clip_active"] for s in ru["steps"]]},
           "pass": ok}
    _write(a.out, out)
    print(f"[resume-compare] {out['layouts'][0]} against {out['layouts'][1]} from {rr['meta'].get('state_file')}: "
          f"{n} step(s), {'pass' if ok else 'FAIL'}")
    return 0


def cmd_model_check(a):
    import torch
    import proxy_wam as P
    ck = torch.load(a.model_pt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = P.build_model(cfg["in_dim"], a.device, **cfg["model_kw"])
    res = model.load_state_dict(ck["model"], strict=False)
    missing, unexpected = list(res.missing_keys), list(res.unexpected_keys)
    strict_ok = True
    try:
        model.load_state_dict(ck["model"])
    except RuntimeError as e:
        strict_ok = False
        print(f"[model-check] strict load failed: {str(e)[:500]}")
    sd = model.state_dict()
    roundtrip = [k for k in ck["model"] if k in sd and not torch.equal(sd[k].cpu(), ck["model"][k].cpu())]
    out = {"model_pt": str(a.model_pt), "device": a.device, "path": "rollout.Policy.load lines 300 to 302 (build_model "
           "from the file's config, load_state_dict strict), without the featurizer", "in_dim": cfg["in_dim"],
           "model_kw": cfg["model_kw"], "n_tensors": len(ck["model"]), "missing_keys": missing,
           "unexpected_keys": unexpected, "strict_load_ok": strict_ok, "loaded_not_equal_to_file": roundtrip}
    ok = strict_ok and not missing and not unexpected and not roundtrip
    if a.ckpt:
        st = torch.load(a.ckpt, map_location="cpu", mmap=True, weights_only=False)["model"]
        diff = sorted(set(st) ^ set(ck["model"]))
        neq = [k for k in ck["model"] if k in st and not (st[k].dtype == ck["model"][k].dtype
                                                           and tuple(st[k].shape) == tuple(ck["model"][k].shape)
                                                           and torch.equal(st[k].cpu(), ck["model"][k].cpu()))]
        out.update(ckpt=str(a.ckpt), keys_only_in_one=diff, not_bit_equal_to_ckpt=neq)
        ok = ok and not diff and not neq
    out["pass"] = ok
    _write(a.out, out)
    print(f"[model-check] {a.model_pt}: {len(ck['model'])} tensors, missing {len(missing)}, unexpected "
          f"{len(unexpected)}, strict {strict_ok}" + (f", against {a.ckpt}: keys in one only "
          f"{len(out['keys_only_in_one'])}, not bit-equal {len(out['not_bit_equal_to_ckpt'])}" if a.ckpt else "")
          + f": {'pass' if ok else 'FAIL'}")
    return 0


def _rebuild_start(cfg):
    import proxy_wam as P
    import pretrained_train as T
    argv = ["--feats", cfg["feats"], "--t5", cfg["t5"], "--suites", cfg["suites"], "--config", cfg["config"],
            "--wan-dir", cfg["wan_dir"], "--keep", ",".join(str(k) for k in cfg["keep"]), "--seed", str(cfg["seed"]),
            "--hidden", str(cfg["hidden"]), "--action-hidden", str(cfg["action_hidden"]), "--heads", str(cfg["heads"]),
            "--head-dim", str(cfg["head_dim"]), "--device", cfg["device"], "--out", "unused"]
    if cfg.get("action_mask"):
        argv += ["--action-mask", cfg["action_mask"]]
    args = T.parser().parse_args(argv)
    data = P.Data(args.feats, args.suites.split(","), P.config_sources(args.config), args.t5)
    model, _ = T.build_and_init(data, args, args.device, lambda m: print(f"[trainer-compare] {m}", flush=True))
    return {n: p.detach().float().cpu() for n, p in model.named_parameters()}


def _record_layout_row(name, rec, want, split_layer, devices, n_steps):
    meta = rec["meta"]
    sp = meta.get("split")
    got_split = None if sp is None else {"layer": sp.get("layer"), "devices": sp.get("devices")}
    want_split = {"layer": split_layer, "devices": devices} if want == "split" else None
    ok = meta.get("layout") == want and got_split == want_split and len(rec["steps"]) == n_steps
    return {"run": name, "layout_wanted": want, "layout_recorded": meta.get("layout"), "split_recorded": got_split,
            "split_wanted": want_split, "steps_recorded": len(rec["steps"]), "steps_wanted": n_steps,
            "state_file": meta.get("state_file"), "pass": ok}


def _trainer_layout_row(path, want_split, devices, split_layer):
    p = Path(path)
    if not p.exists():
        return {"file": str(p), "pass": False, "note": "missing"}
    cfg = _load(p)
    got = ({"split_devices": cfg.get("split_devices"), "split_layer": cfg.get("split_layer")}
           if ("split_devices" in cfg or "split_layer" in cfg) else None)
    want = {"split_devices": devices, "split_layer": split_layer} if want_split else None
    return {"file": str(p), "split_recorded": got, "split_wanted": want, "pass": got == want}


def cmd_layout_checks(a):
    devices = [d.strip() for d in a.split_devices.split(",")]
    rec = Path(a.records)
    plan = [("A1", "one card", a.steps), ("A2", "one card", a.steps), ("A3", "one card", a.steps),
            ("S1", "split", a.steps), ("S2", "split", a.steps),
            ("RA1split", "split", a.resume_steps), ("RA1one", "one card", a.resume_steps),
            ("RS1split", "split", a.resume_steps), ("RS1one", "one card", a.resume_steps)]
    runs = []
    for name, want, n in plan:
        f = rec / f"{name}-record.json"
        if not f.exists():
            runs.append({"run": name, "layout_wanted": want, "pass": False, "note": "no record.json"})
            continue
        row = _record_layout_row(name, _load(f), want, a.split_layer, devices, n)
        if name.startswith("R"):
            st = name[1:3]
            row["state_from"] = f"/rs{st}/"
            row["pass"] = row["pass"] and f"/rs{st}/" in (row["state_file"] or "")
        runs.append(row)
    v = _load(a.verdict) if Path(a.verdict).exists() else None
    vsteps = v.get("steps") if v else None
    tr = Path(a.trainer)
    trainer = [_trainer_layout_row(tr / "straight" / "config.json", False, a.split_devices, a.split_layer),
               _trainer_layout_row(tr / "a" / "config.json", True, a.split_devices, a.split_layer),
               _trainer_layout_row(tr / "a" / "config-resume-step2.json", False, a.split_devices, a.split_layer),
               _trainer_layout_row(tr / "b" / "config.json", False, a.split_devices, a.split_layer),
               _trainer_layout_row(tr / "b" / "config-resume-step2.json", True, a.split_devices, a.split_layer)]
    rows = [(f"{a.prefix}-layouts", all(r["pass"] for r in runs),
             "each record's own meta: A1 A2 A3 and RA1one RS1one one card, S1 S2 and RA1split RS1split split at "
             f"layer {a.split_layer} on {a.split_devices}; {a.steps} steps (resume runs {a.resume_steps}); "
             "resume runs from the saved state"),
            (f"{a.prefix}-verdict-steps", vsteps == a.steps, f"the verdict compared {vsteps} steps, {a.steps} wanted"),
            (f"{a.prefix}-trainer-layouts", all(r["pass"] for r in trainer),
             "the trainer's own configs: straight one card; leg a split then one card; leg b one card then split")]
    _write(a.out, {"records": runs, "verdict_steps": vsteps, "verdict_steps_wanted": a.steps, "trainer": trainer,
                   "pass": all(ok for _, ok, _ in rows)})
    with open(a.checks, "a") as f:
        for name, ok, what in rows:
            f.write(f"{name} {'pass' if ok else 'fail'} {what}\n")
            print(f"[check] {name}: {'pass' if ok else 'fail'} {what}")
    return 0 if all(ok for _, ok, _ in rows) else 4


def cmd_trainer_compare(a):
    import torch
    import pretrained_train as T
    import step_records as SR
    sdir, rdir = Path(a.straight), Path(a.resumed)
    verdict = None if a.p3 else (_load(a.verdict) if a.verdict and Path(a.verdict).exists() else None)
    f = _f_scalars(verdict)
    hs = {h["step"]: h for h in T.read_history(sdir / "history.jsonl")}
    hr = {h["step"]: h for h in T.read_history(rdir / "history.jsonl")}
    _refuse_non_finite([(str(sdir), _history_non_finite(hs)), (str(rdir), _history_non_finite(hr))])
    resumed_at = sorted(int(p.stem.replace("config-resume-step", "")) for p in rdir.glob("config-resume-step*.json"))
    steps = []
    ok = a.step in hs and a.step in hr and resumed_at == [a.step]
    for s in sorted(set(hs) & set(hr)):
        row = {"step_index": s, "step_number": s + 1}
        keys = ["loss"] + sorted(k for k in hs[s] if k.startswith("loss/")) + ["grad_norm"]
        for k in keys:
            q = "grad_norm_pre_clip" if k == "grad_norm" else ("loss" if k == "loss" else "parts/" + k[5:])
            d = abs(hr[s][k] - hs[s][k])
            scale = abs(hs[s]["grad_norm"] if k == "grad_norm" else hs[s]["loss"])
            rule = max(FACTOR * f.get(q, 0.0), LOSS_FLOOR * scale)
            row[k] = {"resumed": hr[s][k], "straight": hs[s][k], "D": d, "F": f.get(q, 0.0), "rule": rule,
                      "pass": d <= rule}
        judged = s == a.step
        row["judged"] = judged
        if judged:
            ok = ok and all(v["pass"] for k, v in row.items() if isinstance(v, dict) and (a.p3 or k != "grad_norm"))
        steps.append(row)
    ms = torch.load(sdir / "model.pt", map_location="cpu", mmap=True, weights_only=False)["model"]
    mr = torch.load(rdir / "model.pt", map_location="cpu", mmap=True, weights_only=False)["model"]
    start = _rebuild_start(_load(sdir / "config.json"))
    fu = ({k: v["F"] for k, v in verdict["quantities"]["update"]["per_tensor"].items()} if verdict else {})
    per, bit_equal = {}, 0
    params = set(start)
    buffers = sorted(set(ms) - params)
    buffers_differ = [k for k in buffers if k not in mr or not torch.equal(ms[k], mr[k])]
    if set(ms) != set(mr) or not params <= set(ms) or buffers_differ:
        ok = False
    for name in sorted(set(ms) & set(start)):
        us, ur = ms[name].float() - start[name], mr[name].float() - start[name]
        rel = SR.rel_l2(ur, us, UPDATE_DEN_FLOOR)
        rule = max(FACTOR * fu.get(name, 0.0), UPDATE_FLOOR)
        same = bool(torch.equal(ms[name], mr[name]))
        bit_equal += same
        per[name] = {"rel_l2": rel, "F": fu.get(name, 0.0), "rule": rule, "pass": rel <= rule, "bit_equal": same,
                     "max_abs_param_diff": float((ms[name].double() - mr[name].double()).abs().max())}
    failing = sorted(k for k, v in per.items() if not v["pass"])
    ok = ok and bool(per) and not failing
    worst = sorted(per.items(), key=lambda kv: -(kv[1]["rel_l2"] / kv[1]["rule"]))[:10]
    out = {"straight": str(sdir), "resumed": str(rdir), "resumed_at_steps": resumed_at, "judged_step_index": a.step,
           "loss_rule": ("P3 (re-check primary arm): D <= 1e-6 x |straight loss| for the loss and each part, and "
                         "D <= 1e-6 x the straight run's gradient norm, at the judged step; no F" if a.p3 else
                         "D <= max(2 x F, 1e-6 x |straight|) for the loss and each part at the judged step; F from the "
                         "part 1 verdict, largest over its steps; the gradient norm is reported, not judged"),
           "update_rule": "||u_resumed - u_straight|| / max(||u_straight||, 1e-10 x sqrt(numel)) <= max(2 x F, 1e-3), "
                          "u = parameters after the run minus the start; F per tensor from the part 1 verdict",
           "start": "rebuilt with pretrained_train.build_and_init from the straight run's config.json on its device",
           "F_source": "P3: F taken as 0" if a.p3 else (str(a.verdict) if verdict else "no verdict: F taken as 0"),
           "steps": steps,
           "keys_equal": set(ms) == set(mr), "parameters_missing_from_model_pt": sorted(params - set(ms)),
           "buffers": buffers, "buffers_not_bit_equal": buffers_differ,
           "update": {"per_tensor": per, "failing": failing, "n_tensors": len(per), "bit_equal_tensors": bit_equal,
                      "worst": [{"tensor": k, **v} for k, v in worst]},
           "pass": ok}
    _write(a.out, out)
    print(f"[trainer-compare] {rdir.name} against {sdir.name}: resumed at {resumed_at}, step {a.step + 1} "
          f"{'pass' if all(r.get('loss', {}).get('pass', False) for r in steps if r['judged']) else 'FAIL'}, "
          f"parameters {len(per) - len(failing)} of {len(per)} tensors within the rule ({bit_equal} bit-equal): "
          f"{'pass' if ok else 'FAIL'}")
    return 0


def _parse_ts(s):
    s = s.strip()
    for fmt in ("%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.datetime.strptime(s, fmt).replace(tzinfo=datetime.timezone.utc).timestamp()
        except ValueError:
            pass
    return None


def gpu_samples(csv):
    """(epoch, index, util %, memory MiB) from the sampler's lines 'timestamp, index, util %, memory MiB'."""
    out = []
    if not csv or not Path(csv).exists():
        return out
    for line in Path(csv).read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        t = _parse_ts(parts[0])
        try:
            idx, util = int(parts[1]), float(parts[2].replace("%", "").strip())
            mem = float(parts[3].replace("MiB", "").strip())
        except ValueError:
            continue
        if t is not None:
            out.append((t, idx, util, mem))
    return out


def gpu_window(samples, start, end):
    by = {}
    for t, i, u, m in samples:
        if start <= t <= end:
            by.setdefault(i, []).append(u)
    res = {}
    for i, us in sorted(by.items()):
        mean = sum(us) / len(us)
        band = "clear (at least 50%)" if mean >= 50 else ("near the line (40 to 50%)" if mean >= 40 else "under 40%")
        res[str(i)] = {"samples": len(us), "mean_percent": mean, "min_percent": min(us), "max_percent": max(us),
                       "band": band}
    return res


def cmd_gpu_summary(a):
    s = gpu_samples(a.csv)
    out = gpu_window(s, a.start, a.end)
    print(json.dumps(out))
    return 0


def cmd_p2_report(a):
    m = _load(a.measure)
    fpc = m.get("fit_per_card") or {}
    by_m = fpc.get("by_m") or {}
    fit = {}
    for k, v in by_m.items():
        fit[str(k)] = {"peak_reserved_bytes": v["peak_reserved_bytes"], "line_bytes": v["line_bytes"],
                       "margin_gb": [x / 1e9 for x in v["margin_bytes"]],
                       "at_risk_under_1_5_gb": [0 <= x < MARGIN_FLAG_BYTES for x in v["margin_bytes"]],
                       "above_line": v["above_line"], "global_batch_oom": v["global_batch_oom"], "fits": v["fits"]}
    opt = [{"m": o.get("m"), "outcome": o.get("outcome"),
            "sec_per_opt_step_mean": (o.get("sec_per_opt_step") or {}).get("mean"),
            "peak_reserved_bytes_by_device": o.get("peak_reserved_bytes_by_device"),
            "placement_on_plan": (o.get("placement") or {}).get("all_once_per_forward_on_plan"),
            "params_per_card": o.get("params_per_card"), "tensors_off_plan": o.get("tensors_off_plan")}
           for o in m.get("optimizer_steps", [])]
    sweep = [{"m": r.get("m"), "outcome": r.get("outcome"), "peak_reserved_bytes_by_device":
              r.get("peak_reserved_bytes_by_device"), "full_step_peak_reserved_bytes_by_device":
              r.get("full_step_peak_reserved_bytes_by_device"), "split_cards": r.get("split_cards")}
             for r in m.get("rows", [])]
    lr = m.get("long_run") or {}
    sps = lr.get("sec_per_opt_step") or {}
    timed = sps.get("timed") or []
    asm = (lr.get("host_assembly_s_per_step") or {}).get("median") or 0.0
    gpu = {"note": "no timed steps or no start time"}
    t0 = None
    if a.timed_start and Path(a.timed_start).exists() and Path(a.timed_start).read_text().strip():
        t0 = float(Path(a.timed_start).read_text().split()[0])
    if t0 is not None and timed:
        t1 = t0 + sum(timed) + len(timed) * asm
        samples = gpu_samples(a.gpu_csv)
        gpu = {"window_unix": [t0, t1], "window_s": t1 - t0,
               "window_rule": "from the '[longrun] step 1/' line (the end of the warm-up step) for the sum of the timed "
                              "step times plus the median host assembly time per step",
               "source": "nvidia-smi in the pod, every 5 s (utilization.gpu); DCGM is read from Prometheus by the "
                         "session (RUN-two-card-check.md)",
               "samples_in_file": len(samples), "per_card": gpu_window(samples, t0, t1)}
    ppc = lr.get("params_per_card")
    expected = [int(x) for x in a.expect_params_per_card.split(",")] if a.expect_params_per_card else None
    sanity = _load(a.sanity) if a.sanity and Path(a.sanity).exists() else None
    out = {"config": a.config, "measure": str(a.measure), "split": m.get("split"),
           "cards": (sweep[0]["split_cards"] if sweep else None), "sweep": sweep, "sweep_stopped": m.get("sweep_stopped"),
           "fit_per_card": fit, "largest_m_that_fits_both_cards": fpc.get("largest_m_that_fits"),
           "optimizer_steps": opt,
           "long_run": {"m": lr.get("m"), "outcome": lr.get("outcome"), "long_steps_run": lr.get("long_steps_run"),
                        "stopped_by_budget": lr.get("stopped_by_budget"),
                        "sec_per_opt_step": {k: sps.get(k) for k in ("mean", "median", "min", "max")},
                        "peak_reserved_after_each_step_by_device_last":
                            (lr.get("peak_reserved_after_each_step_by_device") or [None])[-1],
                        "placement_on_plan": (lr.get("placement") or {}).get("all_once_per_forward_on_plan"),
                        "params_per_card": ppc, "tensors_off_plan": lr.get("tensors_off_plan"),
                        "checkpoint": {k: (lr.get("checkpoint") or {}).get(k) for k in
                                       ("dir", "ckpt_write_s", "ckpt_bytes", "model_write_s", "model_bytes", "kept")}},
           "params_per_card_expected": expected,
           "params_per_card_equal_expected": ([int(x) for x in ppc] == expected) if (ppc is not None and expected) else None,
           "first_batch_loss": (sanity or {}).get("loss_at_start") if sanity else None,
           "extras": m.get("extras"), "gpu_utilization_timed_steps": gpu,
           "complete": bool(m.get("rows")) and lr.get("outcome") == "ok"}
    _write(a.out, out)
    print(f"[p2-report] {a.config}: largest m that fits on both cards {out['largest_m_that_fits_both_cards']}, "
          f"long run {out['long_run']['long_steps_run']} steps at m {out['long_run']['m']}, complete {out['complete']}")
    return 0


def cmd_p2_checks(a):
    r = _load(a.report)
    lr = r["long_run"]
    ck = lr.get("checkpoint") or {}
    rows = [(f"p2-{a.config}-complete", r["complete"], "sweep, global-batch steps and long run present, long run ok"),
            (f"p2-{a.config}-placement", lr["placement_on_plan"] is True and lr["tensors_off_plan"] == 0
             and all(o["placement_on_plan"] is True for o in r["optimizer_steps"] if o["outcome"] == "ok"),
             "each block and head once per forward on its planned card; no tensor off plan"),
            (f"p2-{a.config}-checkpoint", bool(ck.get("ckpt_bytes")) and bool(ck.get("model_bytes"))
             and ck.get("kept") is False, "checkpoint and model.pt written, timed and deleted")]
    if r["params_per_card_expected"] is not None:
        rows.append((f"p2-{a.config}-params-per-card", r["params_per_card_equal_expected"] is True,
                     f"against {r['params_per_card_expected']} (PLAN amendment 2026-12-10, section 2)"))
    with open(a.checks, "a") as f:
        for name, ok, what in rows:
            f.write(f"{name} {'pass' if ok else 'fail'} {what}\n")
            print(f"[check] {name}: {'pass' if ok else 'fail'} {what}")
    return 0


def cmd_verdict_table(a):
    v = _load(a.verdict)
    print(f"[verdict] overall {'PASS' if v['pass'] else 'FAIL'}; steps {v['steps']}; clip active in any run "
          f"{v['clip']['active_in_any_run']}")
    for q, x in v["quantities"].items():
        if "D_by_step" in x:
            print(f"[verdict] {q}: {'pass' if x['pass'] else 'FAIL'}; D by step {x['D_by_step']}; rule by step "
                  f"{x['rule_by_step']}; F by step {x['F_by_step']}")
        elif "per_tensor" in x:
            print(f"[verdict] {q}: {'pass' if x['pass'] else 'FAIL'}; {len(x['per_tensor'])} tensors, failing "
                  f"{len(x['failing'])}")
            ranked = sorted(x["per_tensor"].items(), key=lambda kv: -(kv[1]["D"] / kv[1]["rule"]
                                                                       if kv[1]["rule"] else math.inf))
            for name, t in ranked[:a.top]:
                print(f"[verdict]   {q} worst: {name}: D {t['D']:.3e}, F {t['F']:.3e}, rule {t['rule']:.3e}, "
                      f"{'pass' if t['pass'] else 'FAIL'}")
        else:
            print(f"[verdict] {q}: {x}")
    return 0


def cmd_summary(a):
    checks = []
    for line in Path(a.checks).read_text().splitlines() if Path(a.checks).exists() else []:
        parts = line.split(" ", 2)
        if len(parts) >= 2:
            checks.append((parts[0], parts[1], parts[2] if len(parts) > 2 else ""))
    configs = a.configs.split()
    res = Path(a.res)
    lines = [f"Job {a.part} (part {a.part}) of the two-card check"]
    p1_fail = {}
    if a.part == 1:
        for c in configs:
            mine = [x for x in checks if x[0].startswith(f"p1-{c}-")]
            bad = [x[0] for x in mine if x[1] != "pass"]
            if not mine or bad or not any(x[0] == f"p1-{c}-complete" and x[1] == "pass" for x in mine):
                p1_fail[c] = bad or ["part 1 did not run to its end"]
        if p1_fail:
            lines.insert(0, "PART 1 FAILED (decision item 1; Job 2 is not asked for): " +
                         "; ".join(f"{c}: {', '.join(v)}" for c, v in p1_fail.items()))
    pre = [x for x in checks if x[0].startswith("pre-") and x[1] != "pass"]
    if pre:
        lines.insert(0, "PREFLIGHT FAILED: " + ", ".join(x[0] for x in pre))
    for c in (configs if a.part == 1 else []):
        mine = [x for x in checks if x[0].startswith(f"p1-{c}-")]
        lines.append(f"part 1 {c}: {'FAIL' if c in p1_fail else 'PASS'} ({sum(x[1] == 'pass' for x in mine)} of "
                     f"{len(mine)} checks pass)")
        vf = res / "p1" / c / f"verdict-{c}.json"
        if vf.exists():
            v = _load(vf)
            lines.append(f"part 1 {c} verdict: {'PASS' if v['pass'] else 'FAIL'}; " +
                         ", ".join(f"{q} {'pass' if x['pass'] else 'FAIL'}" for q, x in v["quantities"].items()) +
                         f"; clip active in any run: {v['clip']['active_in_any_run']}")
    for c in (configs if a.part == 2 else []):
        rf = res / "p2" / c / f"p2-report-{c}.json"
        mine = [x for x in checks if x[0].startswith(f"p2-{c}-")]
        bad = [x[0] for x in mine if x[1] != "pass"]
        if not rf.exists():
            lines.append(f"part 2 {c}: FAILED, no report ({', '.join(bad) or 'did not run'})")
            continue
        r = _load(rf)
        lines.append(f"part 2 {c}: {'complete' if r['complete'] and not bad else 'FAILED (' + ', '.join(bad) + ')'}; "
                     f"largest m that fits on both cards: {r['largest_m_that_fits_both_cards']}")
        for m, v in sorted(r["fit_per_card"].items(), key=lambda kv: int(kv[0])):
            lines.append(f"part 2 {c} m={m}: peak reserved per card {v['peak_reserved_bytes']} B, margin per card "
                         f"{[round(x, 2) for x in v['margin_gb']]} GB, fits {v['fits']}"
                         + (" (margin under 1.5 GB on a card: at risk)" if any(v["at_risk_under_1_5_gb"]) else ""))
        for o in r["optimizer_steps"]:
            lines.append(f"part 2 {c} global-batch step m={o['m']}: {o['outcome']}, {o['sec_per_opt_step_mean']} s, "
                         f"placement on plan {o['placement_on_plan']}")
        lr = r["long_run"]
        lines.append(f"part 2 {c} long run: m={lr['m']}, {lr['long_steps_run']} timed steps (budget stop "
                     f"{lr['stopped_by_budget']}), s/step {lr['sec_per_opt_step']}, checkpoint "
                     f"{lr['checkpoint']}, params per card {lr['params_per_card']}"
                     + (f" (expected {r['params_per_card_expected']}: equal "
                        f"{r['params_per_card_equal_expected']})" if r["params_per_card_expected"] else ""))
        g = r["gpu_utilization_timed_steps"]
        lines.append(f"part 2 {c} GPU use per card over the timed steps (nvidia-smi in the pod): "
                     f"{g.get('per_card', g.get('note'))}")
    print("=== SUMMARY")
    for ln in lines:
        print(ln)
    print("=== END SUMMARY")
    return 0

HISTORY_KEYS_FIXED = ("loss", "grad_norm", "lr", "micro_batch")


def _history_computed(h):
    """The computed scalars of one history.jsonl record: loss, each loss/ part, grad_norm, lr and micro_batch (the
    step's times, data wait and memory peaks are measurements of the machine, not results, and are left out)."""
    return {k: h[k] for k in sorted(h) if k in HISTORY_KEYS_FIXED or k.startswith("loss/")}


def cmd_trainer_bitequal(a):
    import torch
    import pretrained_train as T
    runs = [Path(r) for r in a.runs]
    hist = [{h["step"]: h for h in T.read_history(r / "history.jsonl")} for r in runs]
    _refuse_non_finite([(str(r), _history_non_finite(h)) for r, h in zip(runs, hist)])
    steps = [int(s) for s in a.steps.split(",")] if a.steps else sorted(set(hist[0]) | set(hist[1]))
    diffs = []
    for s in steps:
        if s not in hist[0] or s not in hist[1]:
            diffs.append({"step_index": s, "quantity": "record", "values": [s in hist[0], s in hist[1]]})
            continue
        x, y = _history_computed(hist[0][s]), _history_computed(hist[1][s])
        for k in sorted(set(x) | set(y)):
            vx, vy = x.get(k), y.get(k)
            same = (vx is not None and vy is not None and float(vx).hex() == float(vy).hex())
            if not same:
                diffs.append({"step_index": s, "quantity": k, "values": [vx, vy]})
    out = {"runs": [str(r) for r in runs], "steps_compared": steps,
           "history_rule": "every computed scalar of each step (loss, each loss/ part, grad_norm, lr, micro_batch) "
                           "equal bit for bit (float.hex); times, data wait and memory peaks left out",
           "history_differs": diffs}
    ok = not diffs and bool(steps)
    if not a.no_params:
        ma, mb = (torch.load(r / "model.pt", map_location="cpu", mmap=True, weights_only=False)["model"] for r in runs)
        only = sorted(set(ma) ^ set(mb))
        neq = [k for k in ma if k in mb and not (ma[k].dtype == mb[k].dtype and tuple(ma[k].shape) == tuple(mb[k].shape)
                                                 and torch.equal(ma[k], mb[k]))]
        out.update(model_keys=len(ma), keys_only_in_one=only, params_not_bit_equal=neq)
        ok = ok and not only and not neq
    out["pass"] = ok
    _write(a.out, out)
    print(f"[trainer-bitequal] {runs[0].name} against {runs[1].name}: {len(diffs)} history scalars differ"
          + ("" if a.no_params else f", {len(out['params_not_bit_equal'])} model.pt keys differ")
          + f": {'EQUAL' if ok else 'DIFFERENT'}")
    return 0


def cmd_trainer_start(a):
    import torch
    import step_records as SR
    sdir = Path(a.straight)
    cfg = _load(sdir / "config.json")
    start = _rebuild_start(cfg)
    names = list(start)
    tmp = Path(str(a.out_start) + ".tmp")
    torch.save(start, tmp)
    tmp.replace(a.out_start)
    digest = SR.tensors_hash(start[n] for n in names)
    keys = ("config", "feats", "t5", "suites", "wan_dir", "keep", "seed", "hidden", "action_hidden", "heads",
            "head_dim", "device", "action_mask")
    runs = []
    for r in a.runs:
        rc = _load(Path(r) / "config.json") if (Path(r) / "config.json").exists() else None
        lj = Path(r) / "load.json"
        recorded = _load(lj).get("start_params_sha256") if lj.exists() else None
        state = "missing" if recorded is None else ("equal" if recorded == digest else "mismatch")
        runs.append({"run": str(r), "build_settings_equal": rc is not None and all(rc.get(k) == cfg.get(k) for k in keys),
                     "start_sha256_recorded_by_run": recorded, "start_sha256_equal": recorded == digest,
                     "state": state})
    shown = bool(runs) and all(x["start_sha256_equal"] for x in runs)
    out = {"straight": str(sdir), "start_file": str(a.out_start), "n_tensors": len(names),
           "start": "rebuilt with pretrained_train.build_and_init from the straight run's config.json on its device",
           "start_params_sha256": digest, "hash": "step_records.tensors_hash over the trained tensors in parameter "
                                                 "order (fp32, on the host)",
           "runs": runs, "start_match_shown": shown,
           "recorded_in": "each run's load.json, start_params_sha256 (pretrained_train.py --start-hash, written by the "
                          "fresh process; a resumed leg keeps its first half's)",
           "note": None if shown else "; ".join(f"{Path(x['run']).name}: {x['state']}" for x in runs
                                                if not x["start_sha256_equal"]),
           "pass": shown}
    _write(a.out, out)
    print(f"[trainer-start] {len(names)} tensors rebuilt from {sdir / 'config.json'}, sha256 {digest}; the start the "
          f"runs began from shown: {shown}")
    return 0


def _recheck_layout_want(name):
    if name.startswith("R"):
        return "split" if name.endswith("split") else "one card"
    return "split" if name.startswith("S") else "one card"


def cmd_recheck_layouts(a):
    devices = [d.strip() for d in a.split_devices.split(",")]
    rec = Path(a.records)
    runs = []
    for name in a.runs.split():
        f = rec / f"{name}-record.json"
        n = a.resume_steps if (name.startswith("R") or name == "W") else a.steps
        want = _recheck_layout_want(name)
        if not f.exists():
            runs.append({"run": name, "layout_wanted": want, "pass": False, "note": "no record.json"})
            continue
        row = _record_layout_row(name, _load(f), want, a.split_layer, devices, n)
        if name.startswith("R"):
            st = name[1:3]
            row["state_from"] = f"/rs{st}/"
            row["pass"] = row["pass"] and f"/rs{st}/" in (row["state_file"] or "")
        runs.append(row)
    tr = Path(a.trainer)
    trainer = []
    for name in a.trainer_runs.split():
        d = tr / name
        if name.startswith("T"):
            trainer.append(_trainer_layout_row(d / "config.json", False, a.split_devices, a.split_layer))
        else:
            first_split = name.startswith("a")
            trainer.append(_trainer_layout_row(d / "config.json", first_split, a.split_devices, a.split_layer))
            trainer.append(_trainer_layout_row(d / "config-resume-step2.json", not first_split, a.split_devices,
                                               a.split_layer))
    rows = [(f"{a.prefix}-layouts", bool(runs) and all(r["pass"] for r in runs),
             f"each record's own meta: A*, R*one and W one card, S* and R*split split at layer {a.split_layer} on "
             f"{a.split_devices}; {a.steps} steps (two-step runs {a.resume_steps}); resume runs from the saved state")]
    if trainer:
        rows.append((f"{a.prefix}-trainer-layouts", all(r["pass"] for r in trainer),
                     "the trainer's own configs: T* one card; a* split then one card; b* one card then split"))
    _write(a.out, {"records": runs, "trainer": trainer, "pass": all(ok for _, ok, _ in rows)})
    with open(a.checks, "a") as f:
        for name, ok, what in rows:
            f.write(f"{name} {'pass' if ok else 'fail'} {what}\n")
            print(f"[check] {name}: {'pass' if ok else 'fail'} {what}")
    return 0 if all(ok for _, ok, _ in rows) else 4


def cmd_dry_fault(a):
    import os
    import torch
    import step_records as SR
    if os.environ.get("SPLIT_CHECK_DRY_RUN") != "1":
        print("[dry-fault] refused: SPLIT_CHECK_DRY_RUN is not 1")
        return 10
    d = Path(a.record)
    if a.kind == "start":
        lj = _load(d / "load.json")
        old = lj["start_params_sha256"]
        lj["start_params_sha256"] = ("0" if old[0] != "0" else "1") + old[1:]
        (d / "load.json").write_text(json.dumps(lj, indent=1))
        print(f"[dry-fault] DRY RUN ONLY: start_params_sha256 in {d / 'load.json'} changed")
        return 0
    rec = _load(d / "record.json")
    if a.kind == "hard":
        old = rec["steps"][0]["batch_sha256"]
        rec["steps"][0]["batch_sha256"] = ("0" if old[0] != "0" else "1") + old[1:]
        what = f"step-1 batch hash of {d} changed"
    else:
        name = next(iter(rec["grads"]["index"]))
        f = d / rec["grads"]["index"][name]
        shard = torch.load(f, map_location="cpu", weights_only=True)
        x = shard[name].reshape(-1)
        if a.kind == "scale":
            x.mul_(1.01)
        else:
            x[0] = torch.nextafter(x[0], torch.tensor(float("inf"), dtype=x.dtype))
        torch.save(shard, f)
        rec["grads"]["sha256"][name] = SR.tensor_sha256(shard[name])
        what = (f"gradient {name} of {d}: " + ("multiplied by 1.01" if a.kind == "scale" else
                                               "element 0 moved by one unit in the last place") + ", sha256 rewritten")
    (d / "record.json").write_text(json.dumps(rec, indent=1))
    print(f"[dry-fault] DRY RUN ONLY: {what}")
    return 0

SIGNOFF13_LIMITS = ("a repeats-arm pass is a statement about run-to-run spread, not that the split computes the same "
                    "numbers; it leaves untested a fixed layout difference under about one one-card pair distance in a "
                    "group, extra split noise under about two to three times the one-card noise, a single-tensor "
                    "difference under about three pair distances, and, where the noise sits in one direction, much "
                    "larger ones (PLAN amendment 2026-12-14, Sign-off 13); name these wherever this pass is cited")
SECTION5 = [f"{e}.blocks.{b}" for e in ("video_expert", "action_expert") for b in (5, 6)]


def _checks(path):
    out = []
    for line in Path(path).read_text().splitlines() if Path(path).exists() else []:
        parts = line.split(" ", 2)
        if len(parts) >= 2:
            out.append((parts[0], parts[1], parts[2] if len(parts) > 2 else ""))
    return out


def _maybe(path):
    p = Path(path)
    return _load(p) if p.exists() else None


def _last(lines, name):
    hit = [x for x in lines if x[0] == name]
    return hit[-1][2] if hit else None


def _backends(rdir):
    out = []
    for f in sorted((rdir / "records").glob("*-record.json")) if (rdir / "records").exists() else []:
        ab = _load(f)["meta"].get("attention_backend")
        out.append(f"{f.name[:-len('-record.json')]} {ab.get('selected') if ab else 'not probed'}")
    for f in sorted((rdir / "trainer").glob("*attention-backend-step*.json")) if (rdir / "trainer").exists() else []:
        out.append(f"{f.name.split('-attention')[0]} (step {_load(f).get('step')}) {_load(f).get('selected')}")
    return out


def _summary_primary(c, d, lines):
    p1, p2, p3 = (_maybe(d / f"{k}-{c}.json") for k in ("p1", "p2", "p3"))
    if p1:
        lines.append(f"{c} P1 (hashes, step-1 loss and parts bit-equal in A1 A2 A3 S1 S2): "
                     f"{'pass' if p1['pass'] else 'FAIL ' + ', '.join(p1['failing'])}; clip active in any run "
                     f"{p1['clip']['active_in_any_run']}")
    if p2:
        if p2["equal"]:
            lines.append(f"{c} P2 (S1 and S2 bit-equal in every recorded quantity): pass")
        else:
            fl = p2.get("against_p3_floors") or {}
            lines.append(f"{c} P2: S1 and S2 differ in {len(p2['differing_quantities'])} quantities: the split is not "
                         f"bit-repeatable under deterministic kernels (Outcomes (b); Sign-off 12, option (ii): not a "
                         f"fail by itself; each one below is named in every later result that cites a split run)")
            for x in fl.get("scalars", []):
                lines.append(f"{c} P2 differs: {x['quantity']} step {x['step']}: |S2 - S1| {x['abs_diff']:.3e}, "
                             f"P3 floor {x['floor']:.3e}, {'within' if x['within'] else 'OVER'}")
            for x in fl.get("tensors", []):
                lines.append(f"{c} P2 differs: {x['kind']} {x['tensor']}: rel L2 {x['rel_l2']:.3e}, P3 floor "
                             f"{x['floor']:.1e}, {'within' if x['within'] else 'OVER'}")
            rest = [q for q in p2["differing_quantities"]
                    if not any(q.endswith(x.get("tensor", "\0")) for x in fl.get("tensors", []))
                    and not any(q.endswith(f"/{x.get('quantity')}") for x in fl.get("scalars", []))]
            for q in rest:
                lines.append(f"{c} P2 differs (no P3 floor applies): {q}")
    if p3:
        for run, r in p3["runs"].items():
            nb = r["n_not_bit_equal"]
            lines.append(f"{c} P3 {Path(run).parent.name}: {'pass' if r['pass'] else 'FAIL'}; not bit-equal: scalars "
                         f"{nb['scalars']}, gradients {nb.get('grads', 0)} of {r['n_tensors']['grads']}, updates "
                         f"{nb.get('update', 0)} of {r['n_tensors']['update']}; failing: scalars "
                         f"{[(x['quantity'], x['step']) for x in r['scalars_failing']]}, tensors "
                         f"{ {k: v for k, v in r['tensors_failing'].items() if v} }")
            for x in r["scalars_not_bit_equal"]:
                lines.append(f"{c} P3 {Path(run).parent.name} not bit-equal: {x['quantity']} step {x['step']}: "
                             f"{x['abs_diff']:.3e} against {x['floor']:.3e}")
            for kind, xs in r["tensors_not_bit_equal"].items():
                for x in xs:
                    lines.append(f"{c} P3 {Path(run).parent.name} not bit-equal: {kind} {x['tensor']}: rel L2 "
                                 f"{x['rel_l2']:.3e} against {x['floor']:.1e}")
            for g, kinds in r["section5_groups"].items():
                for kind, ts in kinds.items():
                    nb = sum(not v["bit_equal"] for v in ts.values())
                    worst = max((v["rel_l2"] for v in ts.values()), default=None)
                    lines.append(f"{c} section 5 {Path(run).parent.name} {g} {kind}: {len(ts)} tensors, {nb} not "
                                 f"bit-equal, largest rel L2 {worst}")
    for st in ("A1", "S1"):
        rcmp = _maybe(d / f"resume-compare-{st}.json")
        if rcmp:
            lines.append(f"{c} harness item from {st}'s state: {'pass' if rcmp['pass'] else 'FAIL'} ({rcmp['F_source']})")


def _summary_repeats(c, d, lines):
    hard, rule = _maybe(d / f"hard-{c}.json"), _maybe(d / f"rule-{c}.json")
    if hard:
        lines.append(f"{c} hard items, ten runs (hashes, step-1 loss and parts): "
                     f"{'pass' if hard['pass'] else 'FAIL ' + ', '.join(hard['failing'])}; clip active in any run "
                     f"{hard['clip']['active_in_any_run']}")
    if rule:
        lines.append(f"{c} repeats rule: {'pass' if rule['pass'] else 'FAIL'}; T_obs {rule['T_obs']:.4g} "
                     f"({rule['T_group']}), T2_obs {rule['T2_obs']:.4g} ({rule['T2_tensor']}), u1 {rule['u1']:.4f}, "
                     f"u2 {rule['u2']:.4f}, p {rule['p']:.4f} over {rule['n_labellings']} labellings, more extreme "
                     f"{rule['more_extreme']}; tables in pairs-{c}.json and rule-{c}.json")
        for kind in ("grads", "update"):
            for g in SECTION5:
                x = rule["groups"].get(f"{kind}:{g}")
                if x:
                    lines.append(f"{c} section 5 {kind} {g}: R_g {x['R_g']:.4g}, unadjusted p {x['p_unadjusted']:.4f}")
        s1 = rule.get("step1_grad_norm") or {}
        for key in ("one_card_pairs", "split_pairs", "cross_pairs"):
            if key in s1:
                lines.append(f"{c} section 5 step-1 gradient norm, {key.replace('_', ' ')} ({s1[key]['n']}): median "
                             f"{s1[key]['median']:.3e}, largest {s1[key]['largest']:.3e}")
    for st in ("A1", "S1"):
        rcmp = _maybe(d / f"resume-compare-{st}.json")
        if rcmp:
            lines.append(f"{c} harness item from {st}'s state: {'pass' if rcmp['pass'] else 'FAIL'} ({rcmp['F_source']})")


def _summary_trainer(c, d, design, lines):
    if design and design.startswith("primary"):
        tb = _maybe(d / f"trainer-bitequal-{c}.json")
        if tb:
            lines.append(f"{c} trainer straight runs T1 and T2: {'bit-equal' if tb['pass'] else 'DIFFERENT'} "
                         f"({len(tb['history_differs'])} history scalars, "
                         f"{len(tb.get('params_not_bit_equal', []))} model.pt keys differ)")
        for leg in ("a", "b"):
            tc = _maybe(d / f"trainer-compare-{leg}.json")
            if tc:
                lines.append(f"{c} trainer leg {leg} against T1 (P3): {'pass' if tc['pass'] else 'FAIL'}; "
                             f"{tc['update']['bit_equal_tensors']} of {tc['update']['n_tensors']} tensors bit-equal")
        b12 = _maybe(d / f"trainer-b-steps12-{c}.json")
        if b12:
            lines.append(f"{c} trainer leg b steps 1 and 2 bit-equal to T1 (hard): {'pass' if b12['pass'] else 'FAIL'}")
    tr, ts = _maybe(d / f"trainer-rule-{c}.json"), _maybe(d / f"trainer-start-{c}.json")
    if tr:
        lines.append(f"{c} trainer rule: {'pass' if tr['pass'] else 'FAIL'}; T_obs {tr['T_obs']:.4g} ({tr['T_group']}), "
                     f"T2_obs {tr['T2_obs']:.4g} ({tr['T2_tensor']}), u1 {tr['u1']:.4f}, u2 {tr['u2']:.4f}, p "
                     f"{tr['p']:.4f} over {tr['n_labellings']} labellings, more extreme {tr['more_extreme']}; alias "
                     f"hard item {'FAIL' if tr['alias_hard_fail'] else 'pass'}")
    if ts:
        lines.append(f"{c} trainer start (hard): sha256 {ts['start_params_sha256']}; the start the nine runs began from "
                     f"shown: {ts['start_match_shown']}" + (f" ({ts['note']})" if ts["note"] else ""))
        for x in ts["runs"]:
            lines.append(f"{c} trainer start {Path(x['run']).name}: {x['state']}")


def cmd_recheck_summary(a):
    checks = _checks(a.checks)
    res = Path(a.res)
    configs = a.configs.split()
    stops = [x for x in checks if x[1] == "stop"]
    pre_bad = [x[0] for x in checks if x[0].startswith("pre-") and x[1] != "pass"]
    per = {}
    for c in configs:
        mine = [x for x in checks if x[0].startswith(f"rc-{c}-")]
        failing = [x[0] for x in mine if x[1] == "fail"]
        complete = any(x[0] == f"rc-{c}-complete" for x in mine)
        arm, design = _last(mine, f"rc-{c}-arm"), _last(mine, f"rc-{c}-trainer-design")
        p2 = _maybe(res / "rc" / c / f"p2-{c}.json")
        p2_alone = bool(p2 and not p2["pass"] and complete and not failing and arm and arm.startswith("primary"))
        verdict = "incomplete" if not complete else ("fail" if failing else "pass")
        per[c] = {"verdict": verdict, "arm": arm, "trainer_design": design, "failing": failing, "complete": complete,
                  "p2_failed_alone": p2_alone,
                  "outcome_a": [x[2] for x in mine if x[0] == f"rc-{c}-outcome-a"],
                  "repeats_arm_pass": verdict == "pass" and bool(arm) and arm.startswith("repeats")}
    if stops or pre_bad or any(v["verdict"] == "incomplete" for v in per.values()):
        why = ([("remaining-time check " if "-time-" in x[0] else "stopped: ") + f"{x[0]}: {x[2]}" for x in stops] + [f"preflight {n}" for n in pre_bad]
               + [f"{c} did not finish" for c, v in per.items() if v["verdict"] == "incomplete"])
        overall, head = "item8", ("NO VERDICT: decision item 8 (the check did not finish; a rerun needs the owner's "
                                  "word): " + "; ".join(why))
    elif all(v["verdict"] == "pass" for v in per.values()):
        overall = "pass"
        head = ("PART 1 PASSES (Outcomes (d)): every configuration passes; Job 2 may be asked for after the planning lead "
                "has read this, on the owner's own go")
    else:
        overall = "fail"
        head = ("PART 1 FAILED (Outcomes (e); decision item 1; Job 2 is not asked for): "
                + "; ".join(f"{c}: {', '.join(v['failing'])}" for c, v in per.items() if v["verdict"] == "fail"))
    if overall == "item8":
        for v in per.values():
            v["descriptive"] = True
            v["p2_failed_alone"] = v["repeats_arm_pass"] = False
    lines = [head, "Re-check of part 1 of the two-card check (PLAN.md amendment 2026-12-14)"]
    if overall == "item8":
        lines.append("no partial verdict: every table below is kept and is descriptive only, including those of a "
                     "configuration that had finished")
    arms = {c: (v["arm"] or "").split(":")[0] for c, v in per.items()}
    if len(set(arms.values())) > 1:
        lines.append("mixed arms (Outcomes (c)): each configuration judged by its own arm's rules: "
                     + ", ".join(f"{c} {a_}" for c, a_ in arms.items()))
    for c in configs:
        v, d = per[c], res / "rc" / c
        lines.append(f"{c}: {'DESCRIPTIVE (no verdict, item 8)' if v.get('descriptive') else v['verdict'].upper()}; arm: {v['arm']}; trainer item: {v['trainer_design']}")
        if v["failing"]:
            lines.append(f"{c} failing: {', '.join(v['failing'])}")
        for x in v["outcome_a"]:
            lines.append(f"{c} Outcomes (a): {x}")
        gate = _maybe(d / f"gate-{c}.json")
        gate_line = _last(checks, f"rc-{c}-gate")
        if gate_line:
            lines.append(f"{c} gate: {gate_line}")
        if gate:
            lines.append(f"{c} gate per quantity: {gate['n_compared']} compared; "
                         + ("every quantity bit-equal in A1 A2 A3" if gate["equal"] else
                            f"{len(gate['differing_quantities'])} differ: " + ", ".join(gate["differing_quantities"])))
        wf = d / f"det-warnings-{c}.txt"
        if wf.exists():
            warns = [ln[len("WARNING "):] for ln in wf.read_text().splitlines() if ln.startswith("WARNING ")]
            lines.append(f"{c} warn-only pass: {len(warns)} distinct warnings" + ("" if warns else " (none)"))
            lines.extend(f"{c} warn-only: {w}" for w in warns)
        if v["arm"] and v["arm"].startswith("primary"):
            _summary_primary(c, d, lines)
        elif v["arm"]:
            _summary_repeats(c, d, lines)
        _summary_trainer(c, d, v["trainer_design"], lines)
        if v["p2_failed_alone"]:
            lines.append(f"{c}: P2 failed alone: a PASS by Sign-off 12 option (ii); the tensors above are named in "
                         f"every later result from a split run")
        if v["repeats_arm_pass"]:
            lines.append(f"{c}: passed under the repeats arm; by Sign-off 13 enough to ask for Job 2; " + SIGNOFF13_LIMITS)
        for b in _backends(d):
            lines.append(f"{c} attention backend (inferred from torch's selection rule, not observed): {b}")
    ph = res / "phases.txt"
    if ph.exists():
        marks = [ln.split() for ln in ph.read_text().splitlines() if len(ln.split()) == 2]
        for (n0, t0), (_, t1) in zip(marks, marks[1:]):
            lines.append(f"time: {n0} {int(t1) - int(t0)} s")
    lines.append(f"disk peak: {(res / 'disk-peak.txt').read_text().strip() if (res / 'disk-peak.txt').exists() else 'n/a'}")
    cg = res / "cgroup.txt"
    lines.append(f"memory: {cg.read_text().strip() if cg.exists() else 'n/a'}")
    out = {"overall": overall, "head": head, "configs": per, "stops": [list(x) for x in stops], "preflight_failing": pre_bad,
           "signoff12": "option (ii): P2 failing alone is a pass when P1, P3, the harness and the trainer items pass",
           "signoff13": SIGNOFF13_LIMITS}
    _write(a.out_json, out)
    Path(a.out_text).write_text("\n".join(lines) + "\n")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("cards")
    s.add_argument("--devices", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("resume-compare")
    s.add_argument("--resumed", required=True)
    s.add_argument("--reference", required=True)
    s.add_argument("--verdict", default=None)
    s.add_argument("--pairs", default=None)
    s.add_argument("--out", required=True)
    s = sub.add_parser("model-check")
    s.add_argument("--model-pt", required=True)
    s.add_argument("--ckpt", default=None)
    s.add_argument("--device", default="cpu")
    s.add_argument("--out", required=True)
    s = sub.add_parser("trainer-compare")
    s.add_argument("--straight", required=True)
    s.add_argument("--resumed", required=True)
    s.add_argument("--verdict", default=None)
    s.add_argument("--step", type=int, default=2)
    s.add_argument("--p3", action="store_true")
    s.add_argument("--out", required=True)
    s = sub.add_parser("gpu-summary")
    s.add_argument("--csv", required=True)
    s.add_argument("--start", type=float, required=True)
    s.add_argument("--end", type=float, required=True)
    s = sub.add_parser("p2-report")
    s.add_argument("--measure", required=True)
    s.add_argument("--config", required=True)
    s.add_argument("--gpu-csv", default=None)
    s.add_argument("--timed-start", default=None)
    s.add_argument("--sanity", default=None)
    s.add_argument("--expect-params-per-card", default=None, help="two counts, card 0 then card 1")
    s.add_argument("--out", required=True)
    s = sub.add_parser("p2-checks")
    s.add_argument("--report", required=True)
    s.add_argument("--config", required=True)
    s.add_argument("--checks", required=True)
    s = sub.add_parser("layout-checks")
    s.add_argument("--records", required=True)
    s.add_argument("--verdict", required=True)
    s.add_argument("--steps", type=int, required=True)
    s.add_argument("--resume-steps", type=int, required=True)
    s.add_argument("--trainer", required=True)
    s.add_argument("--split-devices", required=True)
    s.add_argument("--split-layer", type=int, required=True)
    s.add_argument("--prefix", required=True)
    s.add_argument("--checks", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("verdict-table")
    s.add_argument("--verdict", required=True)
    s.add_argument("--top", type=int, default=10)
    s = sub.add_parser("summary")
    s.add_argument("--part", type=int, required=True, choices=[1, 2])
    s.add_argument("--checks", required=True)
    s.add_argument("--res", required=True)
    s.add_argument("--configs", required=True)
    s = sub.add_parser("trainer-bitequal")
    s.add_argument("--runs", nargs=2, required=True)
    s.add_argument("--steps", default=None)
    s.add_argument("--no-params", action="store_true")
    s.add_argument("--out", required=True)
    s = sub.add_parser("trainer-start")
    s.add_argument("--straight", required=True)
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--out-start", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("recheck-layouts")
    s.add_argument("--records", required=True)
    s.add_argument("--steps", type=int, required=True)
    s.add_argument("--resume-steps", type=int, required=True)
    s.add_argument("--runs", required=True)
    s.add_argument("--trainer", required=True)
    s.add_argument("--trainer-runs", default="")
    s.add_argument("--split-devices", required=True)
    s.add_argument("--split-layer", type=int, required=True)
    s.add_argument("--prefix", required=True)
    s.add_argument("--checks", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("dry-fault")
    s.add_argument("--kind", required=True, choices=["p2", "hard", "scale", "start"])
    s.add_argument("--record", required=True)
    s = sub.add_parser("recheck-summary")
    s.add_argument("--checks", required=True)
    s.add_argument("--res", required=True)
    s.add_argument("--configs", required=True)
    s.add_argument("--out-json", required=True)
    s.add_argument("--out-text", required=True)
    a = p.parse_args(argv)
    fn = {"cards": cmd_cards, "resume-compare": cmd_resume_compare, "model-check": cmd_model_check,
          "trainer-compare": cmd_trainer_compare, "gpu-summary": cmd_gpu_summary, "p2-report": cmd_p2_report, "p2-checks": cmd_p2_checks,
          "layout-checks": cmd_layout_checks, "verdict-table": cmd_verdict_table, "summary": cmd_summary,
          "trainer-bitequal": cmd_trainer_bitequal, "trainer-start": cmd_trainer_start,
          "recheck-layouts": cmd_recheck_layouts, "dry-fault": cmd_dry_fault, "recheck-summary": cmd_recheck_summary}[a.cmd]
    return fn(a)


if __name__ == "__main__":
    sys.exit(main())

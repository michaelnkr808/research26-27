"""Synthetic CPU checks for pretrained_sizing.py. Run from src/: python test_pretrained_sizing.py (or pytest on it).

Needs FastWAM 7faa711 importable (pip install --no-deps -e FastWAM) and safetensors. A tiny model and a fake Wan
checkpoint written with Wan's real tensor names (WanVideoDiT's own state_dict names, which equal the checkpoint's,
step2-reading.md Q2; check 1 confirms the full-size name list against the index facts recorded there).
"""

import importlib.util
import inspect
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

import pretrained_sizing as S
import proxy_wam as P
from test_proxy_wam import fake_cache

TINY = {"hidden": 48, "action_hidden": 16, "heads": 2, "head_dim": 24}
EXTRA = 8
SHARD1, SHARD2 = "diffusion_pytorch_model-00001-of-00002.safetensors", "diffusion_pytorch_model-00002-of-00002.safetensors"


def fake_wan(root, n_blocks=4, split=2, edit=None):
    """A Wan-style checkpoint folder: config.json, index json, two shards (shard 1: blocks < split and every non-block
    tensor, as Wan's shard 1; shard 2: the other blocks). Values random, not the sizing model's own init.
    edit(sd) may change the tensors before writing. Returns the tensors written."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(123)
    with torch.device("cpu"):
        src = P.build_model(48, "cpu", layers=n_blocks, **TINY).video_expert
    sd = {k: v.detach().clone() + 0.01 * torch.randn_like(v) for k, v in src.state_dict().items()}
    if edit:
        edit(sd)
    in1 = {k: v for k, v in sd.items() if not k.startswith("blocks.") or int(k.split(".")[1]) < split}
    in2 = {k: v for k, v in sd.items() if k not in in1}
    save_file({k: v.contiguous() for k, v in in1.items()}, str(root / SHARD1))
    save_file({k: v.contiguous() for k, v in in2.items()}, str(root / SHARD2))
    wm = {**{k: SHARD1 for k in in1}, **{k: SHARD2 for k in in2}}
    (root / S.WAN_INDEX).write_text(json.dumps({"metadata": {"total_size": 0}, "weight_map": wm}))
    (root / S.WAN_CONFIG).write_text(json.dumps({"dim": 48, "ffn_dim": round(48 * 14336 / 3072), "freq_dim": 256,
                                                 "in_dim": 48, "num_heads": 2, "num_layers": n_blocks, "out_dim": 48}))
    return sd


def expect_load_error(model, d, keep, what):
    try:
        S.load_wan(model, d, keep, log=lambda m: None)
    except S.LoadError as e:
        return str(e)
    raise AssertionError(f"{what} not caught")


def check_full_size_names():
    """1. The full-size 30-layer video expert built as the sizing script builds it has exactly the checkpoint's 825
    tensor names (step2-reading.md Q1) with Wan's naming, and the patch embedding has the checkpoint's shape."""
    # build_model's own WanVideoDiT / ActionDiT / MoT calls on the meta device (no memory); FastWAMJoint's scheduler
    # setup can't run on meta, so it is replaced by a holder for the two experts for this check only
    from types import SimpleNamespace
    joint = P.FastWAMJoint
    P.FastWAMJoint = lambda video, action, mot, **kw: SimpleNamespace(video_expert=video, action_expert=action)
    try:
        with torch.device("meta"):
            m = P.build_model(48, "meta", layers=S.WAN_LAYERS, **S.WAN_KW)
    finally:
        P.FastWAMJoint = joint
    names = dict(m.video_expert.named_parameters())
    assert len(names) == 825, len(names)
    for n in ["blocks.0.self_attn.q.weight", "blocks.29.ffn.0.weight", "blocks.5.norm3.weight", "blocks.5.modulation",
              "head.head.weight", "head.modulation", "patch_embedding.weight", "patch_embedding.bias",
              "text_embedding.0.weight", "text_embedding.2.bias", "time_embedding.0.weight", "time_projection.1.weight"]:
        assert n in names, n
    assert tuple(names["patch_embedding.weight"].shape) == (3072, 48, 1, 2, 2)
    assert tuple(names["head.head.weight"].shape) == (48 * 4, 3072)
    assert m.action_expert.hidden_dim == 1024 and m.action_expert.ffn_dim == 4096 and names["blocks.0.ffn.0.weight"].shape[0] == 14336
    print("1 ok: full-size 30-layer video expert has the checkpoint's 825 names and shapes")


def check_load(d):
    """2. Keep blocks 0-1 with 8 extra channels: kept blocks equal the source tensors (diff 0), widened projections'
    48-channel slices equal the source and the extra slices are zero, dropped blocks skipped, only shard 1 read."""
    src = fake_wan(d)
    (Path(d) / SHARD2).rename(Path(d) / (SHARD2 + ".hidden"))      # shard 2 must not be needed for blocks 0-1
    model = S.build(48 + EXTRA, "cpu", 2, TINY, seed=0)
    rep = S.load_wan(model, d, [0, 1], log=lambda m: None)
    (Path(d) / (SHARD2 + ".hidden")).rename(Path(d) / SHARD2)
    file_sd = load_file(str(Path(d) / SHARD1))
    params = dict(model.named_parameters())
    tags = {n: e["tag"] for n, e in rep["parameters"].items()}
    assert rep["shards_read"] == [SHARD1] and rep["shards_not_read"] == [SHARD2]
    assert set(tags) == set(params), "every model parameter is tagged"
    for n, e in rep["parameters"].items():
        if e["tag"] == "loaded":
            assert e["max_abs_diff"] == 0 and torch.equal(params[n].detach(), file_sd[e["source"]]), n
            assert torch.equal(params[n].detach(), src[e["source"]]), n
    assert {n for n, t in tags.items() if t == "partly loaded"} == {"video_expert." + w for w in S.WIDENED}
    assert all(t == "new" for n, t in tags.items() if not n.startswith("video_expert."))
    assert all(n.startswith(("video_expert.", "action_expert.", "proprio_encoder.")) for n in tags)
    assert all(t != "new" for n, t in tags.items() if n.startswith("video_expert."))
    pw = params["video_expert.patch_embedding.weight"].detach()
    assert pw.shape[1] == 48 + EXTRA and torch.equal(pw[:, :48], src["patch_embedding.weight"]) and (pw[:, 48:] == 0).all()
    for k in ("weight", "bias"):
        hw = params[f"video_expert.head.head.{k}"].detach()
        hv = hw.view((4, 48 + EXTRA) + tuple(hw.shape[1:]))
        assert torch.equal(hv[:, :48], src[f"head.head.{k}"].view((4, 48) + tuple(hw.shape[1:]))) and (hv[:, 48:] == 0).all()
    sk = rep["skipped"]
    n_per_block = sum(1 for k in src if k.startswith("blocks.0."))
    assert len(sk) == 2 * n_per_block and {e["source"].split(".")[1] for e in sk} == {"2", "3"}
    assert all(e["tag"] == "skipped" and "not kept" in e["reason"] for e in sk)
    c = rep["counts"]
    assert c["loaded"]["elements"] + c["partly loaded"]["elements"] + c["new"]["elements"] == rep["total_params"]
    assert c["partly loaded"]["new_elements"] == EXTRA * 48 * 4 + EXTRA * 4 * 48 + EXTRA * 4
    assert all(e.get("checked_against", "").startswith("tensor re-read") for e in rep["parameters"].values()
               if e["tag"] != "new")
    # the check compares with the file, not with what was copied: a changed loaded value or a nonzero extra slice
    # after loading is caught
    ents = rep["parameters"]
    with torch.no_grad():
        p = params["video_expert.blocks.1.ffn.0.weight"]
        p[0, 0] += 1e-6
        try:
            S.verify_against_file(model, d, ents)
            raise AssertionError("changed loaded value not caught")
        except S.LoadError:
            pass
        p[0, 0] = file_sd["blocks.1.ffn.0.weight"][0, 0]
        S.verify_against_file(model, d, ents)
        params["video_expert.patch_embedding.weight"][0, 48] = 0.5
        try:
            S.verify_against_file(model, d, ents)
            raise AssertionError("nonzero extra slice not caught")
        except S.LoadError:
            pass
        params["video_expert.patch_embedding.weight"][0, 48] = 0.0
    print(f"2 ok: load report (loaded {c['loaded']['tensors']}, partly {c['partly loaded']['tensors']}, "
          f"new {c['new']['tensors']}, skipped {len(sk)}), only shard 1 read, checked against the file")
    return model


def check_widened_equivalence(d):
    """3. With the zero extra slices, the widened model predicts exactly what the 48-channel model does on the VAE
    channels (whatever the extra input channels hold) and 0 on the extra channels: it starts as the pretrained one."""
    narrow = S.build(48, "cpu", 2, TINY, seed=0)
    wide = S.build(48 + EXTRA, "cpu", 2, TINY, seed=0)
    rn = S.load_wan(narrow, d, [0, 1], log=lambda m: None)
    S.load_wan(wide, d, [0, 1], log=lambda m: None)
    assert all(e["tag"] in ("loaded", "new") for e in rn["parameters"].values()), "48-channel model: nothing partial"
    with torch.no_grad():
        for n, p in wide.named_parameters():
            if not n.startswith("video_expert."):
                p.copy_(dict(narrow.named_parameters())[n])
    B = 2
    torch.manual_seed(7)
    lat = torch.randn(B, 48 + EXTRA, P.LATENT_T, *P.GRID)
    kw = dict(latents_action=torch.randn(B, P.HORIZON, 7), timestep_video=torch.rand(B) * 1000,
              timestep_action=torch.rand(B) * 1000, context=torch.randn(B, 129, 4096),
              context_mask=torch.ones(B, 129, dtype=torch.bool), fuse_vae_embedding_in_latents=True)
    with torch.no_grad():
        vn, an = narrow._joint_denoise_core(latents_video=lat[:, :48], attention_mask=P._mask(narrow, B, "cpu"), **kw)
        vw, aw = wide._joint_denoise_core(latents_video=lat, attention_mask=P._mask(wide, B, "cpu"), **kw)
    assert vw.shape[1] == 48 + EXTRA and (vw[:, 48:] == 0).all()
    assert torch.allclose(vw[:, :48], vn, atol=1e-5) and torch.allclose(aw, an, atol=1e-5), \
        (float((vw[:, :48] - vn).abs().max()), float((aw - an).abs().max()))
    print("3 ok: widened model equals the 48-channel model on VAE channels, predicts 0 on extra channels")


def check_other_keep(d):
    """4. A non-leading keep set maps checkpoint blocks to model positions (blocks.1 -> 0, blocks.3 -> 1) and reads
    both shards."""
    src = fake_wan(d)
    model = S.build(48, "cpu", 2, TINY, seed=0)
    rep = S.load_wan(model, d, [1, 3], log=lambda m: None)
    sd = model.video_expert.state_dict()
    for k in [k for k in src if k.startswith("blocks.1.")]:
        assert torch.equal(sd[k.replace("blocks.1.", "blocks.0.", 1)], src[k]), k
    for k in [k for k in src if k.startswith("blocks.3.")]:
        assert torch.equal(sd[k.replace("blocks.3.", "blocks.1.", 1)], src[k]), k
    assert rep["shards_read"] == [SHARD1, SHARD2] and {e["source"].split(".")[1] for e in rep["skipped"]} == {"0", "2"}
    print("4 ok: keep [1, 3] maps blocks by position and reads the shards it needs")


def check_load_errors(root):
    """5. An unexpected key, a shape mismatch in a kept block, a missing tensor, a config mismatch, a missing needed
    shard, or a keep set past the checkpoint's blocks stops the load."""
    def add(sd):
        sd["foo.weight"] = torch.zeros(3)
    model = S.build(48, "cpu", 2, TINY, seed=0)
    d = Path(root) / "unexpected"
    fake_wan(d, edit=add)
    assert "no model parameter" in expect_load_error(model, d, [0, 1], "unexpected key")

    def bad_shape(sd):
        sd["blocks.1.ffn.0.weight"] = torch.zeros(5, 48)
    d = Path(root) / "shape"
    fake_wan(d, edit=bad_shape)
    assert "shape mismatch" in expect_load_error(model, d, [0, 1], "shape mismatch")

    def drop(sd):
        del sd["blocks.1.norm3.weight"]
    d = Path(root) / "missing"
    fake_wan(d, edit=drop)
    assert "no checkpoint tensor" in expect_load_error(model, d, [0, 1], "missing tensor")

    d = Path(root) / "config"
    fake_wan(d)
    cfg = json.loads((d / S.WAN_CONFIG).read_text())
    (d / S.WAN_CONFIG).write_text(json.dumps({**cfg, "dim": 96}))
    assert "config.json" in expect_load_error(model, d, [0, 1], "config mismatch")

    d = Path(root) / "noshard"
    fake_wan(d)
    (d / SHARD2).unlink()
    assert "not in" in expect_load_error(model, d, [0, 3], "missing shard")
    assert "past the checkpoint" in expect_load_error(model, d, [0, 4], "keep past the end")
    print("5 ok: unexpected key, shape mismatch, missing tensor, config mismatch, missing shard all stop the load")


def check_classify():
    """6. ok / oom / error: only torch.cuda.OutOfMemoryError is oom; a RuntimeError saying 'out of memory' is not."""
    assert S.classify(None) == {"outcome": "ok"}
    r = S.classify(torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert r["outcome"] == "oom" and r["error_type"] == "OutOfMemoryError" and "Tried to allocate" in r["error_message"]
    r = S.classify(RuntimeError("shape '[2, 3]' is invalid"))
    assert r["outcome"] == "error" and r["error_type"] == "RuntimeError" and "traceback" in r
    assert S.classify(RuntimeError("CUDA error: out of memory"))["outcome"] == "error"
    assert S.classify(S.LoadError("x"))["outcome"] == "error"
    print("6 ok: ok / oom / error classification")


def check_m_star():
    """7. m* = largest power of two with an ok sweep row and peak reserved <= 0.9 M. Fit list: the peak at m is the
    largest of the sweep peak, the sweep's own full-step peak and a global-batch run's peak at m; an oom in the
    global-batch run at m* means m* does not fit and the m*/2 retry decides; t_step only at an m that fits, else
    flagged; the linear fit uses sweep peaks only and the update's extra memory is a separate constant."""
    M = 1000
    row = lambda m, pk, out="ok": {"m": m, "peak_reserved_bytes": pk, "outcome": out}
    rows = [row(1, 500), row(2, 700), row(4, 900), row(8, 901)]
    assert S.m_star(rows, M) == 4                                    # 900 <= 0.9 x 1000; 901 is not
    assert S.m_star(rows + [row(16, None, "oom")], M) == 4
    assert S.m_star([row(1, 950)], M) is None
    assert S.m_star([row(1, 100), row(3, 200)], M) == 1               # 3 is not a power of two
    assert S.m_star([row(1, 100), row(2, 100, "error")], M) == 1
    assert S.m_star([row(1, 100), row(2, 100)], M, global_batch=1) == 1
    assert S.m_star([row(1, 100), row(2, 999)], None) == 2            # CPU smoke: largest ok m

    def srow(m, pk, full):
        return {**row(m, pk), "full_step_peak_reserved_bytes": full}

    def orow(m, pk, out="ok", sec=5.0):
        return {**row(m, pk, out), "sec_per_opt_step": {"mean": sec}, "global_batch": 128}

    sweep = [srow(1, 500, 560), srow(2, 700, 760), srow(4, 850, 880), srow(8, 901, None)]
    slope = np.polyfit([1, 2, 4, 8], [500, 700, 850, 901], 1)[0]
    # m* uses the larger of the sweep peak and that m's own full-step peak
    assert S.m_star(sweep, M) == 4
    assert S.m_star([srow(1, 500, 560), srow(2, 700, 760), srow(4, 850, 905)], M) == 2
    # retry at m*/2: on oom, or on an ok run whose peak is above the limit; not on an ok run within it or an error
    assert S.needs_retry(orow(4, 950), M) and S.needs_retry(orow(4, None, "oom"), M)
    assert not S.needs_retry(orow(4, 890), M) and not S.needs_retry(orow(4, None, "error"), M)
    # A: global-batch run at m* = 4 ok but above the limit, so retried at 2: 4 does not fit, t_step from the retry
    fit = S.fit_summary(sweep, [orow(4, 950), orow(2, 800, sec=3.0)], M, 4)
    assert fit["peak_reserved_by_m"][4]["peak_reserved_bytes"] == 950 and fit["largest_m_that_fits"] == 2
    assert fit["does_not_fit"][4] == "peak above 0.9 x total memory"
    assert fit["t_step"] == {"m": 2, "sec_per_opt_step": 3.0, "global_batch": 128}
    # A': same, if the retry were missing, t_step is None and flagged
    fit = S.fit_summary(sweep, [orow(4, 950)], M, 4)
    assert fit["t_step"] is None and "no full-optimizer-step time" in fit["t_step_flag"]
    assert abs(fit["linear_fit_sweep_peak_vs_m"]["bytes_per_sample"] - slope) < 1e-6
    ex = fit["optimizer_update_extra_bytes"]
    assert ex["by_m_sweep_full_step"] == {1: 60, 2: 60, 4: 30} and ex["by_m_global_batch_steps"] == {4: 100}
    assert ex["constant"] == 100
    # B: oom at m* = 4, the m*/2 retry ok within the limit: 4 does not fit (oom), t_step from m = 2
    fit = S.fit_summary(sweep, [orow(4, None, "oom"), orow(2, 800, sec=3.0)], M, 4)
    assert fit["largest_m_that_fits"] == 2 and "out of memory" in fit["does_not_fit"][4]
    assert fit["t_step"] == {"m": 2, "sec_per_opt_step": 3.0, "global_batch": 128}
    assert fit["peak_reserved_by_m"][2]["peak_reserved_bytes"] == 800
    # C: global-batch run at m* = 4 ok within the limit: 4 fits, t_step from 4
    fit = S.fit_summary(sweep, [orow(4, 890)], M, 4)
    assert fit["largest_m_that_fits"] == 4 and fit["t_step"]["m"] == 4 and fit["fits_at_m1"]
    # D: the sweep's own full-step peak alone can push m over the limit
    fit = S.fit_summary([srow(1, 500, 560), srow(2, 880, 905)], [], M, 2)
    assert fit["largest_m_that_fits"] == 1 and fit["does_not_fit"][2] == "peak above 0.9 x total memory"
    print("7 ok: m* rule and fit list (full-step peaks, oom at m*, t_step only where it fits, update extra)")


def check_sanity(feats):
    """8. Sanity on a tiny model: finite loss with every part, predict-zero baseline on the same draws (the model's own
    method restored after), inputs summarised; a NaN prediction stops the check."""
    data, _ = S.load_data(feats, "dinov3")
    data.context_dev = data.context
    cache, _ = S.read_all(data)
    hb = S.host_batches(data, cache, 4, 1, 0)[0][0]
    model = S.build(data.in_dim, "cpu", 2, TINY, seed=0)
    bt = P.to_device(hb, data, "cpu")
    rep = S.sanity(model, hb, bt, data, 0, amp=False)
    lm, lz = rep["loss_at_start"]["model"], rep["loss_at_start"]["predict_zero"]
    assert set(lm) == {"total", "vae", "dinov3", "action"} == set(lz)
    assert lm != lz and "_joint_denoise_core" not in model.__dict__
    # same draws: the model's loss recomputed with seed + 1 equals the reported one
    torch.manual_seed(1)
    with torch.no_grad():
        again, _ = P.training_loss(model, bt, data.channel_slices())
    assert abs(float(again) - lm["total"]) < 1e-6, (float(again), lm["total"])
    assert abs(rep["channels/dinov3"]["mean_range"][0]) < 3 and rep["inputs"]["latents"]["shape"][1] == data.in_dim
    assert len(rep["tasks"]) == 4 and rep["padded_action_steps"] >= 0
    model._joint_denoise_core = lambda **kw: (torch.full_like(kw["latents_video"], float("nan")),
                                              torch.zeros_like(kw["latents_action"]))
    try:
        # the model's NaN output is evaluated before sanity() swaps in the predict-zero stand-in
        S.sanity(model, hb, bt, data, 0, amp=False)
        raise AssertionError("NaN loss not caught")
    except S.SanityError:
        pass
    print(f"8 ok: sanity (loss {lm['total']:.3f} vs predict-zero {lz['total']:.3f}), NaN stops the check")


def run_launch(feats, wan, out, state, configs="none,dinov3", script="pretrained_sizing.py", extra=(), env=None):
    cmd = [sys.executable, str(script), "launch", "--feats", str(feats), "--wan-dir", str(wan),
           "--out", str(out), "--state-dir", str(state), "--device", "cpu", "--configs", configs, "--ms", "1,2",
           "--global-batch", "4", "--sanity-batch", "4", "--keep", "0-1", "--hidden", "48", "--action-hidden", "16",
           "--heads", "2", "--head-dim", "24"] + list(extra)
    return subprocess.run(cmd, capture_output=True, text=True, cwd=Path(__file__).parent, env=env)


def check_launcher(root, feats):
    """9. End to end on CPU: launcher runs one process per m and the optimizer-step process at m*, writes load, sanity
    and measure JSONs, removes the saved state; a broken checkpoint ends as error at the first process and stops the
    sweep; an existing results file is never overwritten."""
    wan = Path(root) / "wan"
    fake_wan(wan)
    out, state = Path(root) / "results", Path(root) / "state"
    r = run_launch(feats, wan, out, state)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    for cfg, in_dim in (("none", 48), ("dinov3", 56)):
        res = json.loads((out / f"measure-{cfg}.json").read_text())
        assert [x["m"] for x in res["rows"]] == [1, 2] and all(x["outcome"] == "ok" for x in res["rows"]), res["rows"]
        assert res["rows"][0]["from_wan"] and not res["rows"][1]["from_wan"]
        assert res["m_star"] == 2 and res["optimizer_steps"][0]["outcome"] == "ok"
        assert res["optimizer_steps"][0]["accumulation"] == 2 and len(res["optimizer_steps"][0]["sec_per_opt_step"]["timed"]) == 2
        assert res["keep"] == [0, 1] and res["keep_tag"] == S.KEEP_TAG and res["fastwam_commit"] == S.FASTWAM_COMMIT
        assert res["rows"][1]["in_dim"] == in_dim and len(res["rows"][1]["sec_per_micro_step"]["all"]) == S.TIMED
        assert "host_assembly_s_per_batch" in res["rows"][0] and "phase_seconds" in res["rows"][0]
        assert all("full_step_peak_reserved_bytes" in x for x in res["rows"])   # None on CPU, bytes on CUDA
        ld = json.loads((out / f"load-{cfg}.json").read_text())
        assert ld["all_loaded_diffs_zero"] and ld["keep_tag"] == S.KEEP_TAG
        assert (ld["counts"]["partly loaded"]["tensors"] == 0) == (cfg == "none")
        sn = json.loads((out / f"sanity-{cfg}.json").read_text())
        assert "predict_zero" in sn["loss_at_start"]
    assert not list(state.glob("*.pt")), "saved states are removed at the end"
    r = run_launch(feats, wan, out, state, configs="none")
    assert r.returncode != 0 and "exists" in r.stderr, "an existing measure file must not be overwritten"

    (wan / SHARD1).unlink()
    out2 = Path(root) / "results-broken"
    r = run_launch(feats, wan, out2, state, configs="none")
    res = json.loads((out2 / "measure-none.json").read_text())
    assert len(res["rows"]) == 1 and res["rows"][0]["outcome"] == "error" and res["rows"][0]["error_type"] == "LoadError"
    assert res["sweep_stopped"]["meaning"] == "error, not a memory limit" and res["optimizer_steps"] == []
    print("9 ok: launcher end to end on CPU (two configs, sweep 1-2, optimizer steps at m*), broken load stops")


MODAL_APP = Path(__file__).resolve().parents[1] / "experiments" / "2026-11-12-pretrained-start-sizing" / "modal_app.py"


def check_modal_app_container_import():
    """10. modal_app.py's module-level code runs as it would inside the Modal container: the file mounted at
    /root/modal_app.py (no repo above it) and modal.is_local() False. Paths resolve to the image's /root/src and no
    local file is read. Needs the modal package (1.6.4); without it, only the path function is checked."""
    import ast
    src = MODAL_APP.read_text()
    try:
        import modal
    except ImportError:
        modal = None
    if modal is not None:
        is_local = modal.is_local
        modal.is_local = lambda: False
        try:
            g = {"__file__": "/root/modal_app.py", "__name__": "modal_app"}
            exec(compile(src, "/root/modal_app.py", "exec"), g)
        finally:
            modal.is_local = is_local
        assert g["SRC"] == Path("/root/src") and g["REQS"] is None and g["TORCH_PINS"] == []
        how = "whole module executed (modal installed)"
    else:
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_paths")
        g = {"Path": Path, "CONTAINER_SRC": Path("/root/src")}
        exec(compile(ast.Module([fn], []), "modal_app.py", "exec"), g)
        assert g["_paths"](Path("/root"), False) == (Path("/root/src"), None)
        how = "_paths only (modal not installed)"
    try:
        Path("/root").parents[1]
        raise AssertionError("expected the old HERE.parents[1] to fail at /root")
    except IndexError:
        pass
    print(f"10 ok: modal_app imports as in the container ({how})")


HERE = Path(__file__).resolve().parent
# pretrained_sizing.py before the 16-layer options (origin/main when they were added, 2026-12-08)
BASE = "5468297f7ea74e7b93b8a8e071c8c9b6481d60ac"
# keys whose values are times, process ids or wall clocks: they differ between any two runs
VOLATILE = {"pid", "started_unix", "elapsed_s", "phase_seconds", "wall_s", "launcher_wall_s", "sec_per_micro_step",
            "sec_per_sample", "sec_per_opt_step", "host_assembly_s_per_batch", "disk_read_s"}


def base_sizing_file():
    """pretrained_sizing.py as it was at BASE, written to a temporary folder (run there with PYTHONPATH = src)."""
    top = Path(subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "--show-toplevel"], text=True).strip())
    rel = (HERE / "pretrained_sizing.py").relative_to(top)
    src = subprocess.check_output(["git", "-C", str(HERE), "show", f"{BASE}:{rel.as_posix()}"], text=True)
    assert "optstep_every_ok" not in src and "longrun" not in src, "BASE already has the 16-layer options"
    path = Path(tempfile.mkdtemp()) / "pretrained_sizing.py"
    path.write_text(src)
    return path


def strip(x):
    """x without the VOLATILE keys (at any depth)."""
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in VOLATILE}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def check_options_units():
    """10b. The 16-layer options' pure parts: which m get a global-batch step, the sweep's stop above the line, the m
    of the long run."""
    row = lambda m, pk=100, out="ok", full=None: {"m": m, "outcome": out, "peak_reserved_bytes": pk,
                                                  "full_step_peak_reserved_bytes": full}
    rows = [row(1), row(2), row(4), row(8), row(16, None, "oom")]
    assert S.every_ok_ms(rows, 128, 2) == [8, 4, 2]
    assert S.every_ok_ms(rows, 128, 1) == [8, 4, 2, 1]
    assert S.every_ok_ms(rows + [row(3)], 128, 2) == [8, 4, 2]           # 3 does not divide 128
    assert S.every_ok_ms([row(1), row(2, out="error")], 4, 2) == []
    assert S.above_line(row(8, 901), 1000) and not S.above_line(row(8, 900), 1000)
    assert S.above_line(row(8, 800, full=950), 1000) and not S.above_line(row(8, 901), None)
    assert not S.above_line(row(8, None, "oom"), 1000)
    assert not S.stop_sweep_after(row(4, 901), 1000) and S.stop_sweep_after(row(8, 901), 1000)
    assert S.stop_sweep_after(row(16, 950), 1000) and not S.stop_sweep_after(row(8, 900), 1000)
    assert S.long_run_m({"largest_m_that_fits": 4}, [], 1000) == 4
    assert S.long_run_m({"largest_m_that_fits": None}, [], 1000) is None
    opt = [{"m": 8, "outcome": "oom"}, {"m": 4, "outcome": "ok"}, {"m": 2, "outcome": "ok"}]
    assert S.long_run_m({"note": "no CUDA memory figures"}, opt, None) == 4
    print("10b ok: every-ok micro-batches, stop above the line, long-run micro-batch")


def check_sweep_gate_in_launcher(root):
    """10c. The launcher with --sweep-stop-above-line --optstep-every-ok on made-up CUDA rows (run_process replaced in
    this process, total memory 1000): m = 4 just over the line (901) does NOT stop the sweep, m = 8 still runs and is
    reported, and since 8 is over the line too, 16 is not run; the global-batch steps run at 8, 4 and 2."""
    import argparse
    calls = []
    peaks = {1: 500, 2: 700, 4: 901, 8: 950, 16: 990}

    def fake_run(args, mode, config, m, from_wan=False):
        calls.append((mode, m))
        r = {"mode": mode, "config": config, "m": m, "outcome": "ok", "total_memory_bytes": 1000,
             "peak_reserved_bytes": peaks[m] + (5 if mode == "optstep" else 0), "full_step_peak_reserved_bytes": peaks[m]}
        if mode == "optstep":
            r["sec_per_opt_step"] = {"mean": 1.0}
            r["global_batch"] = 128
        return r

    args = S.parser().parse_args(["launch", "--feats", "f", "--wan-dir", "w", "--out", str(Path(root) / "gate"),
                                  "--state-dir", str(Path(root) / "gate-state"), "--configs", "none",
                                  "--sweep-stop-above-line", "--optstep-every-ok"])
    real = S.run_process
    S.run_process = fake_run
    try:
        assert S.launch(args) == 0
    finally:
        S.run_process = real
    res = json.loads((Path(root) / "gate" / "measure-none.json").read_text())
    assert [x["m"] for x in res["rows"]] == [1, 2, 4, 8], calls
    assert res["sweep_stopped"]["m"] == 8 and [o["m"] for o in res["optimizer_steps"]] == [8, 4, 2]
    assert res["fit"]["peak_reserved_by_m"]["8"]["peak_reserved_bytes"] == 955 and "8" in res["fit"]["does_not_fit"]
    assert res["fit"]["largest_m_that_fits"] == 2
    print("10c ok: m = 4 over the line does not stop the sweep; 8 runs and is reported; 16 gated; steps at 8, 4, 2")


def check_flags_off_equal_base(root, feats):
    """11. With the 16-layer options off, the launcher is the file before them (BASE, loaded from git): the same child
    command lines for every mode it ran (sweep, optstep), the same training-step code (micro_step and opt_update from
    both files on the same model, batch and seed: equal losses and parameters, exact), and the same output files
    (measure, load, sanity and every row file), equal except for times and process ids (VOLATILE)."""
    old_path = base_sizing_file()
    spec = importlib.util.spec_from_file_location("pretrained_sizing_base", old_path)
    O = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(O)
    argv = ["launch", "--feats", str(feats), "--wan-dir", "w", "--out", "o", "--state-dir", "s", "--device", "cpu",
            "--keep", "0-1", "--hidden", "48", "--action-hidden", "16", "--heads", "2", "--head-dim", "24",
            "--global-batch", "4", "--sanity-batch", "4"]
    a_old, a_new = O.parser().parse_args(argv), S.parser().parse_args(argv)
    for mode, m, fw in (("sweep", 1, True), ("sweep", 2, False), ("optstep", 2, False), ("optstep", 1, False)):
        c_old = O._child_cmd(a_old, mode, "dinov3", m, fw, "r.json")
        c_new = S._child_cmd(a_new, mode, "dinov3", m, fw, "r.json")
        assert c_old[0] == c_new[0] and c_old[2:] == c_new[2:], (c_old, c_new)
    # the training step: same model, batch and seed through both files' micro_step + opt_update
    data, _ = S.load_data(feats, "dinov3")
    data.context_dev = data.context
    cache, _ = S.read_all(data)
    hbs = S.host_batches(data, cache, 2, 2, 0)[0]
    ref = O.host_batches(data, cache, 2, 2, 0)[0]
    assert all(set(a) == set(b) and all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a)
               for a, b in zip(hbs, ref))
    out = []
    for mod in (O, S):
        model = mod.build(data.in_dim, "cpu", 2, TINY, seed=0)
        opt = mod.make_opt(model)
        torch.manual_seed(5)
        opt.zero_grad(set_to_none=True)
        ls = [mod.micro_step(model, hb, data, "cpu", False, scale=0.5) for hb in hbs]
        mod.opt_update(model, opt)
        out.append(([float(x) for x in ls], {k: v.detach().clone() for k, v in model.state_dict().items()}))
    assert out[0][0] == out[1][0], (out[0][0], out[1][0])
    assert all(torch.equal(out[0][1][k], out[1][1][k]) for k in out[0][1])
    # the whole launcher, both files, same arguments, one thread each (CPU reductions in the same order)
    wan = Path(root) / "wan-eq"
    fake_wan(wan)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONPATH": str(HERE)}
    res = {}
    for tag, script in (("old", old_path), ("new", HERE / "pretrained_sizing.py")):
        o = Path(root) / f"eq-{tag}"
        r = run_launch(feats, wan, o, Path(root) / f"eq-state-{tag}", script=script, env=env)
        assert r.returncode == 0, (tag, r.stdout[-2000:] + r.stderr[-2000:])
        res[tag] = {p.relative_to(o).as_posix(): json.loads(p.read_text()) for p in sorted(o.rglob("*.json"))}
    assert sorted(res["old"]) == sorted(res["new"]), (sorted(res["old"]), sorted(res["new"]))
    assert len(res["old"]) == 2 * 3 + 2 * 3, sorted(res["old"])      # measure, load, sanity + 3 row files per config
    for name in res["old"]:
        assert strip(res["old"][name]) == strip(res["new"][name]), name
    n_keys = sum(len(json.dumps(strip(v))) for v in res["new"].values())
    print(f"11 ok: options off = pretrained_sizing.py at {BASE[:7]}: child command lines, training step (losses and "
          f"parameters exact), and {len(res['new'])} output files equal apart from times ({n_keys} characters compared)")


def check_options_on(root, feats):
    """12. Options on, end to end on CPU (tiny model): global-batch steps at every ok m >= 2, largest first; the long
    run at the largest m with an ok step, with a peak entry per step; the checkpoint written with the trainer's keys
    and both AdamW moments for every parameter, model.pt with {model, config}; the extras (parameter count from the load
    report, the slice's frames); without --keep-ckpt both files are deleted after they are measured."""
    import pretrained_train as PT
    wan = Path(root) / "wan-on"
    fake_wan(wan)
    out, ck = Path(root) / "on", Path(root) / "on-ckpt"
    r = run_launch(feats, wan, out, Path(root) / "on-state", configs="dinov3",
                   extra=["--ms", "1,2,4", "--optstep-every-ok", "--long-steps", "2", "--ckpt-dir", str(ck),
                          "--keep-ckpt", "--report-extras", "--sweep-stop-above-line"])
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res = json.loads((out / "measure-dinov3.json").read_text())
    assert [x["m"] for x in res["rows"]] == [1, 2, 4] and "sweep_stopped" not in res
    assert [o["m"] for o in res["optimizer_steps"]] == [4, 2] and all(o["outcome"] == "ok" for o in res["optimizer_steps"])
    assert [o["accumulation"] for o in res["optimizer_steps"]] == [1, 2] and "optstep_rule" in res
    lr = res["long_run"]
    assert lr["outcome"] == "ok" and lr["mode"] == "longrun" and lr["m"] == 4, lr
    assert len(lr["sec_per_opt_step"]["timed"]) == 2 and len(lr["losses"]) == 3 == len(lr["peak_reserved_after_each_step"])
    assert lr["long_steps"] == 2 and lr["host_assembly_s_per_step"]["n"] == 3
    c = lr["checkpoint"]
    extra_keys = {"micro_batch", "global_batch", "seed", "micro_batch_history", "run_identity"}
    save_src = inspect.getsource(PT.save)
    assert all(f"{k}=" in save_src for k in extra_keys), "the trainer's save passes these keys"
    assert set(c["ckpt_keys"]) == {"model", "opt", "step", "rng_cpu", "rng_cuda"} | extra_keys, c["ckpt_keys"]
    am = c["adamw_moments"]
    assert am["exp_avg"] == am["exp_avg_sq"] == am["params_with_state"] == am["params"] > 0, am
    assert c["kept"] and c["ckpt_bytes"] == (ck / "ckpt-dinov3.pt").stat().st_size > c["model_bytes"] > 0
    mp = torch.load(ck / "model-dinov3.pt", map_location="cpu", weights_only=False)
    assert set(mp) == {"model", "config"} and mp["config"]["model_kw"]["layers"] == 2
    st = torch.load(ck / "ckpt-dinov3.pt", map_location="cpu", weights_only=False)
    assert st["step"] == 3 and set(st["model"]) == set(mp["model"])
    ld = json.loads((out / "load-dinov3.json").read_text())
    ex = res["extras"]
    assert ex["params"]["total"] == ld["total_params"] and ex["params"]["trainable"] == ld["trainable_params"]
    lengths = sum(int(np.load(p)["lengths"].sum()) for p in (Path(feats) / "meta").glob("*.npz"))
    assert ex["slice"]["frames"] == lengths and ex["slice"]["episodes"] == lr["n_episodes"]
    assert ex["line"]["torch_line_bytes"] is None and ex["long_run_peak_above_torch_line"] is None   # CPU
    assert not list((Path(root) / "on-state").glob("*.pt")), "saved states are removed at the end"
    # without --keep-ckpt the files are measured, then deleted
    out2, ck2 = Path(root) / "on2", Path(root) / "on2-ckpt"
    r = run_launch(feats, wan, out2, Path(root) / "on2-state", configs="none",
                   extra=["--optstep-every-ok", "--optstep-min-m", "1", "--long-steps", "5", "--long-budget-s", "0.001",
                          "--ckpt-dir", str(ck2)])
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    res2 = json.loads((out2 / "measure-none.json").read_text())
    assert [o["m"] for o in res2["optimizer_steps"]] == [2, 1] and "extras" not in res2
    lr2 = res2["long_run"]
    assert lr2["stopped_by_budget"] and lr2["long_steps_run"] == 1 and len(lr2["sec_per_opt_step"]["timed"]) == 1, lr2
    assert lr2["long_steps"] == 5 and lr2["long_budget_s"] == 0.001
    assert not res["long_run"]["stopped_by_budget"] and res["long_run"]["long_steps_run"] == 2
    c2 = res2["long_run"]["checkpoint"]
    assert not c2["kept"] and c2["ckpt_bytes"] > 0 and not list(ck2.iterdir())
    print(f"12 ok: options on (steps at m 4 and 2, long run of 2 steps at m 4, checkpoint {c['ckpt_bytes']} B and "
          f"model.pt {c['model_bytes']} B with the trainer's keys, extras), files deleted without --keep-ckpt; "
          f"--long-budget-s cut 5 steps to {lr2['long_steps_run']} and says so")


RECHECK_BASE = "536fdd717befc841466f9f91e26fd965c0c60122"


def recheck_base_dir():
    """pretrained_sizing.py, pretrained_train.py and step_records.py at RECHECK_BASE in a temporary folder (the other
    modules come from src through PYTHONPATH)."""
    top = Path(subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "--show-toplevel"], text=True).strip())
    out = Path(tempfile.mkdtemp())
    for f in ("pretrained_sizing.py", "pretrained_train.py", "step_records.py"):
        rel = (HERE / f).relative_to(top).as_posix()
        src = subprocess.check_output(["git", "-C", str(HERE), "show", f"{RECHECK_BASE}:{rel}"], text=True)
        assert "deterministic" not in src and "attn_probe" not in src, f"{f} at RECHECK_BASE already has the flags"
        (out / f).write_text(src)
    return out


def _recheck_common(root, feats, wan):
    return ["--feats", str(feats), "--wan-dir", str(wan), "--keep", "0-1", "--hidden", "48", "--action-hidden", "16",
            "--heads", "2", "--head-dim", "24", "--global-batch", "4", "--sanity-batch", "4", "--device", "cpu",
            "--config", "dinov3", "--out", str(Path(root) / "RC"), "--state-dir", str(Path(root) / "RC-state")]


def _recheck_longrun(root, feats, wan, tag, extra=(), folder=HERE, env=None):
    cmd = [sys.executable, str(folder / "pretrained_sizing.py"), "longrun", "--m", "2", "--long-steps", "2",
           "--record-dir", str(Path(root) / "RCrec" / tag), "--row-file", str(Path(root) / "RC" / "rows" / f"{tag}.json"),
           *_recheck_common(root, feats, wan), *extra]
    return subprocess.run(cmd, env=env, capture_output=True, text=True)


SPLIT_CPU = ["--split-devices", "cpu,cpu", "--split-layer", "1"]


def check_recheck_off_equal_base(root, feats):
    """13. The re-check's run-side flags (--deterministic, --det-warnings, --attn-probe) off = the code before them
    (RECHECK_BASE, loaded from git), each side its own process from ONE state file: recorded long runs, one card and
    split, give records bit-equal in every recorded quantity (step_records.bit_equal: start hash, every step's loss,
    parts, pre-clip norm, clip coefficient and flag, batch and draw hashes, every gradient and update tensor) and the
    same rows and record meta apart from times and the record folder; the new record.json only adds the sha256 and
    "exact" entries. With --attn-probe on, the records are bit-equal again (the probe changes nothing computed or
    drawn) and the row and record carry the probe's report; on a CPU it names no backend (plumbing only)."""
    import step_records
    base = recheck_base_dir()
    wan = Path(root) / "wan-rc"
    fake_wan(wan)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONPATH": str(HERE)}
    env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    sweep = [sys.executable, str(HERE / "pretrained_sizing.py"), "sweep", "--m", "1", "--from-wan", "--row-file",
             str(Path(root) / "RC" / "rows" / "state.json"), *_recheck_common(root, feats, wan)]
    r = subprocess.run(sweep, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    runs = (("old-one", [], base), ("new-one", [], HERE), ("probe-one", ["--attn-probe"], HERE),
            ("old-split", SPLIT_CPU, base), ("new-split", SPLIT_CPU, HERE),
            ("probe-split", SPLIT_CPU + ["--attn-probe"], HERE))
    rows, recs = {}, {}
    for tag, extra, folder in runs:
        r = _recheck_longrun(root, feats, wan, tag, extra, folder, env)
        assert r.returncode == 0, (tag, r.stdout[-2000:] + r.stderr[-2000:])
        rows[tag] = json.loads((Path(root) / "RC" / "rows" / f"{tag}.json").read_text())
        recs[tag] = Path(root) / "RCrec" / tag / "dinov3-longrun-m2"
    assert torch.nn.functional.scaled_dot_product_attention is torch._C._nn.scaled_dot_product_attention
    drop = {"record_dir", "attention_backend", "host_assembly_s_per_step"}
    clean = lambda x: {k: v for k, v in strip(x).items() if k not in drop}
    n_q = 0
    for lay in ("one", "split"):
        be = step_records.bit_equal([recs[f"old-{lay}"], recs[f"new-{lay}"], recs[f"probe-{lay}"]])
        assert be["equal"], (lay, be["differing_quantities"][:20])
        n_q += sum(be["n_compared"].values())
        old, new, probe = (step_records.load(recs[f"{t}-{lay}"]) for t in ("old", "new", "probe"))
        assert "sha256" not in old["grads"] and "exact" not in old["steps"][0]
        assert [{k: v for k, v in s.items() if k != "exact"} for s in new["steps"]] == old["steps"]
        assert new["meta"] == old["meta"] == {k: v for k, v in probe["meta"].items() if k != "attention_backend"}
        assert "deterministic" not in new["meta"] and "deterministic" not in rows[f"new-{lay}"]
        assert {k: v for k, v in new.items() if k not in ("steps", "grads", "update")} == \
               {k: v for k, v in old.items() if k not in ("steps", "grads", "update")}
        for kind in ("grads", "update"):
            assert {k: v for k, v in new[kind].items() if k != "sha256"} == old[kind]
        assert clean(rows[f"old-{lay}"]) == clean(rows[f"new-{lay}"]) == clean(rows[f"probe-{lay}"]), lay
        assert "attention_backend" not in rows[f"new-{lay}"]
        ab = rows[f"probe-{lay}"]["attention_backend"]
        assert ab == probe["meta"]["attention_backend"] and ab["sdpa_calls"] > 0 and ab["distinct_calls"]
        assert ab["selected"] == ["None"] and all(c["can_use"] == {"flash": False, "efficient": False, "cudnn": False}
                                                  and "probe_error" not in c for c in ab["distinct_calls"])
        assert sum(c["calls"] for c in ab["distinct_calls"]) == ab["sdpa_calls"]
        assert ab["selected_how"] == S.SELECTED_HOW and ab["selected_how"].startswith("inferred, not observed")
        assert all(c["selected_how"] == S.SELECTED_HOW for c in ab["distinct_calls"])
    calls = rows["probe-one"]["attention_backend"]["sdpa_calls"]
    assert calls == rows["probe-split"]["attention_backend"]["sdpa_calls"]
    q, k, v = (torch.randn(2, 2, 5, 8, generator=torch.Generator().manual_seed(i)) for i in range(3))
    mask = torch.rand(5, 5, generator=torch.Generator().manual_seed(4)) > 0.3
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    pr = S.AttentionProbe()
    with pr.watch():
        got = torch.nn.functional.scaled_dot_product_attention(q, k, v, mask)
        got2 = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert torch.equal(ref, got) and torch.equal(ref, got2) and pr.calls == 2 and len(pr.seen) == 1
    assert torch.nn.functional.scaled_dot_product_attention is torch._C._nn.scaled_dot_product_attention
    print(f"13 ok: flags off = the code at {RECHECK_BASE[:7]} (sizing, trainer step, step_records), one card and split: "
          f"records bit-equal in all {n_q} recorded quantities, rows and record meta equal apart from times; with "
          f"--attn-probe ({calls} attention calls watched in the first micro-batch) the records are bit-equal again; "
          f"on a CPU the probe names no backend (plumbing only)")


def check_deterministic_flag(root, feats):
    """14. --deterministic on a CPU (the settings only; whether CUDA kernels repeat is the gate's question): strict and
    warn-only runs finish one card and split, with the settings in force read back into the row and record.json; the
    process stops with a clear error and writes nothing when CUBLAS_WORKSPACE_CONFIG is missing or not :4096:8, when
    warn-only has no --det-warnings, or when --det-warnings comes without the flag; the warnings file gets every
    distinct warning once (Python's and torch's) and a count of each; the launcher passes the flags on only when set."""
    wan = Path(root) / "wan-rc"
    base_env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONPATH": str(HERE)}
    base_env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    env = {**base_env, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    dw = Path(root) / "det-warnings-dinov3.txt"
    for tag, extra in (("strict-one", ["--deterministic", "strict"]),
                       ("strict-split", ["--deterministic", "strict", "--attn-probe"] + SPLIT_CPU),
                       ("warn-one", ["--deterministic", "warn-only", "--det-warnings", str(dw), "--long-steps", "1"])):
        r = _recheck_longrun(root, feats, wan, tag, extra, env=env)
        assert r.returncode == 0, (tag, r.stdout[-2000:] + r.stderr[-2000:])
        row = json.loads((Path(root) / "RC" / "rows" / f"{tag}.json").read_text())
        det = row["deterministic"]
        warn = tag.startswith("warn")
        assert row["outcome"] == "ok" and det["mode"] == ("warn-only" if warn else "strict")
        assert det["use_deterministic_algorithms"] and det["warn_only"] == warn
        assert det["cudnn_deterministic"] and not det["cudnn_benchmark"] and det["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        assert det["fill_uninitialized_memory"] and all(det["sdp_enabled"].values())
        assert det["det_warnings_file"] == (str(dw) if warn else None)
        meta = json.loads((Path(root) / "RCrec" / tag / "dinov3-longrun-m2" / "record.json").read_text())["meta"]
        assert meta["deterministic"] == det
    text = dw.read_text()
    assert text.startswith("# det-warnings: pid") and "--deterministic warn-only" in text and "# end pid" in text
    bad = (("no-env", ["--deterministic", "strict"], base_env, "CUBLAS_WORKSPACE_CONFIG=:4096:8"),
           ("wrong-env", ["--deterministic", "warn-only", "--det-warnings", str(dw)],
            {**base_env, "CUBLAS_WORKSPACE_CONFIG": ":16:8"}, "it is ':16:8'"),
           ("no-file", ["--deterministic", "warn-only"], env, "needs --det-warnings"),
           ("file-off", ["--det-warnings", str(dw)], env, "needs --deterministic"))
    for tag, extra, e, msg in bad:
        r = _recheck_longrun(root, feats, wan, tag, extra, env=e)
        assert r.returncode != 0 and msg in r.stderr and "ABORT" in r.stderr, (tag, r.stderr[-1500:])
        assert not (Path(root) / "RC" / "rows" / f"{tag}.json").exists() and not (Path(root) / "RCrec" / tag).exists()
    wf = Path(root) / "wl.txt"
    snippet = ("import sys, warnings, torch, pretrained_sizing as S; s = S.deterministic_setup('warn-only', sys.argv[1]); "
               "warnings.warn('made-up warning'); warnings.warn('made-up warning'); torch.zeros(2, 3, 4).T; "
               "print(torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(), "
               "torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)")
    r = subprocess.run([sys.executable, "-c", snippet, str(wf)], env=env, capture_output=True, text=True, cwd=HERE)
    assert r.returncode == 0 and r.stdout.split() == ["True", "True", "True", "False"], r.stdout + r.stderr
    lines = wf.read_text().splitlines()
    assert sum(1 for x in lines if x.startswith("WARNING UserWarning: made-up warning")) == 1
    assert any(x.startswith("COUNT 2 UserWarning: made-up warning") for x in lines)
    assert any(x.startswith("WARNING") and "x.T" in x for x in lines), lines
    before = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic,
              torch.backends.cudnn.benchmark)
    assert S.deterministic_setup("off") is None and not before[0]
    assert (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic,
            torch.backends.cudnn.benchmark) == before
    la = ["launch", "--feats", "f", "--wan-dir", "w", "--out", "o", "--state-dir", "s", "--long-steps", "2",
          "--record-dir", "r"]
    on = S.parser().parse_args(la + ["--deterministic", "strict", "--det-warnings", "dw.txt", "--attn-probe"])
    off = S.parser().parse_args(la)
    c_on = S._child_cmd(on, "longrun", "dinov3", 2, False, "r.json")
    assert "--deterministic" in c_on and "--attn-probe" in c_on and c_on[c_on.index("--det-warnings") + 1] == "dw.txt"
    c_sw = S._child_cmd(on, "sweep", "dinov3", 1, True, "r.json")
    assert c_sw[c_sw.index("--deterministic") + 1] == "strict" and "--attn-probe" not in c_sw
    for mode in ("sweep", "optstep", "longrun"):
        c = S._child_cmd(off, mode, "dinov3", 2, False, "r.json")
        assert not {"--deterministic", "--det-warnings", "--attn-probe"} & set(c)
    print("14 ok: --deterministic strict and warn-only run on a CPU (one card and split) and write the settings in "
          "force into the row and record.json; a missing or wrong CUBLAS_WORKSPACE_CONFIG, warn-only without a "
          "warnings file, or a warnings file without the flag stops the process before anything is written; the "
          "warnings file has each distinct warning once and its count (Python's and torch's); flag off touches no "
          "setting; the launcher passes the flags on only when set")


def main():
    torch.manual_seed(0)
    check_modal_app_container_import()
    check_options_units()
    check_full_size_names()
    check_classify()
    check_m_star()
    with tempfile.TemporaryDirectory() as root:
        d = Path(root) / "wan-a"
        check_load(d)
        check_widened_equivalence(d)
        check_other_keep(Path(root) / "wan-b")
        check_load_errors(root)
        feats = Path(root) / "feats"
        fake_cache(feats, ["suite_a", "suite_b"], ["dinov3"], np.random.default_rng(0), dims={"dinov3": EXTRA})
        check_sanity(feats)
        check_launcher(root, feats)
        check_sweep_gate_in_launcher(root)
        check_flags_off_equal_base(root, feats)
        check_options_on(root, feats)
        check_recheck_off_equal_base(root, feats)
        check_deterministic_flag(root, feats)
    print("all checks passed")


def test_all():
    main()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Tests of the encoder check's feature code (features.py, run_features.py). Run from src/:

  ENCODER_CHECK_E1_CODE=<folder with the release's modeling/processing/config files at the pinned revision> \
  ENCODER_CHECK_E2_CODE=<Spatial-AST checkout at the pinned commit> \
  /opt/homebrew/bin/python3.11 test_features.py -v

No weights, no datasets: the encoder tests build randomly initialised small copies of each encoder's real code (the
release's own classes with small sizes). Without the two variables those tests are skipped and say so.

Test-only stand-ins (named in the output): the Mac's Python has no einops, torchaudio or librosa and nothing may be
installed, but the released encoder files import them. When (and only when) a package does not import, this file puts a
minimal stand-in under its name before the release code is imported: einops pack/rearrange for exactly the patterns the
release uses; torchaudio Spectrogram, MelScale, AmplitudeToDB, fftconvolve (same formulas, torch.stft and torch.fft),
TimeMasking and FrequencyMasking (training only, they raise if called) and NO resample; librosa filters.mel (slaney) and
get_window. On the machine, with the real packages, the same tests run on the real ones. The stand-ins are never used
outside this file. What they cannot show on the Mac: torchaudio's resample (E1's 44.1 -> 16 kHz step) and the mel
filters matching torchaudio's; those tests skip and say so.
"""
from __future__ import annotations

import inspect
import json
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

os.environ.setdefault("USE_TF", "0")       # the Mac's transformers otherwise imports a broken tensorflow
os.environ.setdefault("USE_FLAX", "0")

import numpy as np

import _paths  # noqa: F401
import common
import features as F

E1_CODE = os.environ.get("ENCODER_CHECK_E1_CODE")
E2_CODE = os.environ.get("ENCODER_CHECK_E2_CODE")
CFG = common.load_config()


# ============================================================================================ test-only stand-ins
def _einops_standin():
    import torch
    m = types.ModuleType("einops")

    def rearrange(x, pattern, **ax):
        p = " ".join(pattern.split())
        if p == "b c f t -> b (f t) c":
            b, c, f, t = x.shape
            return x.permute(0, 2, 3, 1).reshape(b, f * t, c)
        if p == "(spl b) ... d -> b (spl ...) d":
            spl = ax["spl"]
            n = x.shape[0] // spl
            y = x.reshape(spl, n, *x.shape[1:])
            y = y.permute(1, 0, *range(2, y.ndim))
            return y.reshape(n, -1, x.shape[-1])
        if p == "(spl b) ... -> spl b ...":
            spl = ax["spl"]
            return x.reshape(spl, x.shape[0] // spl, *x.shape[1:])
        if p == "b (s k) d -> b s (k d)":
            b, sk, d = x.shape
            return x.reshape(b, sk // ax["k"], ax["k"] * d)
        if p == "b (s k) -> b s k":
            b, sk = x.shape
            return x.reshape(b, sk // ax["k"], ax["k"])
        raise NotImplementedError(f"einops stand-in has no pattern {pattern!r}")

    def pack(tensors, pattern):
        parts = pattern.split()
        if parts[0] != "*":
            raise NotImplementedError(pattern)
        n_tail = len(parts) - 1
        ps = [tuple(t.shape[: t.ndim - n_tail]) for t in tensors]
        return torch.cat([t.reshape(-1, *t.shape[t.ndim - n_tail:]) for t in tensors], dim=0), ps

    m.rearrange, m.pack, m.__standin__ = rearrange, pack, True
    return m


def _torchaudio_standin():
    import torch
    import torch.nn as nn
    ta = types.ModuleType("torchaudio")
    tr = types.ModuleType("torchaudio.transforms")
    fn = types.ModuleType("torchaudio.functional")

    class Spectrogram(nn.Module):
        def __init__(self, n_fft=400, hop_length=None, win_length=None, power=2.0, **kw):
            super().__init__()
            self.n_fft, self.win_length = n_fft, win_length or n_fft
            self.hop_length = hop_length or self.win_length // 2
            self.power = power
            self.register_buffer("window", torch.hann_window(self.win_length))

        def forward(self, w):
            shape = w.shape
            s = torch.stft(w.reshape(-1, shape[-1]), self.n_fft, self.hop_length, self.win_length, self.window, center=True,
                           pad_mode="reflect", normalized=False, onesided=True, return_complex=True)
            s = s.reshape(shape[:-1] + s.shape[-2:])
            return s if self.power is None else s.abs() ** self.power

    class MelScale(nn.Module):
        def __init__(self, n_mels=128, sample_rate=16000, f_min=0.0, f_max=None, n_stft=201, norm=None, mel_scale="htk"):
            super().__init__()
            if norm != "slaney" or mel_scale != "htk":
                raise NotImplementedError("stand-in: slaney norm, htk scale only")
            fb = F.mel_fbanks(n_stft, f_min, f_max or sample_rate // 2, n_mels, sample_rate)
            self.register_buffer("fb", torch.tensor(fb, dtype=torch.float32))

        def forward(self, spec):
            return torch.matmul(spec.transpose(-1, -2), self.fb).transpose(-1, -2)

    class AmplitudeToDB(nn.Module):
        def __init__(self, stype="power", top_db=None):
            super().__init__()
            self.multiplier = 10.0 if stype == "power" else 20.0
            self.top_db = top_db

        def forward(self, x):
            x_db = self.multiplier * torch.log10(torch.clamp(x, min=1e-10))
            if self.top_db is not None:
                shape = x_db.size()
                pc = shape[-3] if x_db.dim() > 2 else 1
                x_db = x_db.reshape(-1, pc, shape[-2], shape[-1])
                x_db = torch.max(x_db, (x_db.amax(dim=(-3, -2, -1)) - self.top_db).view(-1, 1, 1, 1))
                x_db = x_db.reshape(shape)
            return x_db

    class _TrainingOnly(nn.Module):
        def __init__(self, *a, **k):
            super().__init__()

        def forward(self, x):
            raise RuntimeError("stand-in: spec masking is for training only")

    def fftconvolve(x, y, mode="full"):
        if mode != "full":
            raise NotImplementedError(mode)
        n = x.size(-1) + y.size(-1) - 1
        return torch.fft.irfft(torch.fft.rfft(x, n=n) * torch.fft.rfft(y, n=n), n=n)

    def resample(*a, **k):
        raise NotImplementedError("stand-in has no resample: this step is checked on the machine only")

    tr.Spectrogram, tr.MelScale, tr.AmplitudeToDB = Spectrogram, MelScale, AmplitudeToDB
    tr.TimeMasking = tr.FrequencyMasking = _TrainingOnly
    fn.fftconvolve, fn.resample = fftconvolve, resample
    ta.transforms, ta.functional, ta.__standin__ = tr, fn, True
    return {"torchaudio": ta, "torchaudio.transforms": tr, "torchaudio.functional": fn}


def _librosa_standin():
    import scipy.signal
    lb = types.ModuleType("librosa")
    filt = types.ModuleType("librosa.filters")
    util = types.ModuleType("librosa.util")
    exc = types.ModuleType("librosa.util.exceptions")

    def hz_to_mel(f):
        f = np.asanyarray(f, dtype=np.float64)
        f_sp, min_log_hz, min_log_mel, logstep = 200.0 / 3, 1000.0, 15.0, np.log(6.4) / 27.0
        mels = f / f_sp
        return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-12) / min_log_hz) / logstep, mels)

    def mel_to_hz(m):
        m = np.asanyarray(m, dtype=np.float64)
        f_sp, min_log_hz, min_log_mel, logstep = 200.0 / 3, 1000.0, 15.0, np.log(6.4) / 27.0
        return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)

    def mel(*, sr, n_fft, n_mels=128, fmin=0.0, fmax=None, **kw):
        fmax = sr / 2.0 if fmax is None else fmax
        fftfreqs = np.linspace(0, sr / 2.0, 1 + n_fft // 2)
        mel_f = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
        fdiff = np.diff(mel_f)
        ramps = mel_f[:, None] - fftfreqs[None, :]
        w = np.zeros((n_mels, 1 + n_fft // 2))
        for i in range(n_mels):
            w[i] = np.maximum(0, np.minimum(-ramps[i] / fdiff[i], ramps[i + 2] / fdiff[i + 1]))
        w *= (2.0 / (mel_f[2: n_mels + 2] - mel_f[:n_mels]))[:, None]
        return w.astype(np.float32)

    def get_window(window, Nx, fftbins=True):
        return scipy.signal.get_window(window, Nx, fftbins=fftbins)

    class ParameterError(Exception):
        pass

    filt.mel, filt.get_window = mel, get_window
    exc.ParameterError = ParameterError
    util.exceptions = exc
    lb.filters, lb.util, lb.__standin__ = filt, util, True
    return {"librosa": lb, "librosa.filters": filt, "librosa.util": util, "librosa.util.exceptions": exc}


def _with_spec(mods: dict) -> dict:
    import importlib.machinery
    for name, m in mods.items():
        m.__spec__ = importlib.machinery.ModuleSpec(name, None)
    return mods


def install_standins() -> list:
    import transformers  # noqa: F401  (imported first, so its package checks see the real environment)
    used = []
    try:
        import einops  # noqa: F401
    except ImportError:
        sys.modules.update(_with_spec({"einops": _einops_standin()}))
        used.append("einops")
    try:
        import torchaudio  # noqa: F401
    except ImportError:
        sys.modules.update(_with_spec(_torchaudio_standin()))
        used.append("torchaudio")
    try:
        import librosa  # noqa: F401
    except ImportError:
        sys.modules.update(_with_spec(_librosa_standin()))
        used.append("librosa")
    return used


STANDINS = install_standins()
REAL_TORCHAUDIO = "torchaudio" not in STANDINS


# ============================================================================================ inputs, level rule, ref, store
def noise(seed, shape, scale=0.1):
    return (np.random.default_rng(seed).standard_normal(shape) * scale).astype(np.float32)


class TestInputsAndLevel(unittest.TestCase):
    def test_inputs(self):
        x = noise(0, (2, 1000))
        np.testing.assert_array_equal(F.make_input(x, "two_ear"), x)
        np.testing.assert_array_equal(F.make_input(x, "swapped"), x[::-1])
        oc = F.make_input(x, "one_channel")
        np.testing.assert_allclose(oc[0], (x[0].astype(np.float64) + x[1]) / 2, atol=1e-7)
        np.testing.assert_array_equal(oc[0], oc[1])
        with self.assertRaises(ValueError):
            F.make_input(x, "left_only")
        with self.assertRaises(ValueError):
            F.make_input(x[:1], "two_ear")

    def test_level_rule(self):
        x = noise(1, (2, 44100), 0.9)
        x[0] *= 3.0                                                  # left far louder, peaks over full scale
        target = float(CFG["level_rule"]["target_rms_dbfs"])
        for off in [0.0] + [float(v) for v in CFG["level_rule"]["readout_offsets_db"]]:
            y, g = F.apply_level_rule(x, target, off)
            self.assertEqual(y.dtype, np.float32)
            self.assertAlmostEqual(F.dbfs(F.rms_both(y)), target + off, places=4)
            self.assertAlmostEqual(g["rms_after_dbfs"], target + off, places=4)
            ratio = y / x                                            # one gain, both channels
            np.testing.assert_allclose(ratio, np.full_like(ratio, 10 ** (g["gain_db"] / 20)), rtol=1e-5)
            self.assertAlmostEqual(g["peak_after"], float(np.abs(y).max()), places=6)
            self.assertFalse(g["clipped"])
        y, g = F.apply_level_rule(x, 10.0)                           # far above full scale: stays float, no clipping
        self.assertGreater(np.abs(y).max(), 1.0)
        self.assertGreater(g["peak_after_dbfs"], 0)
        with self.assertRaises(ValueError):
            F.apply_level_rule(np.zeros((2, 100), np.float32), target)

    def test_offset_labels(self):
        self.assertEqual([F.offset_label(v) for v in (0, -10, 10)], ["0", "m10", "p10"])

    def test_readout_subset(self):
        uids = [common.scene_uid(l, 10, s, i) for l in ("R1", "R2", "R3") for s in ("train", "test_a", "test_b") for i in range(5)]
        uids += [common.scene_uid("R1", 30, "test_30", 0), "KA-clip_01"]
        cfg = {"level_rule": {"readout_n": {"R1": 3, "R2": 2}}}
        got = F.readout_subset(uids[::-1], cfg)
        self.assertEqual(got, ["R1-10-test_a-0000", "R1-10-test_a-0001", "R1-10-test_a-0002", "R2-10-test_b-0000", "R2-10-test_b-0001"])
        with self.assertRaises(ValueError):
            F.readout_subset(uids, {"level_rule": {"readout_n": {"R1": 6}}})

    def test_pooling(self):
        f = np.arange(12, dtype=np.float32).reshape(4, 3)
        np.testing.assert_array_equal(F.time_mean(f), np.array([4.5, 5.5, 6.5], np.float32))
        self.assertEqual(F.time_mean(f).dtype, np.float32)
        with self.assertRaises(ValueError):
            F.time_mean(np.zeros(3))


class TestRef(unittest.TestCase):
    sr, n_fft, hop, n_mels = 16000, 512, 160, 64

    def frames(self, x):
        return F.ref_frames(x, self.n_fft, self.hop, self.n_mels, self.sr)

    def test_ild_sign_and_ipd(self):
        n = noise(2, (16000 * 10,))
        r = self.frames(np.stack([n, 0.5 * n]))                       # left louder by 6.02 dB, same phase
        self.assertEqual(r["ild_ipd"].shape, (1001, 192))
        self.assertEqual(r["ild"].shape, (1001, 64))
        np.testing.assert_allclose(r["ild"], 20 * math.log10(2), atol=1e-3)
        np.testing.assert_allclose(r["ild_ipd"][:, :64], r["ild"])
        np.testing.assert_allclose(r["ild_ipd"][:, 64:128], 1.0, atol=1e-5)   # cos IPD
        np.testing.assert_allclose(r["ild_ipd"][:, 128:], 0.0, atol=1e-5)     # sin IPD
        s = self.frames(F.make_input(np.stack([n, 0.5 * n]), "swapped"))
        np.testing.assert_allclose(s["ild"], -r["ild"], atol=1e-4)
        o = self.frames(F.make_input(np.stack([n, 0.5 * n]), "one_channel"))
        np.testing.assert_allclose(o["ild"], 0.0, atol=1e-4)

    def test_ipd_sign(self):
        t = np.arange(16000 * 2) / 16000
        f0 = 1000.0
        left, right = np.sin(2 * np.pi * f0 * t), np.sin(2 * np.pi * f0 * (t - 0.0001))   # right lags: phase(L) - phase(R) > 0
        r = self.frames(np.stack([left, right]).astype(np.float32))
        band = int(np.argmax(F.mel_fbanks(257, 0, 8000, 64, 16000)[int(f0 / (16000 / 512))]))
        self.assertGreater(float(np.median(r["ild_ipd"][:, 128 + band])), 0.3)

    def test_30s_frames(self):
        r = self.frames(noise(3, (2, 16000 * 30)))
        self.assertEqual(r["ild_ipd"].shape, (3001, 192))

    def test_resample(self):
        self.assertEqual(F.ref_resample_16k(noise(4, (2, 441000)), 44100).shape, (2, 160000))

    @unittest.skipUnless(REAL_TORCHAUDIO, "torchaudio is not installed here (machine only): mel filters vs torchaudio's")
    def test_mel_matches_torchaudio(self):
        import torchaudio
        fb = torchaudio.functional.melscale_fbanks(257, 0.0, 8000.0, 64, 16000, norm="slaney", mel_scale="htk").numpy()
        np.testing.assert_allclose(F.mel_fbanks(257, 0.0, 8000.0, 64, 16000), fb, atol=1e-6)


class TestStoreAndRunner(unittest.TestCase):
    def test_store_merge_dedupe(self):
        with tempfile.TemporaryDirectory() as d:
            st = F.FeatureStore(d, "ref")
            st.write_part("ild", "two_ear", 0.0, ["b", "a"], np.array([[1.0], [2.0]]))
            st.write_part("ild", "two_ear", 0.0, ["a"], np.array([[3.0]]))           # rerun of a after a stop: newer wins
            counts = st.merge(["a", "b"])
            uids, X = F.read_pooled(Path(d) / "features/ref/ild/two_ear/0/pooled.npz")
            self.assertEqual(uids, ["a", "b"])
            np.testing.assert_array_equal(X, np.array([[3.0], [1.0]], np.float32))
            self.assertEqual(X.dtype, np.float32)
            self.assertEqual(list(counts.values()), [2])

    def test_run_features_ref_end_to_end(self):
        import run_features
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            lst = []
            for i, (uid, secs) in enumerate([("R1-10-test_a-0000", 10), ("R2-10-test_b-0000", 10), ("R1-30-test_30-0000", 30)]):
                x = noise(10 + i, (2, 44100 * secs), 2.0)            # peaks far over full scale, as the scored renders
                F.write_wav(d / "audio" / f"{uid}.wav", x, 44100)
                lst.append({"uid": uid, "wav": f"audio/{uid}.wav"})
            (d / "list.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lst), encoding="utf-8")
            args = ["--run", str(d), "--file-list", str(d / "list.jsonl"), "--encoder", "ref", "--batch-size", "2", "--device", "cpu"]
            self.assertEqual(run_features.main(args + ["--frames"]), 0)
            root = d / "features" / "ref"
            for tap, dim in (("ild_ipd", 192), ("ild", 64)):
                for inp in F.INPUTS:
                    uids, X = F.read_pooled(root / tap / inp / "0" / "pooled.npz")
                    self.assertEqual(uids, [r["uid"] for r in lst])
                    self.assertEqual(X.shape, (3, dim))
                fr = np.load(root / tap / "two_ear" / "0" / "frames" / "R1-30-test_30-0000.npy")
                self.assertEqual(fr.shape, (3001, dim))
                np.testing.assert_allclose(F.time_mean(fr), F.read_pooled(root / tap / "two_ear" / "0" / "pooled.npz")[1][2], rtol=1e-5, atol=1e-5)
                self.assertEqual(json.loads((root / tap / "two_ear" / "0" / "frames_meta.json").read_text())["frame_rate_hz"], 100.0)
                self.assertFalse((root / tap / "swapped" / "0" / "frames").exists())
            gains = [json.loads(l) for l in (root / "gains.jsonl").read_text().splitlines()]
            self.assertEqual(len(gains), 9)
            for g in gains:
                self.assertAlmostEqual(g["rms_after_dbfs"], -20.0, places=3)
            u, Xs = F.read_pooled(root / "ild" / "swapped" / "0" / "pooled.npz")
            u, Xt = F.read_pooled(root / "ild" / "two_ear" / "0" / "pooled.npz")
            np.testing.assert_allclose(Xs, -Xt, atol=1e-3)            # swapped flips the level difference
            n_prog = len((root / "progress.jsonl").read_text().splitlines())
            self.assertEqual(run_features.main(args), 0)              # resume: nothing left to run
            self.assertEqual(len((root / "progress.jsonl").read_text().splitlines()), n_prog)
            timing = json.loads((root / "timing.json").read_text())
            self.assertEqual([t["n_files"] for t in timing["pass"]], [3, 0])
            self.assertEqual(run_features.main(args + ["--offsets=-10,10", "--inputs", "two_ear"]), 0)
            for lab, want in (("m10", -30.0), ("p10", -10.0)):
                self.assertEqual(F.read_pooled(root / "ild" / "two_ear" / lab / "pooled.npz")[1].shape, (3, 64))
            gains = [json.loads(l) for l in (root / "gains.jsonl").read_text().splitlines()]
            self.assertEqual(sorted({round(g["rms_after_dbfs"], 3) for g in gains}), [-30.0, -20.0, -10.0])
            self.assertEqual(run_features.main(args + ["--timing-batch"]), 0)
            self.assertIn("timing_batch", json.loads((root / "timing.json").read_text()))
            with self.assertRaises(SystemExit):
                run_features.main(args + ["--offsets", "5"])

    def _ref_run(self, d, uids, spec=None, config=None):
        import run_features
        lst = []
        for i, uid in enumerate(uids):
            F.write_wav(d / "audio" / f"{uid}.wav", noise(40 + i, (2, 44100 * 2), 0.3), 44100)
            r = {"uid": uid, "wav": f"audio/{uid}.wav"}
            if spec:
                r.update(spec(uid))
            lst.append(r)
        (d / "list.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lst), encoding="utf-8")
        args = ["--run", str(d), "--file-list", str(d / "list.jsonl"), "--encoder", "ref", "--batch-size", "2", "--device", "cpu"]
        if config:
            args += ["--config", str(config)]
        return run_features, args

    def test_frames_after_timing_batch(self):
        """The review's case: a timing batch on some files, then the main pass with --frames: every file gets frames."""
        import yaml
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            cfg = common.load_config()
            cfg["features"]["timing_batch"] = 2
            (d / "cfg.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
            uids = [f"R1-10-train-{i:04d}" for i in range(5)]
            rf, args = self._ref_run(d, uids, config=d / "cfg.yaml")
            self.assertEqual(rf.main(args + ["--timing-batch"]), 0)            # two files, no frames asked
            root = d / "features" / "ref"
            self.assertFalse((root / "ild" / "two_ear" / "0" / "frames").exists())
            n_prog = len((root / "progress.jsonl").read_text().splitlines())
            self.assertEqual(rf.main(args + ["--frames"]), 0)
            for tap in ("ild_ipd", "ild"):
                for u in uids:
                    self.assertTrue((root / tap / "two_ear" / "0" / "frames" / f"{u}.npy").exists(), (tap, u))
                self.assertEqual(F.read_pooled(root / tap / "two_ear" / "0" / "pooled.npz")[0], uids)
            # the two files of the timing batch were not pooled twice: 5 uids x 3 inputs in all
            self.assertEqual(len((root / "progress.jsonl").read_text().splitlines()), 15)
            self.assertGreater(15, n_prog)
            self.assertEqual(len((root / "gains.jsonl").read_text().splitlines()), 15)
            self.assertTrue(F.FeatureStore(d, "ref").has_frames(uids[0]))
            self.assertEqual(rf.main(args + ["--frames"]), 0)                  # nothing left
            self.assertEqual(len((root / "progress.jsonl").read_text().splitlines()), 15)

    def test_frames_flag_in_list_and_missing_frame_file_reruns(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            uids = ["R1-10-train-0000", "R1-10-train-0001"]
            rf, args = self._ref_run(d, uids, spec=lambda u: {"inputs": {"two_ear": [0.0]}, "frames": u.endswith("0")})
            self.assertEqual(rf.main(args), 0)                                # no --frames: the flagged file only
            root = d / "features" / "ref"
            self.assertTrue((root / "ild" / "two_ear" / "0" / "frames" / f"{uids[0]}.npy").exists())
            self.assertFalse((root / "ild" / "two_ear" / "0" / "frames" / f"{uids[1]}.npy").exists())
            (root / "ild" / "two_ear" / "0" / "frames" / f"{uids[0]}.npy").unlink()    # one tap's frames lost
            self.assertEqual(rf.main(args), 0)
            self.assertTrue(F.FeatureStore(d, "ref").has_frames(uids[0]))

    def test_inputs_per_file_from_the_list(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            specs = {"R1-10-train-0000": {"two_ear": [0.0]},
                     "R1-10-test_a-0000": {"two_ear": [0.0, -10.0, 10.0], "swapped": [0.0], "one_channel": [0.0]}}
            rf, args = self._ref_run(d, list(specs), spec=lambda u: {"inputs": specs[u]})
            self.assertEqual(rf.main(args), 0)
            root = d / "features" / "ref"
            def got(inp, lab):
                p = root / "ild" / inp / lab / "pooled.npz"
                return F.read_pooled(p)[0] if p.exists() else []
            self.assertEqual(got("two_ear", "0"), list(specs))
            self.assertEqual(got("swapped", "0"), ["R1-10-test_a-0000"])
            self.assertEqual(got("one_channel", "0"), ["R1-10-test_a-0000"])
            self.assertEqual(got("two_ear", "m10"), ["R1-10-test_a-0000"])
            self.assertEqual(got("two_ear", "p10"), ["R1-10-test_a-0000"])
            self.assertEqual(len((root / "gains.jsonl").read_text().splitlines()), 6)
            # --inputs narrows the list's needs
            rf.main(args + ["--inputs", "one_channel"])
            self.assertEqual(len((root / "gains.jsonl").read_text().splitlines()), 6)
            with self.assertRaises(SystemExit):                                # an unknown offset in a list line
                rf, args2 = self._ref_run(d / "x", ["R1-10-train-0000"], spec=lambda u: {"inputs": {"two_ear": [3.0]}})
                rf.main(args2)


class TestE2CheckpointLoading(unittest.TestCase):
    """Pin check and weights_only loading, on a small fake checkpoint (a torch module; no Spatial-AST code needed)."""

    def setUp(self):
        import torch
        self.torch = torch
        self.tmp = tempfile.TemporaryDirectory()
        self.p = Path(self.tmp.name) / "finetuned.pth"
        torch.manual_seed(0)
        self.src = torch.nn.Linear(3, 2)

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, **extra):
        self.torch.save({"model": self.src.state_dict(), **extra}, self.p)
        return F.sha256_file(self.p), self.p.stat().st_size

    def test_loads_with_namespace_and_pins(self):
        import argparse
        sha, n = self.save(args=argparse.Namespace(lr=1e-3, name="x"))      # main_finetune.py saves its args
        dst = self.torch.nn.Linear(3, 2)
        info = F.load_e2_checkpoint(dst, self.p, sha, n)
        self.assertEqual(info["unexpected_keys"], [])
        self.assertTrue(self.torch.equal(dst.weight, self.src.weight))

    def test_sha_and_size_mismatch_refused_before_unpickling(self):
        sha, n = self.save()
        calls = []
        real = self.torch.load
        self.torch.load = lambda *a, **k: calls.append(1) or real(*a, **k)
        try:
            with self.assertRaisesRegex(RuntimeError, "sha256"):
                F.load_e2_checkpoint(self.torch.nn.Linear(3, 2), self.p, "0" * 64, n)
            with self.assertRaisesRegex(RuntimeError, "bytes"):
                F.load_e2_checkpoint(self.torch.nn.Linear(3, 2), self.p, sha, n + 1)
        finally:
            self.torch.load = real
        self.assertEqual(calls, [])

    def test_global_not_on_the_allow_list_refused_by_name(self):
        import fractions
        sha, n = self.save(note=fractions.Fraction(1, 3))
        with self.assertRaisesRegex(RuntimeError, "fractions.Fraction"):
            F.load_e2_checkpoint(self.torch.nn.Linear(3, 2), self.p, sha, n)
        # the same file loads when that global is allowed explicitly (the allow list is the only gate)
        F.load_e2_checkpoint(self.torch.nn.Linear(3, 2), self.p, sha, n, allowed_globals=("fractions.Fraction",))
        self.assertEqual(F.E2_ALLOWED_GLOBALS, ("argparse.Namespace",))


# ============================================================================================ E1: MiDashengLM-Spatial
@unittest.skipUnless(E1_CODE, "ENCODER_CHECK_E1_CODE not set: the E1 tests need the release's code files")
class TestE1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.rel = F.import_e1_release(E1_CODE, CFG["encoders"]["e1"]["code_sha256"])   # also checks the code pins
        cls.real_config = F.e1_config(cls.rel, Path(E1_CODE) / "config.json")
        C = cls.rel.configuration.MiDashengLMSpatialConfig
        cls.config = C(audio_encoder_config=dict(embed_dim=64, depth=4, num_heads=4),
                       spatial_audio_encoder_config=dict(embed_dim=32, depth=4, num_heads=4, input_channels=1),
                       text_config=dict(hidden_size=40, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
                                        num_key_value_heads=2, vocab_size=160, max_position_embeddings=64,
                                        rope_scaling={"mrope_section": [1, 2, 2], "rope_type": "default", "type": "default"}),
                       num_fusions=4, audio_token_id=151)
        torch.manual_seed(0)
        cls.model = cls.rel.modeling.MiDashengLMSpatialModel(cls.config).eval()
        with torch.no_grad():                                    # non-trivial batch-norm statistics
            for m in cls.model.modules():
                if isinstance(m, torch.nn.BatchNorm2d):
                    m.running_mean.uniform_(-60, -20)
                    m.running_var.uniform_(100, 400)
        cls.enc = F.build_e1_encoder(cls.rel, cls.config).eval()
        cls.enc_sd = {k: v for k, v in cls.model.state_dict().items() if not k.startswith("decoder.")}
        cls.enc.load_state_dict(cls.enc_sd, strict=True)
        cls.inputs = {}
        for secs in (10, 30):
            arr = [noise(20 + secs + b, (2, 16000 * secs), 0.05) for b in range(2)]
            cls.inputs[secs] = F.e1_batch(cls.rel, arr, cls.config.audio_channels, cls.config.min_audio_duration, 16000)

    def test_code_reading_of_plan(self):
        """PLAN's reading, from the release's own code and config.json."""
        src = inspect.getsource(self.rel.modeling.MiDashengLMSpatialModel._forward_audio_encoder)
        self.assertIn("self.spatial_audio_encoder._forward_spec0(", src)
        self.assertIn("self.spatial_audio_encoder._forward_spec1(", src)
        self.assertNotIn("self.spatial_audio_encoder(", src)
        self.assertIn("x = self.mlp_fusion(x2) + x1", src)
        self.assertIn("x = x[:, :max_length, :]", src)
        self.assertIn("self.audio_projector(x, attns)", src)
        self.assertIn("x = self.norm(x)", inspect.getsource(self.rel.sae.AudioTransformer._forward_spec1))
        for c in (self.real_config.spatial_audio_encoder_config, self.real_config.audio_encoder_config):
            self.assertEqual((c.target_length, c.hop_size, c.sample_rate, c.eval_avg, c.pooling), (1008, 160, 16000, "cat", None))
            self.assertEqual(c.target_length * c.hop_size / c.sample_rate, 10.08)
        self.assertEqual((self.real_config.spatial_audio_encoder_config.embed_dim, self.real_config.audio_encoder_config.embed_dim,
                          self.real_config.text_config.hidden_size, self.real_config.subsample_factor), (768, 1280, 3584, 5))

    def test_encoder_copy_has_the_release_keys(self):
        rel_keys = {k for k in self.model.state_dict() if not k.startswith("decoder.")}
        self.assertEqual(set(self.enc.state_dict()), rel_keys)
        idx = json.loads((Path(E1_CODE) / "model.safetensors.index.json").read_text())["weight_map"]
        import copy                                               # the real config.json's depths and layout; small widths
        cfg = copy.deepcopy(self.real_config)                     # (key names do not depend on widths)
        cfg.audio_encoder_config.embed_dim, cfg.audio_encoder_config.num_heads = 64, 4
        cfg.spatial_audio_encoder_config.embed_dim, cfg.spatial_audio_encoder_config.num_heads = 32, 4
        cfg.text_config.hidden_size = 40
        real = F.build_e1_encoder(self.rel, cfg)
        self.assertEqual((real.depth_sem, real.depth_spa, real.num_fusions), (32, 12, 4))
        self.assertEqual(set(real.state_dict()), {k for k in idx if not k.startswith("decoder.")})

    def test_spatial_forward_never_called_norm_once(self):
        calls = {"fwd": 0, "norm": 0}
        h1 = self.model.spatial_audio_encoder.register_forward_hook(lambda *a: calls.__setitem__("fwd", calls["fwd"] + 1))
        h2 = self.model.spatial_audio_encoder.norm.register_forward_hook(lambda *a: calls.__setitem__("norm", calls["norm"] + 1))
        try:
            with self.torch.no_grad():
                self.model._forward_audio_encoder(*self.inputs[30])
        finally:
            h1.remove()
            h2.remove()
        self.assertEqual(calls, {"fwd": 0, "norm": 1})

    def check_taps(self, secs, n_frames, hook_shape):
        iv, al = self.inputs[secs]
        taps = F.e1_forward_taps(self.enc, iv, al)
        D_spa, D_sem, H = 32, 64, 40
        self.assertEqual(taps["t1_hook_shape"], hook_shape)
        self.assertEqual(tuple(taps["t1"].shape), (2, n_frames, D_spa))
        self.assertEqual(tuple(taps["t2"].shape), (2, n_frames, D_sem))
        self.assertEqual(tuple(taps["t3"].shape), (2, n_frames // 5, H))
        n_tok = self.rel.processing.calculate_mel_frames_dasheng(16000 * secs)       # the processor's audio token count
        self.assertEqual(taps["t3"].shape[1], n_tok)
        with self.torch.no_grad():                                # T3 = the release model's own output
            ref, _ = self.model._forward_audio_encoder(iv, al)
        self.assertTrue(self.torch.equal(taps["t3"], ref))
        x1, x2 = self.recompute(iv, al)
        L = n_frames
        self.assertTrue(self.torch.allclose(taps["t1"], x2[:, :L], atol=0, rtol=0))
        with self.torch.no_grad():
            self.assertTrue(self.torch.allclose(taps["t2"], self.enc.mlp_fusion(taps["t1"]) + x1[:, :L], atol=1e-6))
        return taps

    def recompute(self, iv, al):
        """The release's _forward_audio_encoder body, step by step on the release model, up to x1 and x2."""
        m = self.model
        with self.torch.no_grad():
            audios, audio_length = m._pad_short_audios(iv, al)
            sem_model = m.audio_encoder.model
            audio_sem = m._apply_per_channel_bn(m.front_end_sem(audios), m.audio_scalar_sem)
            audio_spa = m.conv_downsample(m._apply_per_channel_bn(m.front_end_spa(audios), m.audio_scalar_spa))
            x1, hs1, fwd1, mask1, sp1 = sem_model._forward_spec0(audio_sem, audio_length)
            x2, hs2, fwd2, mask2, sp2 = m.spatial_audio_encoder._forward_spec0(audio_spa, audio_length)
            n1, n2 = m.depth_sem // m.num_fusions, m.depth_spa // m.num_fusions
            for i in range(m.num_fusions):
                x1 = sem_model.blocks[i * n1:(i + 1) * n1](x1, **fwd1)
                x2 = m.spatial_audio_encoder.blocks[i * n2:(i + 1) * n2](x2, **fwd2)
                x2 = m.mlps[i](x1) + x2
            x1 = sem_model._forward_spec1(x1, audio_length, hs1, mask1, sp1, **fwd1)
            x2 = m.spatial_audio_encoder._forward_spec1(x2, audio_length, hs2, mask2, sp2, **fwd2)
        return x1, x2

    def test_taps_10s(self):
        self.check_taps(10, 250, (2, 250, 32))

    def test_taps_30s_chunks(self):
        taps = self.check_taps(30, 750, (6, 252, 32))
        self.assertEqual(taps["t1"].shape[1], 750)

    def test_mixed_lengths_refused(self):
        iv, al = self.inputs[10]
        with self.assertRaises(ValueError):
            F.e1_forward_taps(self.enc, iv, self.torch.tensor([160000, 150000]))

    def test_weight_loader(self):
        from safetensors.torch import save_file
        torch = self.torch
        sd = self.model.state_dict()
        shard_of = lambda k: ("model-00001-of-00007.safetensors" if k.startswith("audio_encoder.") else   # noqa: E731
                              "model-00002-of-00007.safetensors" if k.startswith("decoder.") else "model-00007-of-00007.safetensors")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            wm = {k: shard_of(k) for k in sd}
            for s in sorted(set(wm.values())):
                save_file({k: v.detach().clone().contiguous() for k, v in sd.items() if wm[k] == s}, str(d / s))
            pins = {s: F.sha256_file(d / s) for s in set(wm.values())}
            (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
            torch.manual_seed(1)
            fresh = F.build_e1_encoder(self.rel, self.config)
            opened = []
            info = F.load_e1_weights(fresh, d, pins, opened)
            self.assertEqual(opened, ["model-00001-of-00007.safetensors", "model-00007-of-00007.safetensors"])  # never the decoder's shard
            self.assertEqual(info["not_loaded_top_modules"], ["decoder"])
            for k, v in fresh.state_dict().items():
                self.assertTrue(torch.equal(v, sd[k]), k)
            bad = dict(pins)
            bad["model-00007-of-00007.safetensors"] = "0" * 64
            with self.assertRaises(RuntimeError):
                F.load_e1_weights(F.build_e1_encoder(self.rel, self.config), d, bad)
            wm2 = dict(wm)
            del wm2["spatial_audio_encoder.norm.weight"]
            (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm2}))
            with self.assertRaises(KeyError):
                F.load_e1_weights(F.build_e1_encoder(self.rel, self.config), d, pins)
            wm3 = dict(wm, **{"spatial_audio_encoder.outputlayer.weight": "model-00007-of-00007.safetensors"})
            (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm3}))
            with self.assertRaises(KeyError):
                F.load_e1_weights(F.build_e1_encoder(self.rel, self.config), d, pins)
            wm4 = dict(wm, **{"spatial_audio_encoder.norm.weight": "model-00001-of-00007.safetensors"})   # indexed in the wrong shard
            (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm4}))
            with self.assertRaises(KeyError):
                F.load_e1_weights(F.build_e1_encoder(self.rel, self.config), d, pins)

    def test_real_index_names_the_two_shards(self):
        wm = json.loads((Path(E1_CODE) / "model.safetensors.index.json").read_text())["weight_map"]
        shards = sorted({s for k, s in wm.items() if not k.startswith("decoder.")})
        self.assertEqual(shards, ["model-00001-of-00007.safetensors", "model-00007-of-00007.safetensors"])
        self.assertFalse(any(k.startswith("spatial_audio_encoder.outputlayer") for k in wm))

    @unittest.skipUnless(REAL_TORCHAUDIO, "torchaudio is not installed here (machine only): E1's 44.1 -> 16 kHz step")
    def test_resample_16k(self):
        self.assertEqual(F.e1_resample_16k(noise(5, (2, 441000)), 44100).shape, (2, 160000))


# ============================================================================================ E2: Spatial-AST
@unittest.skipUnless(E2_CODE, "ENCODER_CHECK_E2_CODE not set: the E2 tests need the Spatial-AST checkout")
class TestE2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.sast = F.import_spatial_ast(E2_CODE)
        torch.manual_seed(0)
        cls.model = F.build_e2(cls.sast, depth=1, mlp_ratio=1.0, num_classes=10).eval()
        with torch.no_grad():
            cls.model.pos_embed.normal_(0, 0.02)
            cls.model.bn.running_mean.uniform_(-60, -20)
            cls.model.bn.running_var.uniform_(100, 400)

    def test_code_reading(self):
        src = inspect.getsource(self.sast.SpatialAST.forward)
        for line in ("waveforms = torchaudio.functional.fftconvolve(waveforms, reverbs, mode='full')[..., :waveforms.shape[-1]]",
                     "dis_token = x[:, 0]", "doa_token = x[:, 1]", "cls_tokens = x[:, 2]",
                     "doa_token = self.doa_norm(doa_token)", "azimuth = self.azimuth_head(doa_token)",
                     "if x.shape[2] < self.target_frame:"):
            self.assertIn(line, src)
        self.assertEqual(F.e2_check_layout(self.model), (64, 8))
        self.assertEqual(self.model.target_frame, 1024)

    def test_unit_impulse_equals_post_rir(self):
        W = self.torch.from_numpy(noise(30, (2, 2, 320000)))
        a_tok, a_dir = F.e2_forward_post_rir(self.model, W)
        b_tok, b_dir = F.e2_forward_unit_impulse(self.model, W)
        self.assertEqual(tuple(a_tok.shape), (2, 512, 768))
        self.assertEqual(tuple(a_dir.shape), (2, 768))
        scale = float(a_tok.abs().max())
        self.assertLess(float((a_tok - b_tok).abs().max()), 1e-3 * scale)
        self.assertLess(float((a_dir - b_dir).abs().max()), 1e-3 * float(a_dir.abs().max()))

    def test_windows_joined(self):
        x = noise(31, (2, 32000 * 30))
        res = F.e2_files(self.model, [x, x[:, : 32000 * 10]], 10.0, "cpu")
        self.assertEqual(res[0]["patches"].shape, (192, 768))
        self.assertEqual(res[1]["patches"].shape, (64, 768))
        self.assertEqual(res[0]["n_windows"], 3)
        steps, dirs = [], []
        for w in range(3):                                         # each 10.0 s window alone
            tok, d = F.e2_forward_post_rir(self.model, self.torch.from_numpy(x[None, :, w * 320000:(w + 1) * 320000].copy()))
            steps.append(F.e2_patch_steps(tok, 64, 8)[0].numpy())
            dirs.append(d[0].numpy())
        np.testing.assert_allclose(res[0]["patches"], np.concatenate(steps), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(res[0]["dirtoken"], np.mean(dirs, axis=0), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(res[1]["patches"], steps[0], rtol=1e-4, atol=1e-4)

    def test_patch_steps_are_time_major(self):
        torch = self.torch
        tok = torch.arange(512, dtype=torch.float32).reshape(1, 512, 1).repeat(1, 1, 2)
        s = F.e2_patch_steps(tok, 64, 8)
        self.assertEqual(float(s[0, 0, 0]), 3.5)                    # tokens 0..7 = time step 0, its 8 frequency patches
        self.assertEqual(float(s[0, 63, 0]), 507.5)

    def test_partial_last_window(self):
        w, keep = F.e2_windows(noise(32, (2, 32000 * 25)), 10.0, 64)
        self.assertEqual(w.shape, (3, 2, 320000))
        self.assertEqual(keep, [64, 64, 32])
        self.assertTrue(np.all(w[2, :, 160000:] == 0))
        w, keep = F.e2_windows(noise(33, (2, 32000 * 30)), 10.0, 64)
        self.assertEqual(keep, [64, 64, 64])

    def test_resample_32k(self):
        self.assertEqual(F.e2_resample(noise(34, (2, 441000)), 44100).shape, (2, 320000))

    def test_checkpoint_loader(self):
        torch = self.torch
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "finetuned.pth"
            sd = self.model.state_dict()
            torch.save({"model": dict(sd, extra_key=torch.zeros(1))}, p)
            torch.manual_seed(5)
            other = F.build_e2(self.sast, depth=1, mlp_ratio=1.0, num_classes=10)
            info = F.load_e2_checkpoint(other, p, F.sha256_file(p), p.stat().st_size)
            self.assertEqual(info["unexpected_keys"], ["extra_key"])
            for k, v in other.state_dict().items():
                self.assertTrue(torch.equal(v, sd[k]), k)
            torch.save({"model": {k: v for k, v in sd.items() if k != "doa_norm.weight"}}, p)
            with self.assertRaises(KeyError):
                F.load_e2_checkpoint(F.build_e2(self.sast, depth=1, mlp_ratio=1.0, num_classes=10), p, F.sha256_file(p), p.stat().st_size)


if __name__ == "__main__":
    print(f"test-only stand-ins in use: {STANDINS or 'none'}; E1 code: {E1_CODE or 'not set'}; E2 code: {E2_CODE or 'not set'}",
          file=sys.stderr)
    unittest.main()

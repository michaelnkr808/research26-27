"""Does the starting noise of different models coincide at one evaluation seed? Calls src/rollout.request_noise (needs
torch; run with the training venv's Python from this folder's parent: python analysis/noise_prefix_check.py). Prints,
for seeds 41, 42, 43 and the input channel counts given (default 48, 58, 64, 68, 74), whether the action noise is the
same tensor and whether the first 48 video channels (the VAE latent channels, which every model has) are the same
values as the 48-channel model's. CPU generator only; no records are read."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
import rollout as R


def main(argv=None):
    chans = [int(x) for x in (argv or sys.argv[1:])] or [48, 58, 64, 68, 74]
    base = chans[0]
    for seed in (41, 42, 43):
        v0, a0 = R.request_noise(seed, base)
        for ch in chans[1:]:
            v, a = R.request_noise(seed, ch)
            print(f"seed {seed}: channels {base} vs {ch}: action noise equal {bool(torch.equal(a0, a))}; first {base} "
                  f"video channels equal {bool(torch.equal(v0, v[:base]))} (largest absolute difference "
                  f"{float((v0 - v[:base]).abs().max()):.3g}); video shape {tuple(v.shape)}")
    va, vb = R.request_noise(41, base)[0], R.request_noise(42, base)[0]
    print(f"seed 41 vs 42 at {base} channels: video noise equal {bool(torch.equal(va, vb))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

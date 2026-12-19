"""Test of jobs/render.py: the runs it accepts are exactly the PLAN's four (experiments/2026-12-10-sixteen-layer-runs/
PLAN.md "Runs", written out below from the PLAN text, not from render.py); every replacement matches the 8-layer template
the stated number of times; each rendered Job parses as YAML and carries the GPU resource, the 80 GB pin, micro-batch,
kept blocks, mask, steps, checkpoint interval, TTL, names and output folder that RUN.md gives; the FIT stop's awk program
reads step lines as intended. Renders into a temporary folder only.
Run (Mac): /opt/homebrew/bin/python3.11 jobs/test_render.py   (from the experiment folder)
"""
import contextlib
import io
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render as R  # noqa: E402

PLAN_RUNS = {("none", "J"), ("dinov3", "J"), ("none", "F"), ("dinov3", "F")}
TRIED_CONFIGS = ("none", "dinov3", "c-radiov4", "siglip2", "dinov3+c-radiov4", "dinov3+siglip2", "")
TRIED_MASKS = ("J", "F", "j", "f", "all", "first_frame", "")
EXPECT = {
    "none": {"ckpt": 300, "cap_h": 101, "mem": ("40Gi", "48Gi")},
    "dinov3": {"ckpt": 300, "cap_h": 102, "mem": ("48Gi", "56Gi")},
}
BASE_COMMIT = "af0e220bff1d45c3082d0cac091b668b8cc4982b"


def run(args, out):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            return R.render(args + ["--out-dir", out])
    except SystemExit as e:
        return 1 if e.code not in (0, None) else 0


def main_container(doc):
    return doc["spec"]["template"]["spec"]["containers"][0]


def env_of(doc):
    return {e["name"]: e.get("value") for e in main_container(doc)["env"]}


def test_accepted_runs_equal_plan():
    accepted = set()
    with tempfile.TemporaryDirectory() as t:
        for c in TRIED_CONFIGS:
            for m in TRIED_MASKS:
                if run(["train", c, m], t) == 0:
                    accepted.add((c, m))
        assert run(["train", "none"], t) != 0 and run(["train", "none", "J", "extra"], t) != 0
    assert accepted == PLAN_RUNS, (sorted(accepted - PLAN_RUNS), sorted(PLAN_RUNS - accepted))
    assert set(R.RUNS) == PLAN_RUNS and len(R.RUNS) == 4
    print(f"render.py accepts exactly the PLAN's {len(PLAN_RUNS)} runs")


def test_replacements_exact():
    text = R.TEMPLATE.read_text()
    _, body = R.body_of(text)
    for old, new, count in R.REPLACEMENTS:
        assert body.count(old) == count, (count, body.count(old), old[:80])
    derived_body = R.body_of(R.derive(text)[len(R.HDR):])[1]
    for old, new, count in R.REPLACEMENTS:
        assert derived_body.count(new) >= count, new[:80]
    head = text[:len(text) - len(body)]
    for i, (old, _, _) in enumerate(R.REPLACEMENTS):
        broken = head + body.replace(old, old + old, 1)
        try:
            R.derive(broken)
            raise AssertionError(f"replacement {i} still rendered on a template where its anchor appears twice")
        except R.RenderError:
            pass
    print(f"all {len(R.REPLACEMENTS)} replacements match the template exactly as often as stated; a changed anchor stops "
          f"the render")


def test_arithmetic():
    assert R.ckpt_every(8.250) == 300 and R.ckpt_every(8.142) == 300
    assert 2700 / 8.250 == 327.27272727272725 and round(2700 / 8.142, 2) == 331.61
    assert R.n_writes(21696, 300) == 72
    proj_d = 21696 * 8.250 + 72 * 55.1
    proj_n = 21696 * 8.142 + 72 * 64.0
    assert round(proj_d, 1) == 182959.2 and round(proj_n, 3) == 181256.832
    for c in ("none", "dinov3"):
        ck, w, proj, cap_h, cap, pod, jobd = R.timing(c)
        assert ck == EXPECT[c]["ckpt"] and w == 72 and cap_h == EXPECT[c]["cap_h"] and cap == cap_h * 3600
        assert pod == -(-(cap + 4680) // 3600) * 3600 and jobd == (cap_h + 34) * 3600
        assert 1800 <= ck * R.STEP_S[c] <= 3600
    print("checkpoint interval 300 for both configs (2,475 s and 2,443 s); caps 101 h (none) and 102 h (dinov3)")


def test_rendered_jobs():
    tpl = yaml.safe_load(R.body_of(R.TEMPLATE.read_text())[1].replace("__", "X"))
    tpl_terms = tpl["spec"]["template"]["spec"]["affinity"]["nodeAffinity"][
        "requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"][0]["matchExpressions"]
    with tempfile.TemporaryDirectory() as t:
        for c, m in sorted(PLAN_RUNS):
            assert run(["train", c, m], t) == 0
            p = Path(t) / R.file_name(c, m)
            doc = yaml.safe_load(p.read_text())
            cfgk = c
            mk = {"J": "j", "F": "f"}[m]
            assert doc["metadata"]["name"] == f"stacking-encoders-l16-train-{cfgk}-{mk}-s0"
            assert doc["metadata"]["labels"] == {"experiment": "stacking-l16", "kind": "train", "config": cfgk,
                                                 "mask": mk, "seed": "0"}
            assert doc["spec"]["ttlSecondsAfterFinished"] == 604800
            assert 22 in doc["spec"]["podFailurePolicy"]["rules"][0]["onExitCodes"]["values"]
            spec = doc["spec"]["template"]["spec"]
            terms = spec["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"][
                "nodeSelectorTerms"][0]["matchExpressions"]
            prod = [x for x in terms if x["key"] == "nvidia.com/gpu.product"]
            assert len(prod) == 1 and prod[0]["operator"] == "In"
            assert prod[0]["values"] == ["NVIDIA-A100-SXM4-80GB", "NVIDIA-A100-80GB-PCIe"]
            assert [x for x in terms if x["key"] != "nvidia.com/gpu.product"] == \
                [x for x in tpl_terms if x["key"] != "nvidia.com/gpu.product"]
            assert any(x["key"] == "topology.kubernetes.io/region" and x["values"] == ["us-west"] for x in terms)
            res = main_container(doc)["resources"]
            for side in ("requests", "limits"):
                assert res[side]["nvidia.com/a100"] == "1" and "nvidia.com/gpu" not in res[side]
            assert (res["requests"]["memory"], res["limits"]["memory"]) == EXPECT[c]["mem"]
            gi = lambda s: int(s[:-2])
            assert gi(res["limits"]["memory"]) <= 1.2 * gi(res["requests"]["memory"])
            assert gi(res["limits"]["ephemeral-storage"]) <= 1.2 * gi(res["requests"]["ephemeral-storage"])
            assert (res["requests"]["cpu"], res["limits"]["cpu"]) == ("2", "2400m")
            env = env_of(doc)
            assert env["MICRO_BATCH"] == "4" and env["KEEP"] == "0-15"
            assert env["ACTION_MASK"] == {"J": "all", "F": "first_frame"}[m] and env["MK"] == mk
            assert env["CONFIG"] == c and env["CFGK"] == cfgk and env["SEED"] == "0"
            assert env["CKPT_A100"] == str(EXPECT[c]["ckpt"]) and env["FIT_STEPS"] == "5"
            assert env["TRAIN_TIMEOUT_S"] == str(EXPECT[c]["cap_h"] * 3600)
            assert env["RUN_ROOT"] == "/mnt/runs/runs" and env["SRC_GIT_COMMIT"] == "FILL_AT_SUBMIT"
            script = main_container(doc)["args"][0]
            assert "TAG=l16-$CFGK-$MK-s$SEED;" in script and "OUT=$RUN_ROOT/$TAG\n" in script
            assert R.out_dir(c, m) == f"/mnt/runs/runs/l16-{cfgk}-{mk}-s0"
            assert "CLAIM=$OUT.claim" in script
            common = re.search(r'COMMON="([^"]*)"', script).group(1)
            assert "--micro-batch $MICRO_BATCH" in common and "--keep $KEEP" in common
            assert "--action-mask $ACTION_MASK" in common and "--epochs" not in common and "--max-steps" not in common
            assert "--global-batch" not in common
            assert "21,696 steps" in script
            assert "stage diffusion_pytorch_model-00002-of-00003.safetensors" in script
            assert "09ec5ef720d8396f6cfa51fbdcbdb2327e37722afd6e89fd38f1e7e5e782c283  diffusion_pytorch_model-00002" in script
            assert "*A100*80GB*) CKPT_EVERY=$CKPT_A100" in script and "fail 22" in script
            vols = {v["name"]: v for v in spec["volumes"]}
            assert vols["src"]["configMap"]["name"] == "stacking-encoders-l16-train-src"
            assert vols["runs"]["persistentVolumeClaim"]["claimName"] == "stacking-encoders-runs"
            assert spec["activeDeadlineSeconds"] == R.timing(c)[5] and doc["spec"]["activeDeadlineSeconds"] == R.timing(c)[6]
            assert subprocess.run(["bash", "-n"], input=script, text=True).returncode == 0
            assert re.search(r"__[A-Z0-9_]+__", "\n".join(l for l in p.read_text().splitlines()
                                                         if not l.lstrip().startswith("#"))) is None
            assert "afm" not in script and "L40" not in script
        assert run(["train", "dinov3", "F", "--commit", BASE_COMMIT], t) == 0
        text = (Path(t) / R.file_name("dinov3", "F")).read_text()
        body = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
        assert "FILL_" not in body and f"value: {BASE_COMMIT}}}" in body
        assert len(re.findall(r"(?m)^ +[0-9a-f]{64}  \S", body)) == len(R.KEYS) + 5
    print("the four rendered Jobs parse; GPU resource, 80 GB pin, region rule, micro-batch, keep, mask, steps, "
          "checkpoint interval, TTL, names, output folders, memory and deadlines as RUN.md; --commit fills every hash")


def fit_awk():
    script = R.LAUNCH_NEW
    return re.search(r"awk -v line=\$FIT_LINE -v k=\$FIT_STEPS '([^']*)'", script).group(1)


def test_fit_awk():
    prog = fit_awk()
    line = 85118156800 * 9 // 10
    step = lambda s, pk: ('[train %6ds] {"step": %d, "loss": 1.0, "s_step": 8.2, "peak_reserved_bytes": %d, '
                          '"micro_batch": 4}' % (s, s, pk))
    cases = [([74480000000, 74530000000, 74590000000, 74590000000, 74590000000, 79760000000], "OK 5 74590000000"),
             ([74480000000, 79760000000, 74590000000, 74590000000, 74590000000], "OVER 2 79760000000"),
             ([74480000000, 74530000000], ""),
             ([line, line, line, line, line], f"OK 5 {line}"),
             ([line + 1], f"OVER 1 {line + 1}")]
    for peaks, want in cases:
        log = "=== header\nFIT: 0.9 line\n" + "\n".join(step(i, p) for i, p in enumerate(peaks)) + "\n"
        got = subprocess.run(["awk", "-v", f"line={line}", "-v", "k=5", prog], input=log, text=True,
                             capture_output=True).stdout.strip()
        assert got == want, (peaks, got, want)
    print("the FIT awk program passes the first 5 step lines at or under 0.9 x torch total and stops on the first over it")


if __name__ == "__main__":
    test_accepted_runs_equal_plan()
    test_replacements_exact()
    test_arithmetic()
    test_rendered_jobs()
    test_fit_awk()
    print("all ok")

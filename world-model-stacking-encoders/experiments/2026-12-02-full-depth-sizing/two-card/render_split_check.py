"""Renders job-fd16-split-check.template.yaml for one card type and one try, and writes the ConfigMap's files from a
commit. Never contacts the cluster: it prints the kubectl commands for RUN-two-card-check.md and runs none of them.

  python3.11 render_split_check.py job --part 1|2|recheck --card l40s --commit <40 hex> --try 1 [--out FILE]
  python3.11 render_split_check.py configmap --commit <40 hex> --dir DIR
  python3.11 render_split_check.py readback --commit <40 hex> --json cm.json

Every /src key's sha256 is read from the commit (git show <commit>:<path>), so the pod's hash check (exit 19) compares
the ConfigMap with the commit and not with the working tree."""

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "job-fd16-split-check.template.yaml"
CONFIGMAP = "stacking-encoders-fd16-split-check-src"
SRC = "world-model-stacking-encoders/src/"
TWO = "world-model-stacking-encoders/experiments/2026-12-02-full-depth-sizing/two-card/"
KEYS = {
    "pretrained_sizing.py": SRC + "pretrained_sizing.py",
    "pretrained_train.py": SRC + "pretrained_train.py",
    "two_card_split.py": SRC + "two_card_split.py",
    "step_records.py": SRC + "step_records.py",
    "proxy_wam.py": SRC + "proxy_wam.py",
    "action_expert_init.py": SRC + "action_expert_init.py",
    "diagnostics.py": SRC + "diagnostics.py",
    "t5_cache.py": SRC + "t5_cache.py",
    "setup_env.sh": SRC + "setup_env.sh",
    "split_check.sh": TWO + "split_check.sh",
    "split_check_tools.py": TWO + "split_check_tools.py",
    "pairs_rule.py": SRC + "pairs_rule.py",
}
CARDS = {
    "l40": {"product": "NVIDIA-L40", "resource": "nvidia.com/gpu", "name": "NVIDIA L40"},
    "l40s": {"product": "NVIDIA-L40S", "resource": "nvidia.com/gpu", "name": "NVIDIA L40S"},
    "a6000": {"product": None, "resource": "nvidia.com/rtxa6000", "name": "NVIDIA RTX A6000"},
    "a40": {"product": None, "resource": "nvidia.com/a40", "name": "NVIDIA A40"},
}
PARTS = {
    1: {"EPH_REQ": "128Gi", "EPH_LIM": "150Gi", "WORK_LIMIT": "140Gi"},
    2: {"EPH_REQ": "72Gi", "EPH_LIM": "86Gi", "WORK_LIMIT": "80Gi"},
    "recheck": {"EPH_REQ": "192Gi", "EPH_LIM": "230Gi", "WORK_LIMIT": "220Gi"},
}
JOBTAG = {1: "check-p1", 2: "check-p2", "recheck": "recheck"}
PRODUCT_LINE = "              - {key: nvidia.com/gpu.product, operator: In, values: [__GPU_PRODUCT__]}\n"


def _part(s):
    return int(s) if s in ("1", "2") else s


def repo_root():
    return Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=HERE, text=True).strip())


def git_bytes(commit, path):
    return subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=repo_root())


def check_commit(commit):
    if not re.fullmatch(r"[0-9a-f]{40}", commit or ""):
        raise SystemExit(f"--commit must be 40 hex characters, got {commit!r}")
    if subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=repo_root(),
                      capture_output=True).returncode != 0:
        raise SystemExit(f"{commit} is not a commit in this repository")
    for key, path in KEYS.items():
        if subprocess.run(["git", "cat-file", "-e", f"{commit}:{path}"], cwd=repo_root(),
                          capture_output=True).returncode != 0:
            raise SystemExit(f"{path} (key {key}) is not in commit {commit}")


def rep(text, old, new, count):
    n = text.count(old)
    if n != count:
        raise SystemExit(f"template: {old!r} found {n} times, expected {count}")
    return text.replace(old, new)


def key_hashes(commit):
    return {k: hashlib.sha256(git_bytes(commit, p)).hexdigest() for k, p in KEYS.items()}


def render(part, card, commit, try_n, template=None):
    if part not in PARTS:
        raise SystemExit(f"--part must be 1, 2 or recheck, got {part!r}")
    if card not in CARDS:
        raise SystemExit(f"--card must be one of {sorted(CARDS)}, got {card!r}")
    if try_n < 1:
        raise SystemExit("--try must be 1 or more")
    check_commit(commit)
    c = CARDS[card]
    text = (template or TEMPLATE).read_text()
    if c["product"] is None:
        text = rep(text, PRODUCT_LINE, "", 1)
    else:
        text = rep(text, "__GPU_PRODUCT__", c["product"], 1)
    text = rep(text, "__GPU_RESOURCE__", c["resource"], 2)
    text = rep(text, "__EXPECT_CARD__", c["name"], 1)
    text = rep(text, "__PART__", str(part), 3)
    text = rep(text, "__JOBTAG__", JOBTAG[part], 2)
    text = rep(text, "__CARD__", card, 2)
    text = rep(text, "__TRY__", str(try_n), 2)
    for k, v in PARTS[part].items():
        text = rep(text, f"__{k}__", v, 1)
    text = rep(text, "value: FILL_AT_SUBMIT}", f"value: {commit}}}", 1)
    for k, h in key_hashes(commit).items():
        text = rep(text, f"FILL_SHA_{k}  {k}", f"{h}  {k}", 1)
    left = sorted(set(re.findall(r"__[A-Z_]+__|FILL_[A-Za-z_.]+", text)))
    if left:
        raise SystemExit(f"placeholders left after the render: {left}")
    head = (f"# RENDERED by render_split_check.py from {TEMPLATE.name} at commit {commit}; part {part}; card {card}; "
            f"try {try_n}\n")
    return head + text


def cmd_job(a):
    out = Path(a.out) if a.out else HERE / "rendered" / f"job-fd16-split-{JOBTAG[a.part]}-{a.card}-try{a.try_n}.yaml"
    if out.exists():
        raise SystemExit(f"{out} exists; a new try needs a new --try")
    text = render(a.part, a.card, a.commit, a.try_n)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {out}")
    print(f"server dry run: kubectl apply --dry-run=server -f {out}")
    return 0


def cmd_configmap(a):
    check_commit(a.commit)
    d = Path(a.dir)
    if d.exists() and any(d.iterdir()):
        raise SystemExit(f"{d} is not empty")
    d.mkdir(parents=True, exist_ok=True)
    for k, p in KEYS.items():
        b = git_bytes(a.commit, p)
        (d / k).write_bytes(b)
        print(f"{hashlib.sha256(b).hexdigest()}  {k}")
    files = " ".join(f"--from-file={k}={d / k}" for k in KEYS)
    print(f"create:    kubectl -n aria-world create configmap {CONFIGMAP} {files} --dry-run=server -o yaml")
    print(f"then:      the same without --dry-run=server -o yaml")
    print(f"read back: kubectl -n aria-world get configmap {CONFIGMAP} -o json > cm.json && "
          f"python3.11 render_split_check.py readback --commit {a.commit} --json cm.json")
    return 0


def cmd_readback(a):
    import json
    check_commit(a.commit)
    data = json.loads(Path(a.json).read_text()).get("data") or {}
    want = key_hashes(a.commit)
    bad = []
    for k, h in want.items():
        got = hashlib.sha256(data[k].encode()).hexdigest() if k in data else None
        print(f"{'OK ' if got == h else 'BAD'} {k} {got} (commit {h})")
        if got != h:
            bad.append(k)
    extra = sorted(set(data) - set(want))
    if extra:
        print(f"BAD keys not in the list: {extra}")
    if bad or extra:
        print(f"READBACK FAILED: {len(bad)} key(s) differ or are missing, {len(extra)} extra")
        return 1
    print(f"READBACK OK: all {len(want)} keys equal commit {a.commit}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("job")
    s.add_argument("--part", required=True, type=_part, choices=list(PARTS))
    s.add_argument("--card", required=True, choices=sorted(CARDS))
    s.add_argument("--commit", required=True)
    s.add_argument("--try", dest="try_n", type=int, required=True)
    s.add_argument("--out", default=None)
    s = sub.add_parser("configmap")
    s.add_argument("--commit", required=True)
    s.add_argument("--dir", required=True)
    s = sub.add_parser("readback")
    s.add_argument("--commit", required=True)
    s.add_argument("--json", required=True)
    a = p.parse_args(argv)
    return {"job": cmd_job, "configmap": cmd_configmap, "readback": cmd_readback}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

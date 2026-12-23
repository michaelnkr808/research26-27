"""Renders job-fd16-split-check.template.yaml for one card type and one try. Never contacts the cluster: it prints the
kubectl command for RUN-two-card-check.md and runs none.

  python3.11 render_split_check.py job --part 1|2|recheck --card l40s --commit <40 hex> --try 1 [--out FILE]

The Job carries no code: its init container checks the files in KEYS out of the public repository at --commit
(compute/code_from_git.py). CODE_SHA256 is computed here from the commit's files (git show <commit>:<path>), so the pod's
hash check (exit 19) compares /src with the commit and not with the working tree. The commit must be on GitHub."""

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "job-fd16-split-check.template.yaml"
sys.path.insert(0, str(HERE.parents[2] / "compute"))
import code_from_git as G  # noqa: E402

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


def sources(commit):
    return [("SRC_GIT_COMMIT", commit, list(KEYS.values()))]


def code_files(commit):
    try:
        return G.read_files(sources(commit))
    except G.CodeError as e:
        raise SystemExit(f"--commit: {e}")


def rep(text, old, new, count):
    n = text.count(old)
    if n != count:
        raise SystemExit(f"template: {old!r} found {n} times, expected {count}")
    return text.replace(old, new)


def render(part, card, commit, try_n, template=None):
    if part not in PARTS:
        raise SystemExit(f"--part must be 1, 2 or recheck, got {part!r}")
    if card not in CARDS:
        raise SystemExit(f"--card must be one of {sorted(CARDS)}, got {card!r}")
    if try_n < 1:
        raise SystemExit("--try must be 1 or more")
    files = code_files(commit)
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
    text = rep(text, "__SRC_GIT_COMMIT__", f'"{commit}"', 1)
    text = rep(text, "__CODE_SHA__", f'"{G.code_sha256(files)}"', 1)
    text = rep(text, "__INIT_CONTAINER__", G.init_container(sources(commit), stamp=True), 1)
    text = rep(text, "__CODE_CALL__", G.call("split_check.sh"), 1)
    text = rep(text, "__CODE_MOUNT__", G.MOUNT, 1)
    text = rep(text, "__CODE_VOLUME__", G.VOLUME, 1)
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


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("job")
    s.add_argument("--part", required=True, type=_part, choices=list(PARTS))
    s.add_argument("--card", required=True, choices=sorted(CARDS))
    s.add_argument("--commit", required=True)
    s.add_argument("--try", dest="try_n", type=int, required=True)
    s.add_argument("--out", default=None)
    a = p.parse_args(argv)
    return cmd_job(a)


if __name__ == "__main__":
    sys.exit(main())

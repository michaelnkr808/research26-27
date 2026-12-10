"""Checks render_split_check.py without the cluster (python3.11, stdlib only). Run after the files are committed: the
render reads every ConfigMap key from the commit it is given, here HEAD.

  1. every card type renders, and no placeholder is left
  2. every /src hash in the manifest equals sha256(git show HEAD:<path>), and SRC_GIT_COMMIT is HEAD
  3. between any two card types only the card request differs: the gpu.product line, the GPU resource name in the
     requests and limits, EXPECT_CARD, and the RENDERED header line
  4. the fixed settings: the two deadlines, ttl, backoffLimit 0, one pod, the label, the 11 keys, the volumes
  5. the renderer refuses a bad card, a commit that is not 40 hex, an unknown commit, and an existing output file
  6. the ConfigMap read-back accepts the commit's files and refuses a changed key
"""

import difflib
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render_split_check as R  # noqa: E402


def head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()


def expect_exit(fn, what):
    try:
        fn()
    except SystemExit as e:
        if e.code in (0, None):
            raise AssertionError(f"{what}: exited 0")
        return str(e.code)
    raise AssertionError(f"{what}: not refused")


def main():
    c = head()
    git = {k: hashlib.sha256(R.git_bytes(c, p)).hexdigest() for k, p in R.KEYS.items()}
    texts = {}
    with tempfile.TemporaryDirectory() as td:
        for card in sorted(R.CARDS):
            out = Path(td) / f"{card}.yaml"
            assert R.main(["job", "--card", card, "--commit", c, "--try", "1", "--out", str(out)]) == 0
            texts[card] = out.read_text()
        print(f"1. rendered {sorted(texts)}")
        for card, t in texts.items():
            left = re.findall(r"__[A-Z_]+__|FILL_[A-Za-z_.]+", t)
            assert not left, (card, left)

            hashes = dict((k, h) for h, k in re.findall(r"^ +([0-9a-f]{64})  (\S+)$", t, re.M))
            assert hashes == git, (card, hashes, git)
            assert f"{{name: SRC_GIT_COMMIT, value: {c}}}" in t, card
        print(f"2. the {len(git)} key hashes equal git's at {c[:12]} in every card type; no placeholder left")

        allowed = (re.compile(r"^# RENDERED by "), re.compile(r"^ +- \{key: nvidia\.com/gpu\.product, "),
                   re.compile(r"^ +(requests|limits): +\{cpu: "), re.compile(r"^ +- \{name: EXPECT_CARD, "))
        cards = sorted(texts)
        for i, a in enumerate(cards):
            for b in cards[i + 1:]:
                diff = [ln for ln in difflib.unified_diff(texts[a].splitlines(), texts[b].splitlines(), lineterm="", n=0)
                        if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
                bad = [ln for ln in diff if not any(r.match(ln[1:]) for r in allowed)]
                assert not bad, (a, b, bad)
                assert diff, (a, b)
        print("3. between every pair of card types only the header, gpu.product, the GPU resource and EXPECT_CARD differ")
        for card, t in texts.items():
            spec = R.CARDS[card]
            assert t.count(f'{spec["resource"]}: "2"') == 2, card
            assert (f'values: [{spec["product"]}]' in t) == (spec["product"] is not None), card
            assert spec["product"] is not None or "{key: nvidia.com/gpu.product" not in t, card
            assert f'{{name: EXPECT_CARD, value: "{spec["name"]}"}}' in t, card
        print("   L40 and L40S: nvidia.com/gpu 2 with gpu.product; RTX A6000 and A40: by name, no gpu.product line")

        t = texts["l40s"]
        for s in ("backoffLimit: 0\n", "activeDeadlineSeconds: 172800\n", "      activeDeadlineSeconds: 9000\n",
                  "ttlSecondsAfterFinished: 86400\n", "labels: {experiment: stacking-fd16, kind: split-check}",
                  "name: stacking-encoders-fd16-split-check-try1\n", "restartPolicy: Never\n",
                  "configMap: {name: stacking-encoders-fd16-split-check-src}",
                  "claimName: stacking-encoders-runs}", "claimName: stacking-encoders-proxy, readOnly: true}",
                  "{name: RES, value: /mnt/runs/sizing/fd16-split-check-try1}",
                  "{name: SPLIT_CHECK_DRY_RUN, value: \"0\"}", "exec bash /src/split_check.sh"):
            assert s in t, s
        assert "podFailurePolicy" not in t and "parallelism" not in t and "completions" not in t
        assert t.count("ephemeral-storage") == 2
        print("4. deadlines 9000 s (pod) and 172800 s (Job), ttl 86400, backoffLimit 0, one pod, label, 11 keys, volumes")

        e = expect_exit(lambda: R.render("h100", c, 1), "a bad card")
        e2 = expect_exit(lambda: R.render("l40", c[:39], 1), "a short commit")
        e3 = expect_exit(lambda: R.render("l40", "0" * 40, 1), "an unknown commit")
        out = Path(td) / "l40.yaml"
        e4 = expect_exit(lambda: R.main(["job", "--card", "l40", "--commit", c, "--try", "1", "--out", str(out)]),
                         "an existing output")
        print(f"5. refused: {e!r}; {e2!r}; {e3!r}; {e4!r}")

        d = Path(td) / "cm"
        assert R.main(["configmap", "--commit", c, "--dir", str(d)]) == 0
        cm = {"data": {k: (d / k).read_text() for k in R.KEYS}}
        (Path(td) / "cm.json").write_text(json.dumps(cm))
        assert R.main(["readback", "--commit", c, "--json", str(Path(td) / "cm.json")]) == 0
        cm["data"]["split_check.sh"] += "\n"
        (Path(td) / "cm2.json").write_text(json.dumps(cm))
        assert R.main(["readback", "--commit", c, "--json", str(Path(td) / "cm2.json")]) == 1
        print("6. read-back: the commit's files pass, one changed key fails")
    print("ALL RENDER CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

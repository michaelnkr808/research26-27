"""Checks render_split_check.py without the cluster (python3.11, stdlib only). Run after the files are committed: the
render reads every ConfigMap key from the commit it is given, here HEAD.

  1. both parts render for every card type (8 manifests), and no placeholder is left
  2. every /src hash in the manifest equals sha256(git show HEAD:<path>), and SRC_GIT_COMMIT is HEAD
  3. within a part, between any two card types only the card differs: the gpu.product line, the GPU resource name in
     the requests and limits, EXPECT_CARD, the card in the Job name and in RES, and the RENDERED header line
  4. for one card type, between the two parts only the part differs: the Job name, the part label, PART, RES, the
     ephemeral-storage request and limit, the /work size limit, and the header line
  5. the fixed settings in all 8: the two deadlines, ttl, backoffLimit 0, one pod, the labels, the 11 keys, the volumes,
     and each part's own disk request (part 1 128Gi / 150Gi, /work 140Gi; part 2 72Gi / 86Gi, /work 80Gi)
  6. the renderer refuses a bad part, a bad card, a commit that is not 40 hex, an unknown commit, an existing output
  7. the ConfigMap read-back accepts the commit's files and refuses a changed key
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

DISK = {1: ("128Gi", "150Gi", "140Gi"), 2: ("72Gi", "86Gi", "80Gi")}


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


def changed(a, b):
    return [ln for ln in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0)
            if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]


def main():
    c = head()
    git = {k: hashlib.sha256(R.git_bytes(c, p)).hexdigest() for k, p in R.KEYS.items()}
    texts = {}
    with tempfile.TemporaryDirectory() as td:
        for part in (1, 2):
            for card in sorted(R.CARDS):
                out = Path(td) / f"p{part}-{card}.yaml"
                assert R.main(["job", "--part", str(part), "--card", card, "--commit", c, "--try", "1",
                               "--out", str(out)]) == 0
                texts[part, card] = out.read_text()
        print(f"1. rendered {len(texts)}: parts 1 and 2 for {sorted(R.CARDS)}")
        for key, t in texts.items():
            left = re.findall(r"__[A-Z_]+__|FILL_[A-Za-z_.]+", t)
            assert not left, (key, left)
            hashes = dict((k, h) for h, k in re.findall(r"^ +([0-9a-f]{64})  (\S+)$", t, re.M))
            assert hashes == git, (key, hashes, git)
            assert f"{{name: SRC_GIT_COMMIT, value: {c}}}" in t, key
        print(f"2. the {len(git)} key hashes equal git's at {c[:12]} in all 8; no placeholder left")

        card_lines = (re.compile(r"^# RENDERED by "), re.compile(r"^ +- \{key: nvidia\.com/gpu\.product, "),
                      re.compile(r"^ +(requests|limits): +\{cpu: "), re.compile(r"^ +- \{name: EXPECT_CARD, "),
                      re.compile(r"^  name: stacking-encoders-fd16-split-check-p[12]-[a-z0-9]+$"),
                      re.compile(r"^ +- \{name: RES, value: /mnt/runs/sizing/fd16-split-check-p[12]-[a-z0-9]+-try1\}$"))
        cards = sorted(R.CARDS)
        for part in (1, 2):
            for i, a in enumerate(cards):
                for b in cards[i + 1:]:
                    diff = changed(texts[part, a], texts[part, b])
                    bad = [ln for ln in diff if not any(r.match(ln[1:]) for r in card_lines)]
                    assert not bad, (part, a, b, bad)
                    assert diff, (part, a, b)
        print("3. within each part, card types differ only in the header, gpu.product, the GPU resource, EXPECT_CARD, "
              "and the card in the Job name and RES")
        for (part, card), t in texts.items():
            spec = R.CARDS[card]
            assert t.count(f'{spec["resource"]}: "2"') == 2, card
            assert (f'values: [{spec["product"]}]' in t) == (spec["product"] is not None), card
            assert spec["product"] is not None or "{key: nvidia.com/gpu.product" not in t, card
            assert f'{{name: EXPECT_CARD, value: "{spec["name"]}"}}' in t, card
        print("   L40 and L40S: nvidia.com/gpu 2 with gpu.product; RTX A6000 and A40: by name, no gpu.product line")

        part_lines = (re.compile(r"^# RENDERED by "), re.compile(r"^  name: stacking-encoders-fd16-split-check-p[12]-"),
                      re.compile(r'^ +labels: \{experiment: stacking-fd16, kind: split-check, part: "[12]"\}$'),
                      re.compile(r'^ +- \{name: PART, value: "[12]"\}$'),
                      re.compile(r"^ +- \{name: RES, value: /mnt/runs/sizing/fd16-split-check-p[12]-"),
                      re.compile(r"^ +(requests|limits): +\{cpu: "), re.compile(r"^ +emptyDir: \{sizeLimit: \d+Gi\}$"))
        for card in cards:
            diff = changed(texts[1, card], texts[2, card])
            bad = [ln for ln in diff if not any(r.match(ln[1:]) for r in part_lines)]
            assert not bad, (card, bad)
            req1 = [ln for ln in texts[1, card].splitlines() if "requests:" in ln]
            req2 = [ln for ln in texts[2, card].splitlines() if "requests:" in ln]
            assert req1[0].replace(DISK[1][0], DISK[2][0]) == req2[0], (req1, req2)
        print("4. for each card, the two parts differ only in the Job name, part label, PART, RES, ephemeral storage "
              "and the /work limit (the CPU, memory and GPU requests are equal)")

        for (part, card), t in texts.items():
            req, lim, work = DISK[part]
            for s in ("backoffLimit: 0\n", "activeDeadlineSeconds: 172800\n", "      activeDeadlineSeconds: 9000\n",
                      "ttlSecondsAfterFinished: 604800\n",
                      f'labels: {{experiment: stacking-fd16, kind: split-check, part: "{part}"}}',
                      f"  name: stacking-encoders-fd16-split-check-p{part}-{card}\n", "restartPolicy: Never\n",
                      "configMap: {name: stacking-encoders-fd16-split-check-src}",
                      "claimName: stacking-encoders-runs}", "claimName: stacking-encoders-proxy, readOnly: true}",
                      f"{{name: RES, value: /mnt/runs/sizing/fd16-split-check-p{part}-{card}-try1}}",
                      f'{{name: PART, value: "{part}"}}', '{name: SPLIT_CHECK_DRY_RUN, value: "0"}',
                      "exec bash /src/split_check.sh", f"ephemeral-storage: {req}}}", f"ephemeral-storage: {lim}}}",
                      f"emptyDir: {{sizeLimit: {work}}}"):
                assert s in t, (part, card, s)
            assert "podFailurePolicy" not in t and "parallelism" not in t and "completions" not in t
            assert t.count("ephemeral-storage") == 2
        print("5. all 8: deadlines 9000 s (pod) and 172800 s (Job), ttl 604800, backoffLimit 0, one pod, labels, 11 keys, "
              "volumes; part 1 128Gi / 150Gi with /work 140Gi, part 2 72Gi / 86Gi with /work 80Gi")

        e0 = expect_exit(lambda: R.render(3, "l40", c, 1), "a bad part")
        e = expect_exit(lambda: R.render(1, "h100", c, 1), "a bad card")
        e2 = expect_exit(lambda: R.render(1, "l40", c[:39], 1), "a short commit")
        e3 = expect_exit(lambda: R.render(1, "l40", "0" * 40, 1), "an unknown commit")
        out = Path(td) / "p1-l40.yaml"
        e4 = expect_exit(lambda: R.main(["job", "--part", "1", "--card", "l40", "--commit", c, "--try", "1",
                                         "--out", str(out)]), "an existing output")
        e5 = expect_exit(lambda: R.main(["job", "--part", "3", "--card", "l40", "--commit", c, "--try", "1",
                                         "--out", str(Path(td) / "x.yaml")]), "--part 3 on the command line")
        print(f"6. refused: {e0!r}; {e!r}; {e2!r}; {e3!r}; {e4!r}; --part 3 exit {e5}")

        d = Path(td) / "cm"
        assert R.main(["configmap", "--commit", c, "--dir", str(d)]) == 0
        cm = {"data": {k: (d / k).read_text() for k in R.KEYS}}
        (Path(td) / "cm.json").write_text(json.dumps(cm))
        assert R.main(["readback", "--commit", c, "--json", str(Path(td) / "cm.json")]) == 0
        cm["data"]["split_check.sh"] += "\n"
        (Path(td) / "cm2.json").write_text(json.dumps(cm))
        assert R.main(["readback", "--commit", c, "--json", str(Path(td) / "cm2.json")]) == 1
        print("7. read-back: the commit's files pass, one changed key fails")
    print("ALL RENDER CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

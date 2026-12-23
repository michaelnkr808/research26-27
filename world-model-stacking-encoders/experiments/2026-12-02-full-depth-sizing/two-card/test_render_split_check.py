"""Checks render_split_check.py without the cluster (python3.11, stdlib only). Run after the files are committed: the
render reads every code file from the commit it is given, here HEAD.

  1. both parts and the re-check render for every card type (12 manifests), and no placeholder is left
  2. the init container checks out the 12 files at HEAD, CODE_SHA256 is the sha256 over git show HEAD:<path> of the 12, and
     SRC_GIT_COMMIT is HEAD
  3. within a part, between any two card types only the card differs: the gpu.product line, the GPU resource name in
     the requests and limits, EXPECT_CARD, the card in the Job name and in RES, and the RENDERED header line
  4. for one card type, between the two parts only the part differs: the Job name, the part label, PART, RES, the
     ephemeral-storage request and limit, the /work size limit, and the header line
  5. the fixed settings in all 12: the two deadlines, ttl, backoffLimit 0, one pod, the labels, the 12 keys (pairs_rule.py
     among them), the volumes, the POD_T0 line, and each part's own disk request (part 1 128Gi / 150Gi, /work 140Gi;
     part 2 72Gi / 86Gi, /work 80Gi; re-check 192Gi / 230Gi, /work 220Gi)
  8. the re-check against part 1 for one card type: only the Job name, the part label, PART, RES, the ephemeral-storage
     request and limit, the /work size limit and the header differ; its Job name and results folder are its own
     (stacking-encoders-fd16-split-recheck-<card>, fd16-split-recheck-<card>-try<N>), never Job 1's
  6. the renderer refuses a bad part, a bad card, a commit that is not 40 hex, an unknown commit, an existing output
  7. the init script and the hash check run here against a local clone: the 12 files, a changed, extra or missing file exits
     19, POD_T0 is the main container's start less the checkout's seconds; no manifest keeps code in a Kubernetes object, NRP's preflight passes on all 12
"""

import difflib
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import render_split_check as R  # noqa: E402
import test_code_from_git as TG  # noqa: E402

DISK = {1: ("128Gi", "150Gi", "140Gi"), 2: ("72Gi", "86Gi", "80Gi"), "recheck": ("192Gi", "230Gi", "220Gi")}
TAG = {1: "check-p1", 2: "check-p2", "recheck": "recheck"}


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
    git = {k: R.G.git_show(c, p) for k, p in R.KEYS.items()}
    want = R.G.code_sha256(git)
    texts = {}
    with tempfile.TemporaryDirectory() as td:
        for part in (1, 2, "recheck"):
            for card in sorted(R.CARDS):
                out = Path(td) / f"p{part}-{card}.yaml"
                assert R.main(["job", "--part", str(part), "--card", card, "--commit", c, "--try", "1",
                               "--out", str(out)]) == 0
                texts[part, card] = out.read_text()
        print(f"1. rendered {len(texts)}: parts 1 and 2 and the re-check for {sorted(R.CARDS)}")
        for key, t in texts.items():
            left = re.findall(r"__[A-Z_]+__|FILL_[A-Za-z_.]+", t)
            assert not left, (key, left)
            assert t.count(f'{{name: SRC_GIT_COMMIT, value: "{c}"}}') == 2, key
            assert t.count(f'{{name: CODE_SHA256, value: "{want}"}}') == 1, key
            assert f'{{name: SRC_FILES, value: "{" ".join(R.KEYS.values())}"}}' in t, key
        assert "pairs_rule.py" in git and len(git) == 12, sorted(git)
        print(f"2. the {len(git)} files are checked out at {c[:12]} and CODE_SHA256 is git's in all {len(texts)}; no placeholder left")

        card_lines = (re.compile(r"^# RENDERED by "), re.compile(r"^ +- \{key: nvidia\.com/gpu\.product, "),
                      re.compile(r"^ +(requests|limits): +\{cpu: "), re.compile(r"^ +- \{name: EXPECT_CARD, "),
                      re.compile(r"^  name: stacking-encoders-fd16-split-(check-p[12]|recheck)-[a-z0-9]+$"),
                      re.compile(r"^ +- \{name: RES, value: /mnt/runs/sizing/fd16-split-(check-p[12]|recheck)-[a-z0-9]+-try1\}$"))
        cards = sorted(R.CARDS)
        for part in (1, 2, "recheck"):
            for i, a in enumerate(cards):
                for b in cards[i + 1:]:
                    diff = changed(texts[part, a], texts[part, b])
                    bad = [ln for ln in diff if not any(r.match(ln[1:]) for r in card_lines)]
                    assert not bad, (part, a, b, bad)
                    assert diff, (part, a, b)
        print("3. within each part and the re-check, card types differ only in the header, gpu.product, the GPU resource, EXPECT_CARD, "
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
                      f"  name: stacking-encoders-fd16-split-{TAG[part]}-{card}\n", "restartPolicy: Never\n",
                      "claimName: stacking-encoders-runs}", "claimName: stacking-encoders-proxy, readOnly: true}",
                      f"{{name: RES, value: /mnt/runs/sizing/fd16-split-{TAG[part]}-{card}-try1}}",
                      "          export POD_T0=$(( $(date +%s) - $(cat /src/.checkout_s) ))\n", "> /code/src/.checkout_s\n",
                      f'{{name: PART, value: "{part}"}}', '{name: SPLIT_CHECK_DRY_RUN, value: "0"}',
                      "exec bash /src/split_check.sh", f"ephemeral-storage: {req}}}", f"ephemeral-storage: {lim}}}",
                      f"emptyDir: {{sizeLimit: {work}}}"):
                assert s in t, (part, card, s)
            assert "podFailurePolicy" not in t and "parallelism" not in t and "completions" not in t
            assert t.count("ephemeral-storage") == 4
        print("5. all 12: deadlines 9000 s (pod) and 172800 s (Job), ttl 604800, backoffLimit 0, one pod, labels, "
              "POD_T0, volumes; part 1 128Gi / 150Gi with /work 140Gi, part 2 72Gi / 86Gi with /work 80Gi, re-check "
              "192Gi / 230Gi with /work 220Gi")
        rc_lines = (re.compile(r"^# RENDERED by "), re.compile(r"^  name: stacking-encoders-fd16-split-(check-p1|recheck)-"),
                    re.compile(r'^ +labels: \{experiment: stacking-fd16, kind: split-check, part: "(1|recheck)"\}$'),
                    re.compile(r'^ +- \{name: PART, value: "(1|recheck)"\}$'),
                    re.compile(r"^ +- \{name: RES, value: /mnt/runs/sizing/fd16-split-(check-p1|recheck)-"),
                    re.compile(r"^ +(requests|limits): +\{cpu: "), re.compile(r"^ +emptyDir: \{sizeLimit: \d+Gi\}$"))
        for card in cards:
            t1, tr = texts[1, card], texts["recheck", card]
            diff = changed(t1, tr)
            bad = [ln for ln in diff if not any(r.match(ln[1:]) for r in rc_lines)]
            assert not bad, (card, bad)
            name = re.search(r"^  name: (\S+)$", tr, re.M).group(1)
            res = re.search(r"\{name: RES, value: (\S+)\}", tr).group(1)
            assert name == f"stacking-encoders-fd16-split-recheck-{card}", name
            assert name != re.search(r"^  name: (\S+)$", t1, re.M).group(1)
            assert res == f"/mnt/runs/sizing/fd16-split-recheck-{card}-try1", res
            assert res != re.search(r"\{name: RES, value: (\S+)\}", t1).group(1)
            assert "split-check-p1" not in name and "split-check-p1" not in res
        lim = int(DISK["recheck"][1][:-2]) / int(DISK["recheck"][0][:-2])
        assert lim <= 1.2, lim
        print(f"8. the re-check against part 1: only the Job name, part label, PART, RES, ephemeral storage and the /work "
              f"limit differ; its own Job name and results folder (never Job 1's); limit / request {lim:.3f}")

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

        for part, card in ((2, "l40"), ("recheck", "l40")):
            for slept in (0, 100):
                doc = yaml.safe_load(texts[part, card])
                main = doc["spec"]["template"]["spec"]["containers"][0]
                main["args"][0] = main["args"][0].replace("$(cat /src/.checkout_s)", f"($(cat /src/.checkout_s) + {slept})")
                before = time.time()
                out = TG.exercise(doc, "split_check.sh", git)
                t0 = int(re.search(r"SCRIPT-RAN POD_T0=(\d{10})\n", out).group(1))
                assert before - slept - 60 <= t0 <= time.time() - slept, (before, t0, slept)
        preflight = sorted((Path.home() / ".claude/plugins/cache/sdsc-marketplace/nrp-nautilus").glob(
            "*/skills/nrp/scripts/nrp_preflight.py"))
        assert preflight, "NRP's preflight is not installed: claude plugin install nrp-nautilus@sdsc-marketplace"
        for (part, card), t in sorted(texts.items(), key=str):
            assert R.G.problems(t) == [], (part, card)
            p = Path(td) / f"p{part}-{card}.yaml"
            r = subprocess.run([sys.executable, str(preflight[-1]), str(p)], capture_output=True, text=True)
            assert r.returncode == 0 and r.stdout.splitlines()[-1] == "RESULT=ok", (r.stdout, r.stderr)
            print(f"   nrp_preflight {preflight[-1].parents[3].name} part {part} {card}: {' | '.join(r.stdout.splitlines())}")
        print("7. the init script and the hash check run as rendered; no code in a Kubernetes object; the preflight passes")
    print("ALL RENDER CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

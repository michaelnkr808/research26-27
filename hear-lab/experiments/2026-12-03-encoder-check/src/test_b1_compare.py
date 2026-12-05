"""Tests of b1_compare.py (B1, PLAN amendment 2026-12-05) on made-up features: the converged rule, the comparison of two runs
of the read-out at two lengths with a third (main-v1's stand-in) beside them, the table, the refusal to overwrite, and the
refusal of a history whose epochs are not the stated length. Nothing real is read."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import b1_compare as bc
import run_readout as rr
import test_readout as tro


def test_converged_rule_is_the_difference_of_the_final_losses():
    assert bc.converged(2.000, 2.009) and bc.converged(2.000, 1.991) and bc.converged(2.0, 2.0)
    assert bc.converged(2.0, 1.99) and bc.converged(2.0, 2.01)                      # exactly 0.01 counts as within
    assert not bc.converged(2.000, 2.011) and not bc.converged(2.000, 1.989)
    assert not bc.converged(2.5, 2.0)                                                # still improving a lot at the short length


def test_draft_rule_is_met_by_a_curve_that_is_still_far_from_done():
    """A loss that is still 1.0 above its floor but whose steps shrink (as under cosine decay) meets the draft's rule and
    is not converged by the owner's rule against a longer run that reached the floor."""
    short = [3.0 - 1.0 * (1 - (1 - e / 400) ** 8) for e in range(400)]            # flattens at 2.0 with ever smaller steps
    assert bc.draft_rule_met(short) is True
    assert not bc.converged(short[-1], 1.4)
    assert bc.draft_rule_met([1.0] * 10) is None                                    # too short to say
    assert bc.draft_rule_met([2.0 - 0.01 * e for e in range(100)]) is False        # steady fall: not met


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("b1w")
    cfg = tro.test_cfg()
    tro.World(root, {("e1", "t1"): dict(tro.STRONG), ("ref", "ild"): dict(tro.STRONG, r2=0.0, r3=0.0)},
              n_train=150, n_test=120, n_test30=10, n_r4=2).write()
    b1 = tmp_path_factory.mktemp("results") / "b1-recheck-v1"
    kw = dict(device="cpu", log=lambda *_: None)
    main = b1.parent / "main-v1" / "readout"
    for name, ep, out in (("short", 20, b1 / "e20"), ("long", 40, b1 / "e40"), ("main", 8, main)):
        c = copy.deepcopy(cfg)
        c["probes"]["optimizer"]["epochs"] = ep
        c["probes"]["per_frame"]["enabled"] = False
        rr.run(c, root / "scenes.jsonl", root / "features", out, root / "ka.csv", root / "gt", **kw)
    return b1, main


def test_compare_pairs_every_probe_and_seed_and_puts_the_long_run_beside(runs):
    b1, main = runs
    res = bc.compare(b1 / "e20", b1 / "e40", main, 20, 40)
    assert res["meta"]["n_probe_seeds_matched"] == 2 * 3 * 14 and res["meta"]["unmatched_probe_seeds"] == []
    assert res["meta"]["short_optimizer"]["epochs"] == 20 and res["meta"]["long_optimizer"]["epochs"] == 40
    _, hs = bc.read_run(b1 / "e20")
    _, hl = bc.read_run(b1 / "e40")
    r = next(x for x in res["probes"] if (x["tap"], x["probe"], x["level"], x["class"], x["seed"]) == ("t1", "per_class", "R2", "dog", 1))
    a = next(h for h in hs if bc.pkey(h) == ("e1", "t1", "per_class", "R2", "dog", 1))
    b = next(h for h in hl if bc.pkey(h) == ("e1", "t1", "per_class", "R2", "dog", 1))
    assert r["final_loss_short"] == a["final_loss"] and r["final_loss_long"] == b["final_loss"]
    assert r["converged"] == (abs(a["final_loss"] - b["final_loss"]) <= 0.01 + 1e-12)
    assert r["draft_rule_met_short"] is None or isinstance(r["draft_rule_met_short"], bool)
    t = res["taps"]["e1/t1"]
    s_sum, _ = bc.read_run(b1 / "e20")
    l_sum, _ = bc.read_run(b1 / "e40")
    m_sum = json.loads((main / "summary.json").read_text())
    assert t["labels"]["short"] == s_sum["reading"]["e1"]["taps"]["t1"]["labels"] and t["labels"]["long"] == l_sum["reading"]["e1"]["taps"]["t1"]["labels"]
    assert t["labels"]["main_v1"] == m_sum["reading"]["e1"]["taps"]["t1"]["labels"]
    p = t["reading_parts"]["R1/two_ear_lr_lower"]
    assert p["short"] == s_sum["reading"]["e1"]["taps"]["t1"]["R1"]["parts"]["two_ear_lr_lower"] and p["long"] == l_sum["reading"]["e1"]["taps"]["t1"]["R1"]["parts"]["two_ear_lr_lower"]
    assert p["main_v1"] == m_sum["reading"]["e1"]["taps"]["t1"]["R1"]["parts"]["two_ear_lr_lower"]
    assert t["gate"]["short"]["lr_mean"] == s_sum["gate"]["e1/t1"]["lr"]["mean"] and t["gate"]["main_v1"]["lr_mean"] == m_sum["gate"]["e1/t1"]["lr"]["mean"]
    assert "R2/B/two_ear_lr_lower" in t["reading_parts"] and "R3/A/over_one_channel" in t["reading_parts"]
    c = t["converged"]
    assert c["all_probe_seeds"]["n"] == 3 * 14 and c["reading_probes_one_source_and_per_class"]["n"] == 3 * 11
    assert c["all_probe_seeds"]["converged"] == sum(x["converged"] for x in res["probes"] if x["tap"] == "t1")
    bi = c["by_item"]
    assert (bi["R1_and_gate"]["n"], bi["R2"]["n"], bi["R3"]["n"]) == (3, 15, 15)         # 1 one-source, 5 per-class for each of R2 and R3, 3 seeds
    assert bi["R1_and_gate"]["converged"] + bi["R2"]["converged"] + bi["R3"]["converged"] == c["reading_probes_one_source_and_per_class"]["converged"]
    assert t["labels_differ_short_long"] == (t["labels"]["short"] != t["labels"]["long"])
    # a tap whose R2 and R3 were not read (the reference's R2 fails, but R1 passes: they are read) keeps its own entry
    assert "ref/ild" in res["taps"]


def test_compare_notes_a_probe_seed_found_in_one_run_only(runs, tmp_path):
    b1, main = runs
    d = tmp_path / "e40"
    d.mkdir()
    (d / "summary.json").write_text((b1 / "e40" / "summary.json").read_text())
    lines = (b1 / "e40" / "loss_history.jsonl").read_text().splitlines()
    (d / "loss_history.jsonl").write_text("\n".join(lines[:-1]) + "\n")
    res = bc.compare(b1 / "e20", d, main, 20, 40)
    assert len(res["meta"]["unmatched_probe_seeds"]) == 1 and res["meta"]["n_probe_seeds_matched"] == 2 * 3 * 14 - 1
    k = res["meta"]["unmatched_probe_seeds"][0]
    t = res["taps"][f"{k[0]}/{k[1]}"]["converged"]
    assert t["all_probe_seeds"]["all"] is False and t["all_probe_seeds"]["n_missing"] == 1       # a missing seed is not converged


def test_compare_refuses_histories_that_are_not_the_stated_length(runs):
    b1, main = runs
    with pytest.raises(ValueError, match="expected 400 epochs"):
        bc.compare(b1 / "e20", b1 / "e40", main, 400, 40)
    with pytest.raises(ValueError, match="expected 800 epochs"):
        bc.compare(b1 / "e20", b1 / "e40", main, 20, 800)


def test_cli_writes_compare_json_prints_the_table_and_refuses_to_overwrite(runs, capsys, tmp_path):
    b1, main = runs
    work = tmp_path / "results" / "b1-recheck-v1"
    work.mkdir(parents=True)
    for n in ("e20", "e40"):
        (work / n).mkdir()
        for f in ("summary.json", "loss_history.jsonl"):
            (work / n / f).write_bytes((b1 / n / f).read_bytes())
    (work.parent / "main-v1" / "readout").mkdir(parents=True)
    (work.parent / "main-v1" / "readout" / "summary.json").write_bytes((main / "summary.json").read_bytes())
    inputs = {p: p.read_bytes() for p in work.rglob("*") if p.is_file()}
    assert bc.main(["--b1", str(work), "--epochs", "20", "40"]) == 0
    text = capsys.readouterr().out
    cj = work / "compare.json"
    res = json.loads(cj.read_text())
    assert res["meta"]["epochs_short"] == 20 and "e1/t1" in res["taps"]
    for needle in ("B1 recheck", "labels 20", "labels 40", "labels main-v1", "R1/two_ear_lr_lower", "e1/t1", "ref/ild", "per_class/R2/dog", "s0 ", "gate left/right"):
        assert needle in text, needle
    before = cj.read_bytes()
    with pytest.raises(FileExistsError):
        bc.main(["--b1", str(work), "--epochs", "20", "40"])
    assert cj.read_bytes() == before
    assert all(p.read_bytes() == b for p, b in inputs.items())                          # nothing it reads is changed

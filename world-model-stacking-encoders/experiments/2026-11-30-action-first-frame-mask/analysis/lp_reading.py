# LIBERO-Plus reading for the action first-frame mask experiment (PLAN Amendment 2026-12-03: statistic, reading rule, cases, also reported).
# Reads the 48 LIBERO-Plus shard pod logs (records between "=== FILE" and "=== END"), checks coverage, prints Y_k(c) with coverage,
# Y(c), per-suite and per-category rates (all three passes pooled, as stage 2 reported them), DL(e), RL(e), d_k(e), the zone per encoder,
# "passes disagree", the case, and the categories beside the stage 2 joint-mask values.
# Usage: /opt/homebrew/bin/python3.11 -I analysis/lp_reading.py results   (results/ in the main checkout; gitignored)
# Asserted per checkpoint: 16 pod logs, shards 0 to 15 once each; each records body's sha256 and line count equal to its "=== FILE" line;
# "=== exit 0" and "[errors] no .errors.jsonl" in every log; one "=== MODEL" pin, equal to the clean-pass pin; 30,090 records, 30,090 unique (suite, episode_id, eval_seed)
# keys; one (config, train_seed 0, checkpoint, subset_id); 10,030 records per evaluation seed; the same episode set in every pass and checkpoint.
import json, glob, sys, re, collections, hashlib, statistics
base = sys.argv[1]
CFGS = ['none', 'dinov3', 'c-radiov4']; SEEDS = [41, 42, 43]
# model.pt pins of the three checkpoints, the same as on the clean passes (this folder's LOG, 2026-12-04T10:14Z entry)
PIN = {'none': '921a6402', 'dinov3': 'dc682eb3', 'c-radiov4': '04fb86cc'}
Y = {}; Ypool = {}; cat = {}; suite = {}; pins = {}; epsets = {}
for cfg in CFGS:
    fs = sorted(glob.glob(f'{base}/lp/{cfg}-s0/stacking-encoders-afm-lp-{cfg}-s0-*.log'))
    assert len(fs) == 16, (cfg, len(fs))
    recs = []; shards = []; p = set()
    for f in fs:
        t = open(f, encoding='utf-8').read()
        m = re.search(r'^=== FILE (\S+) sha256 (\w+) bytes (\d+) lines (\d+)\n(.*?)^=== END \1$', t, re.S | re.M)
        assert m, f
        name, sha, _, nl, body = m.groups()
        assert hashlib.sha256(body.encode()).hexdigest() == sha, f
        lines = [l for l in body.split('\n') if l.strip()]
        assert len(lines) == int(nl), f
        assert re.search(r'^=== exit 0', t, re.M) and '[errors] no .errors.jsonl' in t, f
        shards.append(int(re.search(r'lp-shard(\d+)of16', name).group(1)))
        p |= set(re.findall(r'^=== MODEL (\w+)', t, re.M))
        recs += [json.loads(l) for l in lines]
    assert sorted(shards) == list(range(16)), (cfg, shards)
    assert len(p) == 1, (cfg, p); pins[cfg] = next(iter(p))[:8]
    assert pins[cfg] == PIN[cfg], (cfg, pins[cfg], PIN[cfg])
    keys = {(r['suite'], r['episode_id'], r['eval_seed']) for r in recs}
    assert len(recs) == 30090 and len(keys) == 30090, cfg
    ident = {(r['benchmark'], r['config'], r['train_seed'], r['checkpoint'], r['subset_id']) for r in recs}
    assert len(ident) == 1 and next(iter(ident))[:3] == ('libero_plus', cfg, 0), ident
    for k in SEEDS:
        rk = [r for r in recs if r['eval_seed'] == k]
        assert len(rk) == 10030, (cfg, k, len(rk))
        epsets[(cfg, k)] = frozenset((r['suite'], r['episode_id']) for r in rk)
        Y[(cfg, k)] = 100 * sum(r['success'] for r in rk) / len(rk)
        print(f'{cfg} pass {k}: {sum(r["success"] for r in rk)} / {len(rk)} = {Y[(cfg, k)]:.3f}  (missing of 10,030: {10030 - len(rk)})')
    Ypool[cfg] = sum(Y[(cfg, k)] for k in SEEDS) / 3
    s = collections.defaultdict(lambda: [0, 0]); c = collections.defaultdict(lambda: [0, 0])
    for r in recs:
        s[r['suite']][0] += r['success']; s[r['suite']][1] += 1
        c[r['category']][0] += r['success']; c[r['category']][1] += 1
    suite[cfg] = {k: v for k, v in sorted(s.items())}; cat[cfg] = {k: v for k, v in sorted(c.items())}
    print(f'{cfg}: Y = {Ypool[cfg]:.3f}, SD over passes {statistics.stdev([Y[(cfg, k)] for k in SEEDS]):.3f}, pin {pins[cfg]}, ident {next(iter(ident))[3:]}')
    print('  by suite (pooled):', '; '.join(f'{k} {v[0]}/{v[1]} = {100*v[0]/v[1]:.3f}' for k, v in suite[cfg].items()))
assert len(set(epsets.values())) == 1, 'episode sets differ between passes or checkpoints'
print('episode set: the same 10,030 (suite, episode_id) in all 9 passes')
# Stage 2 joint-mask, seed 0 (verified, stage 2 LOG.md; recorded there, not recomputed here): Y from lines 809 (none), 954 (dinov3), 916 (c-radiov4);
# category rates, three passes pooled, from lines 811, 956 and 918.
OLD_Y = {'none': 50.831, 'dinov3': 41.741, 'c-radiov4': 44.606}
OLD_CAT = {
    'none': {'Objects Layout': 72.15, 'Language Instructions': 69.66, 'Light Conditions': 68.97, 'Robot Initial States': 57.16, 'Sensor Noise': 38.35, 'Camera Viewpoints': 26.16, 'Background Textures': 20.57},
    'dinov3': {'Background Textures': 31.939, 'Camera Viewpoints': 21.639, 'Language Instructions': 47.647, 'Light Conditions': 62.785, 'Objects Layout': 54.536, 'Robot Initial States': 38.581, 'Sensor Noise': 38.601},
    'c-radiov4': {'Objects Layout': 60.24, 'Light Conditions': 59.55, 'Language Instructions': 51.70, 'Robot Initial States': 42.77, 'Sensor Noise': 41.72, 'Background Textures': 33.21, 'Camera Viewpoints': 24.54},
}
HALF = {'dinov3': 4.545, 'c-radiov4': 3.1125}
CLEAN_GATE_PASSED = True; CLEAN_CASE = 1  # this folder's LOG, 2026-12-04T10:14Z entry, PR #146
def band(x, e): return 'low' if x <= 2.0 else ('high' if x >= HALF[e] else 'mid')
print(f'Baseline line: Y(none) - 50.831 = {Ypool["none"] - 50.831:+.3f}')
zones = {}; disagree = {}
for e in ['dinov3', 'c-radiov4']:
    DL = Ypool['none'] - Ypool[e]; RL = Ypool[e] - OLD_Y[e]; d = [Y[('none', k)] - Y[(e, k)] for k in SEEDS]
    if DL <= 2.0 and RL >= HALF[e]: z = 'closes'
    elif DL <= 2.0: z = 'closes by the baseline falling'
    elif DL >= HALF[e]: z = 'stays'
    else: z = 'partly closes'
    zones[e] = z; disagree[e] = len({band(x, e) for x in d}) > 1
    print(f'{e}: DL = {DL:.3f}, RL = {RL:+.3f} (edge {HALF[e]}), d_k = ' + ' / '.join(f'{x:.3f}' for x in d)
          + f', bands {[band(x, e) for x in d]}, zone "{z}"' + (', "passes disagree"' if disagree[e] else ''))
    print(f'  {e} vs none: Y {"above" if Ypool[e] > Ypool["none"] else "below"} none; per pass ' + ', '.join(f'{k} {"above" if Y[(e,k)] > Y[("none",k)] else "below"}' for k in SEEDS))
if not CLEAN_GATE_PASSED: print('case: none claimed (clean validity gate failed)')
elif all(z == 'closes' for z in zones.values()) and not any(disagree.values()) and CLEAN_CASE == 1: print('case: L1')
elif all(z == 'stays' for z in zones.values()) and not any(disagree.values()): print('case: L2')
else: print('case: L3')
print('Categories, three passes pooled: new mask (successes/rollouts = rate) beside stage 2 joint mask (rate); new minus old')
for cfg in CFGS:
    for k, v in cat[cfg].items():
        r = 100 * v[0] / v[1]
        print(f'  {cfg:9s} {k:22s} {v[0]:5d}/{v[1]:5d} = {r:6.2f}   old {OLD_CAT[cfg][k]:6.2f}   {r - OLD_CAT[cfg][k]:+6.2f}')
print('Categories, encoder vs none under the new mask (pooled rates):')
for e in ['dinov3', 'c-radiov4']:
    print(f'  {e}: ' + '; '.join(f'{k} {"above" if cat[e][k][0]/cat[e][k][1] > cat["none"][k][0]/cat["none"][k][1] else "below"}' for k in cat['none']))

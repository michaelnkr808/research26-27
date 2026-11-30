
import sys, os, re, glob, json, hashlib, collections, statistics
# usage: lp_final.py <pair_dir> <pin_sha> <out_json>   final-attempt checks over pod logs + volume logs, then the tally
d, pin, outj = sys.argv[1:4]
cands = sorted(glob.glob(os.path.join(d, 'stacking-encoders-pairings-lp-*.log')) + glob.glob(os.path.join(d, 'volume', 'pairings-lp-*.log')))
by = collections.defaultdict(list)
for p in cands:
    txt = open(p, encoding='utf-8', errors='replace').read()
    sh = int(re.search(r'SHARD=(\d+) NSHARDS=16', txt).group(1))
    by[sh].append((p, txt))
rep = {'shards': {}, 'cross_checks': []}
rows_all = []
for sh in sorted(by):
    finals = [(p, t) for p, t in by[sh] if '\n=== exit 0' in t]
    bodies = {}
    for p, t in finals:
        f = re.search(r'^=== FILE (\S+) sha256 (\w+) bytes (\d+) lines (\d+)\n(.*?)^=== END \1$', t, re.M | re.S)
        if f: bodies[os.path.basename(p)] = (f, t)
    expect = 1881 if sh < 10 else 1880
    full = {k: v for k, v in bodies.items() if int(v[0].group(4)) == expect}
    part = {k: v for k, v in bodies.items() if int(v[0].group(4)) != expect}
    if len(set(v[0].group(2) for v in full.values())) != 1: rep['cross_checks'].append((sh, 'DIFFERENT or no full bodies', list(full)))
    elif len(full) > 1: rep['cross_checks'].append((sh, 'same full body in', sorted(full)))
    if full:
        fb = next(iter(full.values()))[0].group(5)
        for k, v in part.items():
            ok = fb.startswith(v[0].group(5))
            rep['cross_checks'].append((sh, ('partial body (interrupted attempt) is a prefix of the final: ' if ok else 'DIFFERENT partial body: ') + v[0].group(4) + ' lines', k))
    name, (f, t) = sorted(full.items())[0] if full else (None, (None, ''))
    info = {'log': name, 'attempt_logs': len(by[sh]), 'exit0': bool(finals)}
    info['model_ok'] = set(re.findall(r'^=== MODEL (\w+)', t, re.M)) == {pin}
    m = re.search(r'^MODE: .*$', t, re.M); info['mode'] = m.group(0) if m else None
    info['no_errors_file'] = '[errors] no .errors.jsonl for this shard' in t
    if f:
        body = f.group(5).encode()
        info.update(file=f.group(1), lines=int(f.group(4)), sha_ok=hashlib.sha256(body).hexdigest()==f.group(2), bytes_ok=len(body)==int(f.group(3)), lines_ok=body.count(b'\n')==int(f.group(4)))
        rows = [json.loads(l) for l in body.decode().splitlines() if l.strip()]
        info['timing_rows'] = sum(1 for r in rows if r.get('timing_only'))
        rows_all += rows
        os.makedirs(os.path.join(d, 'records'), exist_ok=True)
        open(os.path.join(d, 'records', f.group(1)), 'wb').write(body)
    rep['shards'][sh] = info
rep['n_shards'] = len(rep['shards'])
rep['all_ok'] = rep['n_shards'] == 16 and all(v['exit0'] and v['model_ok'] and v['no_errors_file'] and v.get('sha_ok') and v.get('bytes_ok') and v.get('lines_ok') and v.get('timing_rows')==0 for v in rep['shards'].values()) and not any('DIFFERENT' in c[1] for c in rep['cross_checks'])
if rep['all_ok']:
    keys = collections.Counter((r['suite'], r['episode_id'], r['eval_seed']) for r in rows_all)
    meta = collections.Counter((r['benchmark'], r['config'], r['train_seed'], r['checkpoint']) for r in rows_all)
    out = {'rows': len(rows_all), 'unique_keys': len(keys), 'dup_keys': sum(1 for k, c in keys.items() if c > 1), 'meta': {str(k): v for k, v in meta.items()}}
    def rate(fn):
        s = collections.defaultdict(lambda: [0, 0])
        for r in rows_all:
            k = fn(r); s[k][0] += r['success']; s[k][1] += 1
        return {str(k): (v[0], v[1], round(100 * v[0] / v[1], 3)) for k, v in sorted(s.items())}
    out['by_eval_seed'] = rate(lambda r: r['eval_seed'])
    rates = [v[2] for v in out['by_eval_seed'].values()]
    out['Y'] = round(sum(rates) / len(rates), 3); out['sd_eval_seed'] = round(statistics.stdev(rates), 3)
    out['by_suite'] = rate(lambda r: r['suite']); out['by_category'] = rate(lambda r: r['category'])
    rep['tally'] = out
json.dump(rep, open(outj, 'w'), indent=1)
print(json.dumps({'n_shards': rep['n_shards'], 'all_ok': rep['all_ok'], 'cross': rep['cross_checks'], 'nonfresh': {k: v['mode'] for k, v in rep['shards'].items() if v['mode'] != 'MODE: fresh'}, 'tally': {k: rep.get('tally', {}).get(k) for k in ('rows','unique_keys','dup_keys','meta','by_eval_seed','Y','sd_eval_seed')}}, indent=1))

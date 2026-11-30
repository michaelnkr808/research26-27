
import sys, os, re, glob, json, hashlib
# usage: lp_check_pods.py <dir> <pin_sha>   (integrity only; prints no outcome)
d, pin = sys.argv[1:3]
rep = {}
for p in sorted(glob.glob(os.path.join(d, 'stacking-encoders-pairings-lp-*.log'))):
    txt = open(p, encoding='utf-8', errors='replace').read()
    sh = int(re.search(r'SHARD=(\d+) NSHARDS=16', txt).group(1))
    info = {'log': os.path.basename(p), 'exit0': '\n=== exit 0' in txt}
    info['model_ok'] = set(re.findall(r'^=== MODEL (\w+)', txt, re.M)) == {pin}
    m = re.search(r'^MODE: .*$', txt, re.M); info['mode'] = m.group(0) if m else None
    info['no_errors_file'] = '[errors] no .errors.jsonl for this shard' in txt
    f = re.search(r'^=== FILE (\S+) sha256 (\w+) bytes (\d+) lines (\d+)\n(.*?)^=== END \1$', txt, re.M | re.S)
    if f:
        body = f.group(5).encode()
        info.update(file=f.group(1), lines=int(f.group(4)), sha_ok=hashlib.sha256(body).hexdigest()==f.group(2), bytes_ok=len(body)==int(f.group(3)), lines_ok=body.count(b'\n')==int(f.group(4)))
        info['timing_rows'] = sum(1 for l in body.decode().splitlines() if l.strip() and json.loads(l).get('timing_only'))
    g = re.search(r'\[gpu-summary\] rollout-envs4: (\d+) samples, mean ([\d.]+)%', txt); info['gpu_rollout_mean'] = float(g.group(2)) if g else None
    fin = re.search(r'finished: (\d+) records, (\d+) errors', txt); info['finished'] = fin.group(0) if fin else None
    rep[sh] = info
ok = all(v['exit0'] and v['model_ok'] and v['no_errors_file'] and v.get('sha_ok') and v.get('bytes_ok') and v.get('lines_ok') and v.get('timing_rows')==0 for v in rep.values())
print(json.dumps({'shards_present': sorted(rep), 'all_ok': ok, 'shards': rep}, indent=1))

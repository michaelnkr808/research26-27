
import sys, re, base64, gzip, hashlib, os, json
log, outroot = sys.argv[1:3]
txt = open(log, encoding='utf-8').read()
res = []
for m in re.finditer(r'^@@@ BEGIN (\S+) sha256 (\w+) bytes (\d+)\n(.*?)^@@@ END \1$', txt, re.M | re.S):
    path, sha, n, b64 = m.groups()
    raw = gzip.decompress(base64.b64decode(b64))
    name = os.path.basename(path)
    cfgk = 'dinov3-c-radiov4-s0' if 'c-radiov4' in name else 'dinov3-siglip2-s0'
    d = os.path.join(outroot, cfgk, 'volume'); os.makedirs(d, exist_ok=True)
    open(os.path.join(d, name), 'wb').write(raw)
    res.append((name, hashlib.sha256(raw).hexdigest() == sha and len(raw) == int(n)))
print(json.dumps({'files': len(res), 'all_ok': all(ok for _, ok in res), 'bad': [n for n, ok in res if not ok], 'names': [n for n, _ in res]}))

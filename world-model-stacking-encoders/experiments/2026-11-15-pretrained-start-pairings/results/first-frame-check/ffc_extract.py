
import sys, re, base64, hashlib, os, json
log, outd = sys.argv[1:3]
t = open(log, encoding='utf-8').read()
res = {}
m = re.search(r'^=== FILE result.json sha256 (\w+) bytes (\d+) path \S+\n(.*?)\n=== END result.json$', t, re.M | re.S)
b = m.group(3).encode(); open(os.path.join(outd, 'dryrun-result.json'), 'wb').write(b)
res['result'] = (hashlib.sha256(b).hexdigest() == m.group(1), len(b) == int(m.group(2)))
for p in re.finditer(r'^=== PNG (\S+) sha256 (\w+) bytes (\d+)\n(\S+)\n=== END PNG$', t, re.M):
    raw = base64.b64decode(p.group(4)); open(os.path.join(outd, 'dryrun-' + p.group(1)), 'wb').write(raw)
    res[p.group(1)] = (hashlib.sha256(raw).hexdigest() == p.group(2), len(raw) == int(p.group(3)))
print(json.dumps(res))

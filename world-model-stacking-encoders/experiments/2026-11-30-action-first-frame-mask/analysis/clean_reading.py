# Clean LIBERO reading for the action first-frame mask experiment (PLAN "Statistic" and "Reading rule").
# Reads the nine clean passes' pod logs (records between "=== FILE" and "=== END"), checks coverage, prints B_k(c)
# with per-suite successes, S(c), the validity gate, D(e), R(e), D_41(e) and the zone per encoder.
# Usage: /opt/homebrew/bin/python3.11 -I analysis/clean_reading.py results   (results/ in the main checkout; gitignored)
# Coverage asserted per pass: exactly 4 pod logs; each records body's sha256 equal to its "=== FILE" line; 2,000 records,
# 2,000 unique (suite, episode, instruction) keys, 500 per suite; every record config/eval_seed/clean50/train_seed 0;
# one "=== MODEL" pin per configuration, the same on all three passes.
import json,glob,sys,collections,hashlib
base=sys.argv[1]
B={};pins={}
for cfg in ['none','dinov3','c-radiov4']:
  for k in [41,42,43]:
    fs=sorted(glob.glob(f'{base}/clean-e{k}/stacking-encoders-afm-clean-{cfg}-s0-e{k}-*.log'))
    assert len(fs)==4, (cfg,k,len(fs))
    recs=[]
    for f in fs:
      L=open(f).read().split('\n')
      fl=[l for l in L if l.startswith('=== FILE')]; assert len(fl)==1, f
      b=L.index(fl[0]); e=[i for i,l in enumerate(L) if l.startswith('=== END')][0]
      body=[x for x in L[b+1:e] if x.startswith('{')]
      assert hashlib.sha256(('\n'.join(body)+'\n').encode()).hexdigest()==fl[0].split()[4], f
      for l in L:
        if l.startswith('=== MODEL'): pins.setdefault(cfg,set()).add(l.split()[2])
      recs+=[json.loads(x) for x in body]
    assert len(recs)==2000 and len({(r['suite'],r['episode_id'],r['instruction']) for r in recs})==2000
    assert all(r['config']==cfg and r['eval_seed']==k and r['subset_id']=='clean50' and r['train_seed']==0 for r in recs)
    by=collections.Counter(); n=collections.Counter()
    for r in recs: by[r['suite']]+=r['success']; n[r['suite']]+=1
    assert all(v==500 for v in n.values())
    B[(cfg,k)]=sum(100*by[s]/500 for s in by)/4
    print(cfg,k,sum(by.values()),'%.2f'%B[(cfg,k)],dict(sorted(by.items())))
for cfg in pins: assert len(pins[cfg])==1, (cfg,pins[cfg])
print('pins', {c:next(iter(p))[:8] for c,p in pins.items()})
S={c:sum(B[(c,k)] for k in [41,42,43])/3 for c in ['none','dinov3','c-radiov4']}
old={'dinov3':85.7,'c-radiov4':76.65}; half={'dinov3':3.425,'c-radiov4':7.95}
gate=S['none']>=90.0
print('S',{c:round(v,4) for c,v in S.items()}, 'gate', 'passed' if gate else 'FAILED')
zones={}
for e in ['dinov3','c-radiov4']:
  D=S['none']-S[e]; R=B[(e,41)]-old[e]; D41=B[('none',41)]-B[(e,41)]
  if D<=2.0 and R>=half[e]: z='closes'
  elif D<=2.0: z='closes by the baseline falling'
  elif D>=half[e]: z='stays'
  else: z='partly closes'
  zones[e]=z
  print(e,'D=%.4f R=%.4f D41=%.4f edge=%.3f zone=%s%s'%(D,R,D41,half[e],z,'' if gate else ' (baseline changed by the mask)'))
print('none B41 - 92.55 = %.2f'%(B[('none',41)]-92.55))
if not gate: print('case: none claimed (validity gate failed)')
elif all(z=='closes' for z in zones.values()): print('case: 1 (both encoders "closes")')
elif all(z=='stays' for z in zones.values()): print('case: 2 (both encoders "stays")')
else: print('case: 3 (anything else)')

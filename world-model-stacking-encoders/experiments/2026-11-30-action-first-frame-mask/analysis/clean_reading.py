# Clean LIBERO reading for the action first-frame mask experiment (PLAN "Statistic" and "Reading rule").
# Reads the nine clean passes' pod logs (records between "=== FILE" and "=== END"), checks coverage, prints B_k(c)
# with per-suite successes, S(c), the validity gate, D(e), R(e), D_41(e) and the zone per encoder.
# Usage: /opt/homebrew/bin/python3.11 -I analysis/clean_reading.py results   (results/ in the main checkout; gitignored)

import json,glob,sys,collections
base=sys.argv[1]
B={};cnt={}
for cfg in ['none','dinov3','c-radiov4']:
  for k in [41,42,43]:
    recs=[]
    for f in sorted(glob.glob(f'{base}/clean-e{k}/stacking-encoders-afm-clean-{cfg}-s0-e{k}-*.log')):
      L=open(f).read().split('\n'); 
      b=[i for i,l in enumerate(L) if l.startswith('=== FILE')][0]; e=[i for i,l in enumerate(L) if l.startswith('=== END')][0]
      recs+=[json.loads(x) for x in L[b+1:e] if x.startswith('{')]
    assert len(recs)==2000 and len({(r['suite'],r['episode_id'],r['instruction']) for r in recs})==2000
    assert all(r['config']==cfg and r['eval_seed']==k and r['subset_id']=='clean50' for r in recs)
    by=collections.Counter(); n=collections.Counter()
    for r in recs: by[r['suite']]+=r['success']; n[r['suite']]+=1
    assert all(v==500 for v in n.values())
    B[(cfg,k)]=sum(100*by[s]/500 for s in by)/4
    cnt[(cfg,k)]=(sum(by.values()),dict(sorted(by.items())))
    print(cfg,k,cnt[(cfg,k)][0],'%.2f'%B[(cfg,k)],cnt[(cfg,k)][1])
S={c:sum(B[(c,k)] for k in [41,42,43])/3 for c in ['none','dinov3','c-radiov4']}
old={'dinov3':85.7,'c-radiov4':76.65}; half={'dinov3':3.425,'c-radiov4':7.95}
print('S',{c:round(v,4) for c,v in S.items()}, 'gate', S['none']>=90.0)
for e in ['dinov3','c-radiov4']:
  D=S['none']-S[e]; R=B[(e,41)]-old[e]; D41=B[('none',41)]-B[(e,41)]
  if D<=2.0 and R>=half[e]: z='closes'
  elif D<=2.0: z='closes by the baseline falling'
  elif D>=half[e]: z='stays'
  else: z='partly closes'
  print(e,'D=%.4f R=%.4f D41=%.4f edge=%.3f zone=%s'%(D,R,D41,half[e],z))
print('none B41 - 92.55 = %.2f'%(B[('none',41)]-92.55))

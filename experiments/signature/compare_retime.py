"""Speed at equal recall over both re-timing rounds: geometric mean of the rounds per setting,
upper envelope, log-speed interpolated linearly in recall between measured settings."""
import json,glob,math,os
R='experiments/results/signature/retime/'
S=['hsp','near64-cov2','near32-cov2','near64-cov0','misi-cov0']
for d,T in (('glove',(.91,.92,.93,.94,.95,.96,.97,.98,.985)),('sift',(.975,.98,.985,.99,.995,.997))):
    C={};B={};spread=0
    for s in S:
        rs=[json.load(open(R+f'{d}-{s}-r{r}.json')) for r in (1,2)]
        B[s]=[round(x['build']) for x in rs]; p=[]
        for a,b in zip(rs[0]['rows'],rs[1]['rows']):
            key=lambda x:[x.get(k) for k in('k_s','C','kr','C1')]
            assert key(a)==key(b) and abs(a['recall']-b['recall'])<1e-9,(s,a,b)
            p.append((a['recall'],math.sqrt(a['qps']*b['qps']))); spread=max(spread,abs(a['qps']/b['qps']-1))
        C[s]=[x for x in sorted(p) if not any(y[0]>=x[0] and y[1]>x[1] for y in p)]
    def at(s,t):
        c=C[s]
        if t>c[-1][0]: return None
        if t<c[0][0]: return None
        for (r0,q0),(r1,q1) in zip(c,c[1:]):
            if r0<=t<=r1: return math.exp(math.log(q0)+(t-r0)/(r1-r0)*math.log(q1/q0))
    print(d,'max round-to-round difference %.1f%%'%(100*spread),'builds',B)
    for t in T:
        v={s:at(s,t) for s in S}; near=[v[s] for s in S[1:4] if v[s]]
        print(t,{s:v[s] and round(v[s]) for s in S},'hsp/best nearest',v['hsp'] and near and round(v['hsp']/max(near),2),'near64-cov0/misi',v['near64-cov0'] and v['misi-cov0'] and round(v['near64-cov0']/v['misi-cov0'],2),'hsp/misi',v['hsp'] and v['misi-cov0'] and round(v['hsp']/v['misi-cov0'],2))

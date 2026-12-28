"""Place names: fastest setting, and setting with fewest distances, per recall target. Chosen on tuning queries
(round 1), reported on test queries (geometric mean of both rounds); plus interpolated test-side envelopes."""
import json,math
S=['hsp','near32-cov2','near64-cov2','near32-cov0','near64-cov0','misi-cov0']; R='experiments/results/signature/strings-hsp/'
D={s:[json.load(open(f'{R}{s}-r{r}.json')) for r in (1,2)] for s in S}
key=lambda x:tuple(x.get(k) for k in('k_s','C','kr','rescore'))
P={}; sp=0
for s in S:
    a,b=({key(x):x for x in d['rows']} for d in D[s]); P[s]=[]
    for k,x in a.items():
        y=b[k]; assert abs(x['recall_tune']-y['recall_tune'])<1e-9,(s,k)
        q=[z['qps'] for z in(x,y) if 'qps' in z]
        if len(q)==2: sp=max(sp,abs(q[0]/q[1]-1))
        if q: P[s].append(dict(k=k,rt=x['recall_tune'],r=(x if 'recall' in x else y)['recall'],q=math.exp(sum(map(math.log,q))/len(q)),d=x['dist'],both=len(q)==2,st=(x if 'recall' in x else y).get('stages')))
    print(s,'build',[round(d['build']) for d in D[s]],'degree',D[s][0].get('degree'),'load',[round(d['load'][0]) for d in D[s]])
print('max round difference %.1f%%'%(100*sp))
def env(p,f,t):
    p=sorted((x['r'],f(x)) for x in p); c=[x for x in p if not any(y[0]>=x[0] and y[1]>x[1] for y in p)]
    if t>c[-1][0] or t<c[0][0]: return None
    for (r0,q0),(r1,q1) in zip(c,c[1:]):
        if r0<=t<=r1: return math.exp(math.log(q0)+(t-r0)/(r1-r0)*math.log(q1/q0)) if r1>r0 else q1
for nm,f,g in(('qps',lambda x:x['q'],1),('dist',lambda x:1/x['d'],-1)):
    print('==',nm)
    for t in(.95,.98,.99,.995,.998):
        o={}
        for s in S:
            c=[x for x in P[s] if x['rt']>=t]
            if c: b=max(c,key=f); o[s]=(round(b['r'],4),round(f(b)**g),b['k'])
        e={s:env(P[s],f,t) for s in S}; n=[e[s] for s in S[1:5] if e[s]]
        print(t,'picked',o); print('   interpolated',{s:e[s] and round(e[s]**g) for s in S},'hsp/best nearest',e['hsp'] and n and round((e['hsp']/max(n))**g,2))
        if nm=='qps':
            for s in S[1:5]:
                v={w:env([x for x in P[s] if (x['k'][3] is False)==w],f,t) for w in(True,False)}; print('     ',s,'vote',v[True] and round(v[True]),'rescored',v[False] and round(v[False]))
for s in('hsp','near32-cov0'):
    b=max((x for x in P[s] if x['rt']>=.99),key=lambda x:x['q']); print(s,b)

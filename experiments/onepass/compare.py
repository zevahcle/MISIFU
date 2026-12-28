"""Cheapest total per recall target, by distances and by time; then build + r*n outside queries."""
import json,sys
from pathlib import Path
pre=sys.argv[1]; S=('misi','graft','hnsw','nnd'); D={s:json.load(open(f'experiments/results/onepass/{pre}-{s}.json'))['rows'] for s in S if Path(f'experiments/results/onepass/{pre}-{s}.json').exists()}
cfg=lambda r:{k:v for k,v in r.items() if k in('alpha','K','ef','T','harvest','cap','k_s','C','M','efc','rho')}
for key,lab in(('total_dist','distances per object'),('total_s','seconds')):
    print('== self-join,',lab)
    for t in(.9,.95,.98,.99,.995):
        b={s:min((r for r in D[s] if r['recall']>=t),key=lambda r:r[key],default=None) for s in D}
        print(t,{s:r and (round(r[key],1),round(r['recall'],4),round(r['build_dist'])) for s,r in b.items()}); 
        riv=[r[key] for s,r in b.items() if r and s!='misi']
        if b.get('misi') and riv: print('    best rival / misi %.2f'%(min(riv)/b['misi'][key]),{s:cfg(r) for s,r in b.items() if r} if key=='total_dist' and t in(.95,.99) else '')
for key in('dist','s'):
    print('== outside queries, r per object, by',key)
    for t in(.95,.99):
        for q in(.01,.1,.3,1,3):
            f=(lambda r:r['build_dist']+q*r['out_dist']) if key=='dist' else (lambda r:r['build_s']+q*NN/r['out_qps'])
            NN=int(json.load(open(f'experiments/results/onepass/{pre}-misi.json'))['args']['n'])
            b={s:min((f(r) for r in D[s] if r['out_recall']>=t),default=None) for s in D if s!='nnd'}; print(t,'r',q,{s:v and round(v,1) for s,v in b.items()})

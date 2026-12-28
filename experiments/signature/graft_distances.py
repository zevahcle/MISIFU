"""Distances GRAFT over the whole of SIFT-1M needs per query (own best-first search on its graph, as in estimate_query.py) and per object to build."""
import heapq,json,time,h5py,numpy as np,graft
h=h5py.File('data/sift-128-euclidean.hdf5'); X=np.array(h['train'],np.float32); Q=np.array(h['test'][:500],np.float32); xx=np.einsum('ij,ij->i',X,X)
P=np.argpartition; gt=[]
for i in range(0,500,100): D=(Q[i:i+100]**2).sum(1)[:,None]+xx[None]-2*Q[i:i+100]@X.T; gt.append(P(D,10,1)[:,:10])
gt=np.concatenate(gt); out=[]
def beam(q,ef,p,g,roots):
    seen=set(int(x) for x in roots); r=np.fromiter(seen,int); d=((X[r]-q)**2).sum(1); H=list(zip(d.tolist(),r.tolist())); heapq.heapify(H); B=[(-a,b) for a,b in H]; heapq.heapify(B)
    while len(B)>ef: heapq.heappop(B)
    while H:
        a,x=heapq.heappop(H)
        if len(B)>=ef and a>-B[0][0]: break
        N=[y for y in g[p[x]:p[x+1]].tolist() if y not in seen]
        if not N: continue
        seen.update(N)
        for e,y in zip(((X[N]-q)**2).sum(1).tolist(),N):
            if len(B)<ef or e<-B[0][0]:
                heapq.heappush(H,(e,y)); heapq.heappush(B,(-e,y))
                if len(B)>ef: heapq.heappop(B)
    return len(seen),[y for _,y in sorted(B,reverse=True)[:10]]
for name,kw in(('default',{}),('cheap',dict(T=2,harvest=50,harvest_cap=32))):
    t=time.time(); g=graft.build(X,threads=10,seed=1,**kw); bs=time.time()-t; G=g.graph; p,i,r=[np.asarray(z).ravel() for z in (G() if callable(G) else G)]
    for ef in(10,16,24,32,48,64,100,150,200,400):
        z=[beam(q,ef,p,i,r) for q in Q]; rec=np.mean([len(set(a[1])&set(b.tolist()))/10 for a,b in zip(z,gt)]); out.append(dict(build=name,build_s=bs,build_dist=g.n_dist_build/len(X),ef=ef,dist=float(np.mean([a[0] for a in z])),recall=float(rec))); print(out[-1],flush=True)
        if rec>.997: break
json.dump(out,open('experiments/results/signature/graft-distances-sift.json','w'),indent=1)
S=X[np.sort(np.random.default_rng(1).choice(len(X),20000,replace=False))]; g=graft.build(S,threads=10,seed=1); print('sample graph build distances per database object',g.n_dist_build/len(X))

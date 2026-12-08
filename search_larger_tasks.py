"""Fixed-budget exact-readout searches at n=16,32,64; no labels used.
Random budgets are generated before any solve and completed in full.
Global two-means is obtained from all circular arc cuts (O(n^2) scores).
"""
from pathlib import Path
import json,time,argparse
import numpy as np
from threadpoolctl import threadpool_limits
from circle_two_means import solve_operator
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/v12';OUT.mkdir(exist_ok=True)

def features(images):
    gy,gx=np.gradient(images,axis=(1,2))
    return [images[:,:,:4].reshape(len(images),-1),images[:,:,4:].reshape(len(images),-1),np.hypot(gx,gy).reshape(len(images),-1)]
def sources(fs,idx):
    ss=[]
    for F in fs:
        x=F[idx]; sd=x.std(0);sd[sd==0]=1.; z=(x-x.mean(0))/sd;S=z@z.T;ss.append(S/np.trace(S))
    return np.array(ss)

def search(n,budget,seed,view_protocol="L"):
    images=np.load(ROOT/'results/digits_audit_arrays.npz')['images'];fs=features(images) if view_protocol=='L' else [images[:,:,j:j+6].reshape(len(images),-1) for j in (0,1,2)]
    rng=np.random.default_rng(seed);samples=np.array([np.sort(rng.choice(300,n,replace=False)) for _ in range(budget)])
    counts=dict(total=budget,singletons=0,proper=0,reversed=0,boundary=0)
    records=[];events=[];t0=time.time(); coal=[(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]
    for it,idx in enumerate(samples):
        ss=sources(fs,idx); checked=[];A=None;single=False;proper=False;rev=False
        for j,c in enumerate(coal):
            o=solve_operator(ss[list(c)].mean(0));lab=o['labels'];score=o['score'];gap=o['arc_gap']
            checked.append(dict(coalition=[k+1 for k in c],labels=lab.tolist(),arc_gap=gap,eigengap=o['eigengap'],score=score))
            if gap<1e-8 or o['eigengap']<1e-10:counts['boundary']+=1;break
            if j==0:A=lab
            if j<6 and not np.array_equal(lab,A):break
            if j==2:single=True;counts['singletons']+=1
            if j==5:proper=True;counts['proper']+=1
            if j==6 and not np.array_equal(lab,A):
                rev=True;counts['reversed']+=1
                events.append(dict(trial=it,indices=idx.tolist(),A=A.tolist(),B=lab.tolist(),checked=checked))
                print('EVENT',n,it, 'min gap',min(x['arc_gap'] for x in checked),flush=True)
                np.savez_compressed(OUT/f'large_witness_{view_protocol}_n{n}_t{it}.npz',systems=ss,indices=idx,A=A,B=lab)
        records.append(dict(trial=it,indices=idx.tolist(),singleton_agreement=single,proper_agreement=proper,reversal=rev,checked=checked))
        if (it+1)%2000==0:print('progress',n,it+1,counts,round(time.time()-t0,1),flush=True)
    out=dict(n=n,budget=budget,seed=seed,view_protocol=view_protocol,preprocessing='within-subtask fixed across coalitions',counts=counts,events=events,trials=records,
             seconds=time.time()-t0,unique_sets=len(set(map(tuple,samples))))
    (OUT/(f'circle_search_n{n}.json' if view_protocol=='L' else f'circle_search_overlap_n{n}.json')).write_text(json.dumps(out))
    print('DONE',n,counts,'time',out['seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int);p.add_argument('--budget',type=int);p.add_argument('--seed',type=int);p.add_argument('--views',choices=['L','overlap'],default='L');a=p.parse_args()
    with threadpool_limits(limits=1):search(a.n,a.budget,a.seed,a.views)

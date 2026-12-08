"""Independent circle readout and fixed-budget class-pair prevalence audit.

No imports from the manuscript project. Draw order matches scale2.py's first
three O-protocol batches. Task indices and all positive witnesses are retained.
"""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_name] = '1'
from pathlib import Path
import argparse, hashlib, itertools, json, time
import numpy as np
from scipy.linalg import eigh
from sklearn.datasets import load_digits

HERE = Path(__file__).resolve().parents[1]/'results/scale_analysis'
HERE.mkdir(exist_ok=True)
def canonical(y):
    return np.asarray(y, dtype=np.int8) ^ int(y[0])

def arc_scores(x):
    n = len(x)
    order = np.argsort(np.arctan2(x[:,1],x[:,0]), kind='stable')
    xx = x[order]
    pref = np.vstack((np.zeros((1,2)), np.cumsum(xx,axis=0)))
    a,b = np.triu_indices(n,1)
    s = pref[b]-pref[a]
    val = (s*s).sum(1)/(b-a) + ((pref[-1]-s)**2).sum(1)/(n-b+a)
    dup = np.all(xx==np.roll(xx,1,axis=0),axis=1)
    val[dup[a] | dup[b]] = -np.inf
    return order,a,b,val

def readout(s):
    n=len(s)
    lam,u=eigh(s,subset_by_index=(n-3,n-1),check_finite=False,driver='evr')
    x=u[:,-2:]; x=x/np.linalg.norm(x,axis=1)[:,None]
    order,a,b,val=arc_scores(x)
    win=int(val.argmax()); y=np.zeros(n,dtype=np.int8)
    y[order[a[win]:b[win]]]=1
    top=np.partition(val,-2)[-2:]
    return canonical(y),float(lam[1]-lam[0]),float(top[1]-top[0]),x

def make_operators(features,indices):
    operators=[]
    for f in features:
        z=f[indices].copy(); z-=z.mean(0)
        sd=z.std(0); sd[sd==0]=1
        z/=sd
        s=z@z.T
        operators.append(s/np.trace(s))
    return np.array(operators)

def audit_solver():
    rng=np.random.default_rng(2026111304)
    maximum=0.; total=0; strict_sign_errors=0; negative_diff=0
    for n in (4,6,8,10,12):
        masks=np.arange(1,2**(n-1))
        labs=np.column_stack((np.zeros(len(masks),dtype=np.int8),
            ((masks[:,None]>>np.arange(n-1))&1).astype(np.int8)))
        counts=labs.sum(1)
        for _ in range(40):
            theta=rng.uniform(-np.pi,np.pi,n); x=np.column_stack((np.cos(theta),np.sin(theta)))
            sums=labs@x; totalx=x.sum(0)
            scores=(sums*sums).sum(1)/counts+((totalx-sums)**2).sum(1)/(n-counts)
            order,a,b,vals=arc_scores(x)
            maximum=max(maximum,float(abs(vals.max()-scores.max())))
            for ref in (int(scores.argmax()),int(rng.integers(len(scores)))):
                reference=labs[ref]; ours=float(scores[ref])
                arc_ref=reference[order]
                cuts=np.flatnonzero(arc_ref!=np.roll(arc_ref,1))
                alt=vals.copy()
                if len(cuts)==2:
                    alt[(a==cuts[0])&(b==cuts[1])]=-np.inf
                am=float(alt.max()-ours)
                direct=scores.copy(); direct[ref]=-np.inf
                fm=float(direct.max()-ours)
                strict_sign_errors+=int((am>1e-10)!=(fm>1e-10))
                if fm>1e-10: assert abs(am-fm)<1e-10
                else: negative_diff+=int(abs(am-fm)>1e-10)
                total+=1
    return dict(states=200,reference_tests=total,max_optimal_score_difference=maximum,
        strict_sign_errors=strict_sign_errors,negative_margin_differences=negative_diff)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--tasks',type=int,default=12000)
    args=parser.parse_args(); start=time.perf_counter()
    dig=load_digits(); images=dig.images.astype(float); target=dig.target
    fs=[images[:,:,j:j+6].reshape(len(images),-1) for j in (0,1,2)]
    rng=np.random.default_rng(2026111302); pairs=list(itertools.combinations(range(10),2))
    pools=[np.flatnonzero(target==a) for a in range(10)]
    result=dict(seed=2026111302,tasks_per_batch=args.tasks,protocol='O',
        sampling='uniform class pair, balanced draws without replacement within each task',
        stable_thresholds=dict(eigengap=1e-10,arc_gap=1e-8),
        independent_solver=audit_solver(),batches=[])
    for n in (32,64,128):
        records=[]; allidx=np.empty((args.tasks,n),dtype=np.int16)
        common_flags=np.zeros(args.tasks,dtype=bool)
        consensus=0; local_stable=0; events=[]
        for task in range(args.tasks):
            ca,cb=pairs[rng.integers(len(pairs))]
            idx=np.sort(np.r_[rng.choice(pools[ca],n//2,replace=False),rng.choice(pools[cb],n//2,replace=False)])
            allidx[task]=idx
            ss=make_operators(fs,idx)
            outs=[readout(s) for s in ss]
            if any(o[1]<=1e-10 or o[2]<=1e-8 for o in outs): continue
            local_stable+=1; A=outs[0][0]
            if any(np.any(o[0]!=A) for o in outs[1:]):continue
            final=readout(ss.mean(0))
            if final[1]<=1e-10 or final[2]<=1e-8:continue
            consensus+=1;common_flags[task]=True
            k=int(np.count_nonzero(A!=final[0])); k=min(k,n-k)
            if k:
                pairouts=[readout((ss[i]+ss[j])/2) for i,j in ((0,1),(0,2),(1,2))]
                strict=all(np.array_equal(o[0],A) and o[1]>1e-10 and o[2]>1e-8 for o in pairouts)
                ev=dict(task=task,classes=[ca,cb],indices=idx.tolist(),changed_objects=k,
                    changed_pairs=k*(n-k),pair_fraction=2*k*(n-k)/(n*(n-1)),
                    A=A.tolist(),B=final[0].tolist(),strict_numerical_witness=bool(strict),
                    local_spectral_gaps=[o[1] for o in outs],local_arc_gaps=[o[2] for o in outs],
                    pair_outputs=[o[0].tolist() for o in pairouts],
                    pair_spectral_gaps=[o[1] for o in pairouts],pair_arc_gaps=[o[2] for o in pairouts],
                    full_spectral_gap=final[1],full_arc_gap=final[2])
                events.append(ev)
        path=HERE/('class_pair_O_n%d_tasks.npz'%n)
        np.savez_compressed(path,indices=allidx,consensus=common_flags)
        row=dict(n=n,tasks=args.tasks,stable_local=local_stable,consensus=consensus,
            reversals=len(events),strict_numerical_witnesses=sum(e['strict_numerical_witness'] for e in events),
            objects_histogram={str(k):sum(e['changed_objects']==k for e in events) for k in sorted(set(e['changed_objects'] for e in events))},
            conditional_reversal_rate=len(events)/consensus,events=events,task_archive=path.name,
            task_archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        result['batches'].append(row)
        (HERE/'independent_scale_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print({k:v for k,v in row.items() if k!='events'},flush=True)
    result['seconds']=time.perf_counter()-start
    result['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (HERE/'independent_scale_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('seconds',result['seconds'],flush=True)

if __name__=='__main__':main()

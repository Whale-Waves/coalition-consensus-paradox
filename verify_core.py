#!/usr/bin/env python3
"""Check the eight-point witness and the continuous parameter model S(d).

The equal-diagonal input pair of the main theorem is checked separately by
check_joint_strengthening.py; the c/1 endpoints here describe the continuous model.

Python >= 3.10, NumPy. No input datasets, no stochastic clustering optimizer.
All claimed small-instance hard readouts enumerate every nontrivial two-partition.
Floating-point verification is not an interval-arithmetic proof.
"""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
import numpy as np

C0 = 15.0/16.0
ALPHA = 0.25
TOL = 1e-10

def hadamard(n: int) -> np.ndarray:
    if n < 1 or n & (n-1):
        raise ValueError('n must be a power of two')
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h/np.sqrt(n)

def tau(c: float, s: int) -> float:
    return c+(1.0-c)/s

def gain(c: float, w: np.ndarray) -> float:
    w = np.asarray(w, dtype=float)
    root = np.sqrt(w)
    b = (1-c)*np.diag(w)+c*np.outer(root, root)
    return float(np.linalg.eigvalsh(b)[-1])

def family(m: int, d: float) -> tuple[list[np.ndarray], dict]:
    if m < 2 or not C0 <= d <= 1:
        raise ValueError('m >= 2 and 15/16 <= d <= 1 required')
    n = 1 << ((2*m+2).bit_length())
    h = hadamard(n)
    e,f,g = h[:,0],h[:,1],h[:,2]
    hs,ts = h[:,3:3+m],h[:,3+m:3+2*m]
    aa = np.sqrt(C0)*f[:,None]+np.sqrt(1-C0)*hs
    bb = np.sqrt(d)*g[:,None]+np.sqrt(1-d)*ts
    beta = ALPHA*(tau(C0,m)+tau(C0,m-1))/2
    ss = [np.outer(e,e)+ALPHA*np.outer(aa[:,i],aa[:,i])+beta*np.outer(bb[:,i],bb[:,i]) for i in range(m)]
    return ss,dict(n=n,m=m,c=C0,d=d,alpha=ALPHA,beta=beta,e=e,f=f,g=g,aa=aa,bb=bb)

def state(s: np.ndarray) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    if s.ndim != 2 or s.shape[0] != s.shape[1] or not np.isfinite(s).all():
        raise ValueError('finite square matrix required')
    if np.max(np.abs(s-s.T)) > 1e-12:
        raise ValueError('symmetric matrix required')
    if np.min(s) <= 0 or np.max(np.abs(s.sum(axis=1)-1)) > 1e-12:
        raise ValueError('constructed similarities must be positive and row-stochastic')
    lam,u = np.linalg.eigh(s)
    if lam[0] < -1e-12:
        raise ValueError('matrix fails the PSD tolerance')
    ix = np.argsort(lam)[::-1]
    lam,u=lam[ix],u[:,ix]
    if lam[1]-lam[2] <= TOL:
        raise ValueError('top-2 eigenspace is not numerically separated')
    u=u[:,:2]
    x=u/np.linalg.norm(u,axis=1,keepdims=True)
    return lam,u@u.T,x

_MASKS = {}
def masks(n: int) -> np.ndarray:
    if n > 18 or n < 3:
        raise ValueError('exhaustive verification restricted to 3 <= n <= 18')
    if n not in _MASKS:
        ids=np.arange(1,2**(n-1),dtype=np.uint64)
        z=np.zeros((ids.size,n))
        z[:,1:]=((ids[:,None] >> np.arange(n-1,dtype=np.uint64))&1)
        _MASKS[n]=z
    return _MASKS[n]

def partition_q(z: np.ndarray) -> np.ndarray:
    a=z.astype(float); b=1-a
    return np.outer(a,a)/a.sum()+np.outer(b,b)/b.sum()

def exhaustive(x: np.ndarray, f: np.ndarray, g: np.ndarray) -> dict:
    z=masks(x.shape[0]); nz=z.sum(axis=1)
    zsum=z@x; other=x.sum(axis=0)-zsum
    score=np.sum(zsum*zsum,axis=1)/nz+np.sum(other*other,axis=1)/(x.shape[0]-nz)
    ii=np.argpartition(score,-2)[-2:]; ii=ii[np.argsort(score[ii])[::-1]]
    best=z[ii[0]].astype(int)
    def matches(t):
        y=(t<0).astype(int)
        return np.array_equal(best,y) or np.array_equal(best,1-y)
    return dict(decision='A' if matches(f) else 'B' if matches(g) else 'other',
                sse=float(np.sum(x*x)-score[ii[0]]),gap=float(score[ii[0]]-score[ii[1]]),
                partitions=int(z.shape[0]))

def original() -> dict:
    signs=np.array([[1,1,1,1,1,1,1,1], [1,1,1,1,-1,-1,-1,-1],
                    [1,1,-1,-1,1,1,-1,-1], [1,-1,1,-1,1,-1,1,-1],
                    [1,-1,-1,1,1,-1,-1,1], [1,-1,1,-1,-1,1,-1,1]],dtype=float)/np.sqrt(8)
    e,f,g=signs[:3]; aa=np.sqrt(2/3)*f+np.sqrt(1/3)*signs[3:]
    ss=[np.outer(e,e)+.25*np.outer(a,a)+.2*np.outer(g,g) for a in aa]
    qd=partition_q(f<0)-partition_q(g<0)
    rows=[]; ps=[]; ks=[]; xs=[]
    for s in range(1,4):
        for t in itertools.combinations(range(3),s):
            mat=np.mean([ss[i] for i in t],axis=0)
            lam,p,x=state(mat)
            rd=exhaustive(x,f,g)
            assert rd['decision']==('B' if s==3 else 'A')
            rows.append(dict(coalition=[i+1 for i in t],lam_A=.25*tau(2/3,s),lam_B=.2,
                gap_spec=float(lam[1]-lam[2]),mu_P=float(np.sum(p*qd)),mu_K=float(np.sum((x@x.T)*qd)),**rd))
            if s==1: ps.append(p);ks.append(x@x.T);xs.append(x)
    pb=np.mean(ps,axis=0);kb=np.mean(ks,axis=0)
    lam,pf,xf=state(np.mean(ss,axis=0))
    def normal(p):
        v=np.sqrt(np.diag(p));return p/np.outer(v,v)
    npb=normal(pb); kf=xf@xf.T
    defect=dict(base=float(np.sum(kb*qd)),selection=float(np.sum((kf-npb)*qd)),
                normalization=float(np.sum((npb-kb)*qd)),fused=float(np.sum(kf*qd)))
    assert abs(defect['base']+defect['selection']+defect['normalization']-defect['fused'])<1e-10
    cat=exhaustive(np.concatenate(xs,axis=1)/np.sqrt(3),f,g)
    assert cat['decision']=='A'
    return dict(rows=rows,normalized_defect=defect,concatenated_gram=cat)

def endpoints() -> tuple[list, list]:
    rows=[]; full=[]
    for m in [2,3,4]:
        systems=[family(m,C0),family(m,1.)]
        endpoint_details=[]
        for d,(ss,meta) in zip([C0,1.],systems):
            cur=[]
            for size in range(1,m+1):
                for t in itertools.combinations(range(m),size):
                    s=np.mean([ss[i] for i in t],axis=0)
                    lam,p,x=state(s);rd=exhaustive(x,meta['f'],meta['g'])
                    want='B' if d==1 and size==m else 'A'
                    assert rd['decision']==want and rd['gap']>1e-8
                    cur.append(dict(coalition=[i+1 for i in t],d=d,gap_spec=float(lam[1]-lam[2]),
                                    minimum_entry=float(s.min()),row_error=float(np.max(np.abs(s.sum(axis=1)-1))),
                                    min_eigenvalue=float(lam[-1]),**rd))
            endpoint_details.append(cur)
        proper_diff=0.;top_lam_diff=0.;singlespec_diff=0.
        for size in range(1,m):
            for t in itertools.combinations(range(m),size):
                a=np.mean([systems[0][0][i] for i in t],axis=0)
                b=np.mean([systems[1][0][i] for i in t],axis=0)
                la,pa,xa=state(a);lb,pb,xb=state(b)
                proper_diff=max(proper_diff,float(np.linalg.norm(pa-pb)))
                top_lam_diff=max(top_lam_diff,float(np.max(np.abs(la[:2]-lb[:2]))))
                if size==1:singlespec_diff=max(singlespec_diff,float(np.max(np.abs(la-lb))))
        assert proper_diff<1e-9 and top_lam_diff<1e-12 and singlespec_diff<1e-12
        beta=systems[0][1]['beta']
        dstar=(m*ALPHA*tau(C0,m)/beta-1)/(m-1)
        rows.append(dict(m=m,n=systems[0][1]['n'],dstar=dstar,proper_coalitions=2**m-2,
                         total_readouts=2*(2**m-1),max_proper_projector_error=proper_diff,
                         max_proper_top_eigenvalue_error=top_lam_diff,max_singleton_spectrum_error=singlespec_diff,
                         full_at_c=endpoint_details[0][-1]['decision'],full_at_1=endpoint_details[1][-1]['decision'],
                         min_all_hard_gap=min(r['gap'] for cur in endpoint_details for r in cur),
                         full_at_1_spec_gap=endpoint_details[1][-1]['gap_spec'],
                         formula_gap=1/(128*m*(m-1))))
        full.append(dict(m=m,readouts=endpoint_details))
    return rows,full

def input_parameter_scan() -> dict:
    # Prediction sees only c, d, alpha, beta, w; full matrices are used later for validation.
    m=3; ss,meta=family(m,C0);w=np.ones(m)/m
    dstar=(m*ALPHA*tau(C0,m)/meta['beta']-1)/(m-1)
    ds=np.linspace(C0,1,401)
    pred=[]
    for d in ds:
        margin=ALPHA*gain(C0,w)-meta['beta']*gain(float(d),w)
        pred.append('A' if margin>TOL else 'B' if margin<-TOL else 'tie')
    rows=[];errors=0
    for d,want in zip(ds,pred):
        assert want!='tie'
        mats,info=family(m,float(d));lam,p,x=state(np.mean(mats,axis=0));rd=exhaustive(x,info['f'],info['g'])
        errors+=rd['decision']!=want
        rows.append(dict(d=float(d),prediction=want,observed=rd['decision'],gap_spec=float(lam[1]-lam[2]),gap_hard=rd['gap']))
    mats,info=family(m,dstar)
    vals=np.linalg.eigvalsh(np.mean(mats,axis=0))[::-1]
    tie_gap=float(vals[1]-vals[2]);assert abs(tie_gap)<1e-12 and errors==0
    return dict(grid_points=len(ds),grid_step=float(ds[1]-ds[0]),dstar=dstar,
                predicted_A=pred.count('A'),predicted_B=pred.count('B'),errors=int(errors),
                minimum_nonboundary_spectral_gap=min(r['gap_spec'] for r in rows),
                minimum_hard_gap=min(r['gap_hard'] for r in rows),separately_checked_tie_gap=tie_gap,rows=rows)

def face_scan(seed=20261012) -> dict:
    rng=np.random.default_rng(seed);err=0.;rad=0.;checks=0
    for m in [2,3,4,8,16]:
        ss0,meta=family(m,C0)
        for _ in range(40):
            s=int(rng.integers(1,m));active=rng.choice(m,s,replace=False)
            w=np.zeros(m);w[active]=rng.dirichlet(np.ones(s))
            d=float(rng.uniform(C0,1));ssd,_=family(m,d)
            la,pa,xa=state(sum(wi*si for wi,si in zip(w,ss0)))
            lb,pb,xb=state(sum(wi*si for wi,si in zip(w,ssd)))
            err=max(err,float(np.linalg.norm(pa-pb)))
            mc=sum(w[i]*np.outer(meta['aa'][:,i],meta['aa'][:,i]) for i in active)
            vv=np.linalg.eigh(mc)[1][:,-1]
            if vv@meta['f']<0:vv=-vv
            x=np.column_stack([meta['e'],vv]);x/=np.linalg.norm(x,axis=1,keepdims=True)
            x0=np.column_stack([np.ones(meta['n']),np.sign(meta['f'])])/np.sqrt(2)
            rad=max(rad,float(np.max(np.linalg.norm(x-x0,axis=1))))
            checks+=1
    upper=1-np.sqrt(C0)+np.sqrt(1-C0)
    assert err<1e-8 and rad<=upper+1e-10
    return dict(seed=seed,checks=checks,max_projector_error=err,max_observed_row_radius=rad,
                certified_row_radius=float(upper),certified_hard_gap=float(1-2*np.sqrt(2)*upper))

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'results'/'verification_core.json')
    args=p.parse_args()
    rows,details=endpoints()
    out=dict(status='Double precision, exhaustive small-instance two-means readout; analytic proofs are in the manuscript.',
             original=original(),new_endpoints=rows,new_endpoint_details=details,
             input_parameter_scan=input_parameter_scan(),random_face_checks=face_scan())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in out.items() if k in ['status','new_endpoints','random_face_checks']},ensure_ascii=False,indent=2))
    print('d-scan:',{k:v for k,v in out['input_parameter_scan'].items() if k!='rows'})
    print('Output:',args.output)
if __name__=='__main__':main()

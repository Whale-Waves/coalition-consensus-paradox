#!/usr/bin/env python3
"""Exhaustive k=2 readouts on a fixed, label-free random subset search.
Fixed budget 20000 sets, n=8, seed 20261013; no stopping on the first witness.
All feature preprocessing is frozen using the first 300 source images.
"""
import json,itertools,time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
OUT=Path(__file__).resolve().parents[1]/'results'

def partition_bank(n):
    masks=np.arange(1,2**(n-1),dtype=np.int64)
    bits=((masks[:,None]>>np.arange(n-1))&1).astype(float)
    C=np.column_stack([np.zeros(len(bits)),bits]);J=1-C
    Q=C[:,:,None]*C[:,None,:]/C.sum(1)[:,None,None]+J[:,:,None]*J[:,None,:]/J.sum(1)[:,None,None]
    return C.astype(np.int16),Q

def solve(s,Q):
    val,U=eigh(s,subset_by_index=[len(s)-3,len(s)-1],driver='evr')
    x=U[:,-2:];x=x/np.linalg.norm(x,axis=1,keepdims=True)
    score=np.einsum('pij,ij->p',Q,x@x.T)
    ix=np.argsort(-score);return int(ix[0]),float(score[ix[0]]-score[ix[1]]),float(val[1]-val[0]),x,score

def main():
    z=np.load(OUT/'digits_audit_arrays.npz'); ops=[z[f'operator_{i}'] for i in range(1,4)]
    labels,Q=partition_bank(8); rng=np.random.default_rng(20261013); samples=np.stack([np.sort(rng.choice(300,8,replace=False)) for _ in range(20000)])
    rows=[];witness=[];coal=[(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]
    for it,idx in enumerate(samples):
        ss=[a[np.ix_(idx,idx)].copy() for a in ops];ss=[a/np.trace(a) for a in ss]
        rec={'trial':it,'indices':idx.tolist(),'singleton_agreement':False,'proper_agreement':False,'reversal':False}
        solved=[]
        for t in coal:
            a,gap,egap,x,score=solve(np.mean([ss[i] for i in t],axis=0),Q)
            solved.append({'coalition':[i+1 for i in t],'partition':a,'gap':gap,'eigengap':egap})
            if gap<1e-8 or egap<1e-10:break
            if len(solved)<=3 and a!=solved[0]['partition']:break
            if len(solved)==3:rec['singleton_agreement']=True
            if 3<len(solved)<=6 and a!=solved[0]['partition']:break
            if len(solved)==6:rec['proper_agreement']=True
            if len(solved)==7 and a!=solved[0]['partition']:
                rec['reversal']=True
                witness.append({'trial':it,'indices':idx.tolist(),'readouts':solved,'A':labels[solved[0]['partition']].tolist(),'B':labels[a].tolist()})
        rec['checked']=solved;rows.append(rec)
        if (it+1)%1000==0:print(it+1,'single',sum(x['singleton_agreement'] for x in rows),'proper',sum(x['proper_agreement'] for x in rows),'rev',len(witness),flush=True)
    result={'seed':20261013,'budget':20000,'n':8,'source':'first 300 digits images, same global feature preprocessing','unique_sets':len(set(map(tuple,samples))),
            'singleton_agreements':sum(r['singleton_agreement'] for r in rows),'proper_agreements':sum(r['proper_agreement'] for r in rows),'reversals':len(witness),'witnesses':witness,'trials':rows}
    (OUT/'exact_digits_search.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print('DONE',{k:v for k,v in result.items() if k not in ['trials','witnesses']},flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()

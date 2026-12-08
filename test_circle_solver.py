"""Independent tests of the circle solver: exhaustive labels, invariances,
degenerate examples, and the full 300-image k=2 tasks."""
from pathlib import Path
import json,time
import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
from circle_two_means import solve_embedding,solve_operator,canonical
from search_exact_digits import partition_bank,solve
from search_larger_tasks import features,sources
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/v12'

def main():
    rng=np.random.default_rng(12120001);maxerr=0.;num=0;different_gap=0;invariant=0
    for n in [3,4,5,6,8,10,12]:
        labs,Q=partition_bank(n)
        for j in range(100):
            a=rng.uniform(-np.pi,np.pi,n);X=np.column_stack([np.cos(a),np.sin(a)])
            o=solve_embedding(X);scores=np.einsum('pij,ij->p',Q,X@X.T);order=np.argsort(-scores)
            maxerr=max(maxerr,abs(o['score']-scores[order[0]]));assert abs(o['score']-scores[order[0]])<1e-10
            if scores[order[0]]-scores[order[1]]>1e-8:assert np.array_equal(labs[order[0]],o['labels'])
            if abs(o['arc_gap']-(scores[order[0]]-scores[order[1]]))>1e-8:different_gap+=1
            phi=rng.uniform(-3,3);R=np.array([[np.cos(phi),np.sin(phi)],[-np.sin(phi),np.cos(phi)]]);p=rng.permutation(n)
            q=solve_embedding(X[p]@R);inv=np.argsort(p)
            if scores[order[0]]-scores[order[1]]>1e-8:assert np.array_equal(canonical(q['labels'][inv]),o['labels'])
            num+=1;invariant+=1
    deg=[]
    for X in [np.array([[1,0],[1,0],[-1,0],[-1,0.]]),np.array([[1,0],[0,1],[-1,0],[0,-1.]]),np.ones((4,2))/np.sqrt(2)]:
        o=solve_embedding(X);labs,Q=partition_bank(len(X));best=np.einsum('pij,ij->p',Q,X@X.T).max()
        assert abs(best-o['score'])<1e-10
        assert 0<o['labels'].sum()<len(X)
        deg.append(dict(n=len(X),score=o['score'],arc_gap=o['arc_gap'] if np.isfinite(o['arc_gap']) else None))
    # Every one of the 512 recorded systems, all seven coalitions.
    z=np.load(ROOT/'results/data/common_target_sources.npz');_,Q=partition_bank(8);source_tests=0
    for ss in z['systems']:
        for c in [(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]:
            S=ss[list(c)].mean(0);o=solve_operator(S);a,g,e,XX,scores=solve(S,Q);labs,_=partition_bank(8)
            assert np.array_equal(o['labels'],labs[a]);source_tests+=1
    large=[]
    for proto in ['L','overlap']:
        im=np.load(ROOT/'results/digits_audit_arrays.npz')['images'];fs=features(im) if proto=='L' else [im[:,:,j:j+6].reshape(300,-1) for j in range(3)]
        ss=sources(fs,np.arange(300));rec=[];t0=time.perf_counter()
        for c in [(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]:
            o=solve_operator(ss[list(c)].mean(0));rec.append(dict(coalition=list(c),labels=o['labels'].tolist(),score=o['score'],arc_gap=o['arc_gap'],eigengap=o['eigengap'],arc_count=o['arc_count']))
        large.append(dict(protocol=proto,n=300,k=2,seconds=time.perf_counter()-t0,readouts=rec,singleton_agreement=all(rec[j]['labels']==rec[0]['labels'] for j in [1,2])))
    result=dict(random_circle_tests=num,rotation_permutation_tests=invariant,degenerate_tests=deg,source_states=source_tests,max_score_error=maxerr,
                arc_gap_different_from_full_runnerup=different_gap,full300=large)
    (OUT/'circle_solver_checks.json').write_text(json.dumps(result,indent=2,allow_nan=False));print({k:v for k,v in result.items() if k!='full300'},flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()

"""Global Euclidean two-means on a unit-circle embedding.
Enumerates each pair of circular gaps once (not all binary label vectors).
The returned arc_gap is NOT the gap to all nonoptimal binary partitions.
"""
from functools import lru_cache
import numpy as np
from scipy.linalg import eigh

@lru_cache(None)
def cut_pairs(n):
    return np.triu_indices(n,1)

def canonical(labels):
    labels=np.asarray(labels,dtype=np.int8)
    return labels if labels[0]==0 else 1-labels

def solve_embedding(X):
    X=np.asarray(X,dtype=np.float64); n=len(X)
    if X.shape!=(n,2) or n<2 or not np.isfinite(X).all():raise ValueError('finite n x 2 data required')
    norms=np.linalg.norm(X,axis=1)
    if np.max(abs(norms-1))>1e-10:raise ValueError('requires unit-circle points')
    angle=np.arctan2(X[:,1],X[:,0]); order=np.argsort(angle,kind='stable');Z=X[order]
    a,b=cut_pairs(n);P=np.vstack([np.zeros(2),np.cumsum(Z,axis=0)]);tot=P[-1]
    s=P[b]-P[a];m=b-a
    values=np.sum(s*s,axis=1)/m+np.sum((tot-s)**2,axis=1)/(n-m)
    # Distinct coincident rays are never split by a globally optimal partition.
    # Generic test instances have distinct angles; filter exact duplicates.
    same=np.all(Z==np.roll(Z,1,axis=0),axis=1)
    legal=~same[a]&~same[b]; values=np.where(legal,values,-np.inf)
    if not legal.any():
        # All observations coincide. Any nonempty bipartition is optimal.
        labels=np.zeros(n,dtype=np.int8);labels[-1]=1
        return dict(labels=labels,score=float(n),arc_gap=0.,order=order,cuts=None,arc_count=0)
    j=int(np.argmax(values));v1=float(values[j]);other=values.copy();other[j]=-np.inf;v2=float(other.max())
    lab=np.zeros(n,dtype=np.int8);lab[order[a[j]:b[j]]]=1;lab=canonical(lab)
    return dict(labels=lab,score=v1,arc_gap=v1-v2,order=order,cuts=[int(a[j]),int(b[j])],arc_count=int(legal.sum()))

def solve_operator(S):
    n=len(S); vals,U=eigh(S,subset_by_index=[n-3,n-1],driver='evr',check_finite=False)
    U=U[:,-2:];nn=np.linalg.norm(U,axis=1)
    if nn.min()<=1e-14:raise ArithmeticError('zero embedding row')
    X=U/nn[:,None];o=solve_embedding(X)
    o['eigengap']=float(vals[1]-vals[0]);o['embedding']=X;o['row_min']=float(nn.min());return o

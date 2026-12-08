#!/usr/bin/env python3
"""Integer outward-rounded validation from pixel integers, no fixed float buffer.
Every interval endpoint is an integer / 10**40. Floats only propose basis vectors;
interval Gram-Schmidt defines exact orthonormal frames. Rotated Gershgorin bounds
and residual separation validate them, without trusting an eigensolver's error.
"""
from pathlib import Path
import json,itertools,time,math
import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
from verify_witness_intervals import Interval as I,SCALE,ZERO,ONE,decimal
from search_exact_digits import partition_bank
ROOT=Path(__file__).resolve().parents[1]

def rat(n,d=1):return I.rational(int(n),int(d))
def exact_float(x):
    a,b=float(x).as_integer_ratio();return rat(a,b)
def point(x):return I(x,x)
def neg(x):return I(-x.hi,-x.lo)
def midpoint(x):return (x.lo+x.hi)/(2*SCALE)
def lo(x):return x.lo/SCALE
def hi(x):return x.hi/SCALE

def mat(a):return [[exact_float(x) for x in row] for row in np.asarray(a)]
def zeros(n,m):return [[ZERO for _ in range(m)] for _ in range(n)]
def eye(n):return [[ONE if i==j else ZERO for j in range(n)] for i in range(n)]
def trans(A):return [list(z) for z in zip(*A)]
def mm(A,B):
    BT=trans(B);return [[sum((x*y for x,y in zip(a,b)),ZERO) for b in BT] for a in A]
def add(A,B):return [[x+y for x,y in zip(a,b)] for a,b in zip(A,B)]
def sub(A,B):return [[x-y for x,y in zip(a,b)] for a,b in zip(A,B)]
def scale(A,c):return [[x*c for x in row] for row in A]
def mid(A):return np.array([[midpoint(x) for x in r] for r in A])
def columns(A,ix):return [[row[j] for j in ix] for row in A]
def dot(a,b):return sum((x*y for x,y in zip(a,b)),ZERO)
def norm(A):return sum((x.square() for row in A for x in row),ZERO).sqrt()
def absolute_upper(x):return max(abs(x.lo),abs(x.hi))

def qr(A):
    """Enclose exact modified Gram-Schmidt applied to a point matrix (or intervals)."""
    cols=[]
    for column in trans(A):
        v=column.copy()
        for q in cols:
            a=dot(q,v);v=[x-a*y for x,y in zip(v,q)]
        n=dot_square(v).sqrt()
        if n.lo<=0:raise ArithmeticError('Gram-Schmidt pivot not certified positive')
        cols.append([x/n for x in v])
    return trans(cols)
def dot_square(v):return sum((x.square() for x in v),ZERO)
def eigen_enclosures(A):
    """Symmetric matrix eigenvalue bounds using orthogonal rotation+Gershgorin.
    Ordered eigenvalue intervals use Weyl bound on offdiagonal spectral norm.
    """
    n=len(A)
    if n==0:return [],None
    am=mid(A);_,w=eigh((am+am.T)/2);V=qr(mat(w));B=mm(trans(V),mm(A,V));r=[]
    maxrad=0
    for i in range(n):maxrad=max(maxrad,sum(absolute_upper(B[i][j]) for j in range(n) if j!=i))
    # sorted diagonal values with interval monotonicity; Weyl in max row norm
    lower=sorted(B[i][i].lo for i in range(n));upper=sorted(B[i][i].hi for i in range(n))
    ints=[I(lower[i]-maxrad,upper[i]+maxrad) for i in range(n)]
    return ints,V

def spectral_sources(images):
    n=len(images);fs=[[],[],[]];keys=[[],[],[]]
    for im in images:
        im=np.asarray(im,dtype=np.int64)
        fs[0].append([rat(x) for x in im[:,:4].flatten()]);fs[1].append([rat(x) for x in im[:,4:].flatten()]);g=[];gkeys=[]
        keys[0].append(im[:,:4].flatten().tolist());keys[1].append(im[:,4:].flatten().tolist())
        for y in range(8):
            for x in range(8):
                gy=rat(im[1,x]-im[0,x]) if y==0 else rat(im[7,x]-im[6,x]) if y==7 else rat(im[y+1,x]-im[y-1,x],2)
                gx=rat(im[y,1]-im[y,0]) if x==0 else rat(im[y,7]-im[y,6]) if x==7 else rat(im[y,x+1]-im[y,x-1],2)
                g.append((gx.square()+gy.square()).sqrt())
                # An exact integer radicand key proves equality of gradient features.
                gy2=2*int(im[1,x]-im[0,x]) if y==0 else 2*int(im[7,x]-im[6,x]) if y==7 else int(im[y+1,x]-im[y-1,x])
                gx2=2*int(im[y,1]-im[y,0]) if x==0 else 2*int(im[y,7]-im[y,6]) if x==7 else int(im[y,x+1]-im[y,x-1])
                gkeys.append(gx2*gx2+gy2*gy2)
        fs[2].append(g);keys[2].append(gkeys)
    ss=[]
    for f,fkey in zip(fs,keys):
        S=zeros(n,n);p=0
        for col,key in zip(trans(f),trans(fkey)):
            if all(z==key[0] for z in key):continue
            m=sum(col,ZERO)/rat(n);z=[x-m for x in col];var=dot_square(z)/rat(n)
            if var.lo<=0:raise ArithmeticError('variance interval must exclude zero')
            p+=1
            for i in range(n):
                for j in range(n):S[i][j]=S[i][j]+z[i]*z[j]/var
        # The exact total trace before normalization is n times nonconstant columns.
        ss.append(scale(S,rat(1,n*p)))
    return ss

def normalized(U):
    return [[x/dot_square(row).sqrt() for x in row] for row in U]
def score(X,lab):
    result=ZERO
    for a in (0,1):
        ix=np.flatnonzero(lab==a);vec=[sum((X[i][j] for i in ix),ZERO) for j in range(len(X[0]))]
        result=result+dot_square(vec)/rat(len(ix))
    return result

def decision_check(U,q,labels,candidate=None):
    ell=min((dot_square(row).sqrt() for row in U),key=lambda x:x.lo)
    if q.hi>=ell.lo:return dict(validated=False,reason='row-norm bound',q_upper=hi(q),ell_lower=lo(ell))
    X=normalized(U);scores=[score(X,z) for z in labels]
    if candidate is None:candidate=max(range(len(scores)),key=lambda j:midpoint(scores[j]))
    h=rat(2)*q/point(ell.lo);h=point(h.hi);worst=None;raw=None
    for j,lab in enumerate(labels):
        if j==candidate:continue
        DX=[]
        for i in range(len(U)):
            ixA=np.flatnonzero(labels[candidate]==labels[candidate][i]);ixB=np.flatnonzero(lab==lab[i]);row=[]
            for d in range(len(U[0])):row.append(sum((X[k][d] for k in ixA),ZERO)/rat(len(ixA))-sum((X[k][d] for k in ixB),ZERO)/rat(len(ixB)))
            DX.append(row)
        bound=rat(2)*h*norm(DX)+h.square();margin=scores[candidate]-scores[j];rem=margin-bound
        worst=rem.lo if worst is None else min(worst,rem.lo);raw=margin.lo if raw is None else min(raw,margin.lo)
    return dict(validated=bool(worst>0),candidate=int(candidate),q_upper=decimal(q.hi),ell_lower=decimal(ell.lo),
                target_gap_lower=decimal(raw),verified_remainder_lower=decimal(worst),competitors=len(labels)-1)

def hi_int(x):return x.hi
def sum_matrices(ms):
    out=zeros(len(ms[0]),len(ms[0][0]))
    for m in ms:out=add(out,m)
    return out

def validate_full(S,labels,candidate=None):
    _,u=eigh(mid(S));V=qr(mat(np.column_stack([u[:,-2:],u[:,:-2]])))
    U=columns(V,[0,1]);C=columns(V,list(range(2,len(S))))
    Y=mm(S,U);H=mm(trans(U),Y);R=sub(Y,mm(U,H));a=eigen_enclosures(H)[0][0].lo;b=eigen_enclosures(mm(trans(C),mm(S,C)))[0][-1].hi
    g=a-b
    if g<=0:raise ArithmeticError('full decomposition gap not validated')
    q=point((rat(2).sqrt()*norm(R)/point(g)).hi)
    out=decision_check(U,q,labels,candidate);out['spectral_gap_lower']=decimal(g)
    return out


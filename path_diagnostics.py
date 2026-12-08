#!/usr/bin/env python3
"""Compute objective derivatives and roots on the three fixed real paths."""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits
from search_exact_digits import partition_bank,solve
from fixed_image_events import load_fixed_image_events
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/verification'
def derivative(S,D,Qa,Qb):
    v,u=eigh(S);U=u[:,-2:];P=U@U.T;PP=np.zeros_like(S)
    for i in range(6,8):
        for j in range(6):
            outer=np.outer(u[:,j],u[:,i]);PP+=(u[:,j]@D@u[:,i])/(v[i]-v[j])*(outer+outer.T)
    l=np.sqrt(np.diag(P));K=P/l[:,None]/l[None,:];rates=np.diag(PP)/np.diag(P)
    d1=PP/l[:,None]/l[None,:];d2=-(rates[:,None]*K+K*rates[None,:])/2;Dq=Qa-Qb
    return dict(margin=float(np.sum(K*Dq)),gap=float(v[-2]-v[-3]),slope=float(np.sum((d1+d2)*Dq)),
                projector_part=float(np.sum(d1*Dq)),normalization_part=float(np.sum(d2*Dq)),p_norm=float(np.linalg.norm(PP,'fro')))


def main():
    parts,Q=partition_bank(8);index_of={tuple(row):i for i,row in enumerate(parts.tolist())}
    wits=load_fixed_image_events();cases=[];OUT.mkdir(parents=True,exist_ok=True)
    for ww in wits:
        im=np.asarray(ww['images'],dtype=float);gy,gx=np.gradient(im,axis=(1,2))
        fs=[im[:,:,:4].reshape(8,-1),im[:,:,4:].reshape(8,-1),np.hypot(gx,gy).reshape(8,-1)];ss=[]
        for f in fs:
            z=f-f.mean(0);sd=np.sqrt(np.mean(z*z,axis=0));valid=sd>0;z=z[:,valid]/sd[valid];S=z@z.T;ss.append(S/np.trace(S))
        A=index_of[tuple(ww['A'])];B=index_of[tuple(ww['B'])];S0=(ss[0]+ss[1])/2;D=ss[2]-S0
        grid=np.linspace(0,1/3,161);states=[]
        for t in grid:
            x=derivative(S0+t*D,D,Q[A],Q[B]);best,g,_,_,_=solve(S0+t*D,Q)
            x.update(t=float(t),best=best,objective_gap=g);states.append(x)
        roots=[]
        for x,y in zip(states[:-1],states[1:]):
            if x['margin']*y['margin']<0:
                rt=brentq(lambda t:derivative(S0+t*D,D,Q[A],Q[B])['margin'],x['t'],y['t'],xtol=1e-14)
                d=derivative(S0+rt*D,D,Q[A],Q[B]);
                dh=1e-6;finite=(derivative(S0+(rt+dh)*D,D,Q[A],Q[B])['margin']-derivative(S0+(rt-dh)*D,D,Q[A],Q[B])['margin'])/(2*dh)
                d.update(t=rt,finite_difference_slope=finite,absolute_slope_difference=abs(finite-d['slope']));roots.append(d)
        cases.append(dict(trial=ww['trial'],A=A,B=B,min_grid_gap=min(x['gap'] for x in states),D_norm2=float(np.linalg.norm(D,2)),D_normF=float(np.linalg.norm(D,'fro')),
                          lipschitz_grid_lower_numerical=min(x['gap'] for x in states)-np.linalg.norm(D,2)/480,roots=roots,states=states))
    (OUT/'smooth_mechanism.json').write_text(json.dumps(cases,indent=2))
    print(json.dumps([{k:v for k,v in x.items() if k!='states'} for x in cases],indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()

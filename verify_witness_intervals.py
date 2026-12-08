#!/usr/bin/env python3
"""Rational outward-rounded check of the eight-point coalition-reversal witness.

Uses closed-form eigenvectors, not a floating-point eigensolver. All arithmetic
bounds are integers scaled by 10**40. Every nontrivial unlabeled two-partition
is checked. The program verifies the unique global readout of all seven coalitions.
Python standard library only.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import isqrt
from pathlib import Path
import argparse
import itertools
import json

SCALE = 10**40

def ceildiv(a: int, b: int) -> int:
    return -((-a)//b)

@dataclass(frozen=True)
class Interval:
    lo: int
    hi: int
    def __post_init__(self):
        if self.lo > self.hi:
            raise ValueError('Reversed interval')
    @staticmethod
    def rational(n: int, d: int = 1) -> 'Interval':
        if d <= 0:
            raise ValueError('Positive denominator required')
        return Interval(n*SCALE//d, ceildiv(n*SCALE,d))
    def __add__(self, other: 'Interval') -> 'Interval':
        return Interval(self.lo+other.lo,self.hi+other.hi)
    def __sub__(self, other: 'Interval') -> 'Interval':
        return Interval(self.lo-other.hi,self.hi-other.lo)
    def __mul__(self, other: 'Interval') -> 'Interval':
        p=[self.lo*other.lo,self.lo*other.hi,self.hi*other.lo,self.hi*other.hi]
        return Interval(min(p)//SCALE,ceildiv(max(p),SCALE))
    def __truediv__(self, other: 'Interval') -> 'Interval':
        if other.lo <= 0 <= other.hi:
            raise ZeroDivisionError('Interval contains zero')
        # Each endpoint quotient is rounded outward using integer division.
        # min(floor(q_i)) = floor(min(q_i)), likewise max(ceil(q_i)).
        quot=[(a*SCALE,b) for a in (self.lo,self.hi) for b in (other.lo,other.hi)]
        return Interval(min(a//b for a,b in quot),max(-((-a)//b) for a,b in quot))
    def square(self) -> 'Interval':
        lo=0 if self.lo <= 0 <= self.hi else min(self.lo*self.lo,self.hi*self.hi)
        hi=max(self.lo*self.lo,self.hi*self.hi)
        return Interval(lo//SCALE,ceildiv(hi,SCALE))
    def sqrt(self) -> 'Interval':
        if self.lo < 0:
            raise ValueError('Nonnegative interval required')
        a=isqrt(self.lo*SCALE); b=isqrt(self.hi*SCALE)
        if b*b < self.hi*SCALE:
            b+=1
        return Interval(a,b)
    def serialized(self) -> dict:
        return {'lower':decimal(self.lo),'upper':decimal(self.hi)}

def decimal(a: int) -> str:
    sign='-' if a<0 else ''; a=abs(a)
    return f'{sign}{a//SCALE}.{a%SCALE:040d}'

ZERO=Interval.rational(0); ONE=Interval.rational(1)
F=[1,1,1,1,-1,-1,-1,-1]
G=[1,1,-1,-1,1,1,-1,-1]
H=[[1,-1,1,-1,1,-1,1,-1],
   [1,-1,-1,1,1,-1,-1,1],
   [1,-1,1,-1,-1,1,-1,1]]

def rows_for(t: tuple[int,...]) -> list[tuple[Interval,Interval]]:
    sc=Interval.rational(2,3).sqrt(); sh=Interval.rational(1,3).sqrt()
    pair_denom=Interval.rational(10,3).sqrt()
    rows=[]
    for j in range(8):
        if len(t)==3:
            y=Interval.rational(G[j])
        else:
            vals=[sc*Interval.rational(F[j])+sh*Interval.rational(H[i][j]) for i in t]
            y=sum(vals,ZERO)
            if len(t)==2:
                y=y/pair_denom
        denom=(ONE+y.square()).sqrt()
        rows.append((ONE/denom,y/denom))
    return rows

def score(rows: list[tuple[Interval,Interval]], mask: int) -> Interval:
    label=[0]+[(mask>>j)&1 for j in range(7)]
    out=ZERO
    for c in (0,1):
        indices=[j for j in range(8) if label[j]==c]
        if not indices:
            raise ValueError('Empty cluster')
        sums=[sum((rows[j][d] for j in indices),ZERO) for d in (0,1)]
        out=out+(sums[0].square()+sums[1].square())/Interval.rational(len(indices))
    return out

def mask_for(signs: list[int]) -> int:
    return sum((int(signs[j]<0)<< (j-1)) for j in range(1,8))

def verify() -> dict:
    checks=[]
    for size in (1,2,3):
        for t in itertools.combinations(range(3),size):
            rows=rows_for(t)
            target=mask_for(G if size==3 else F)
            target_score=score(rows,target)
            gaps=[target_score-score(rows,b) for b in range(1,128) if b!=target]
            gap=Interval(min(g.lo for g in gaps),min(g.hi for g in gaps))
            if gap.lo<=0:
                raise AssertionError(f'Nonpositive gap for {t}')
            # Rational lower thresholds correspond to the manuscript's existing table.
            threshold=Interval.rational(15999,10000) if size==3 else (
                Interval.rational(3227,10000) if size==1 else Interval.rational(4002,10000))
            if gap.lo<=threshold.hi:
                raise AssertionError('Reported lower threshold not certified')
            checks.append({'coalition':[i+1 for i in t],
                'unique_readout':'B' if size==3 else 'A',
                'partitions':127,'strict_competitor_comparisons':126,
                'minimum_gap_enclosure':gap.serialized(),
                'certified_above':threshold.serialized(),
                'max_comparison_interval_width':decimal(max(g.hi-g.lo for g in gaps))})
    return {'arithmetic':'integer-scaled outward-rounded intervals; square roots via integer isqrt',
            'scale':str(SCALE),'proof_input':'analytic singleton, pair and grand-coalition leading eigenvectors of the original eight-point witness',
            'coalitions_checked':7,'partitions_per_coalition':127,
            'strict_comparisons':882,'all_existing_hard_readouts_certified':True,'checks':checks}

def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'results/witness_intervals.json')
    args=parser.parse_args()
    result=verify()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    for item in result['checks']:
        print(item['coalition'],item['unique_readout'],item['minimum_gap_enclosure'])
    print('All 882 strict comparisons certified; wrote',args.output)

if __name__=='__main__':
    main()

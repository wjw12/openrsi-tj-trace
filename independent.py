"""Recompute the controls with the explicitly reduced GPU kernel."""
import numpy as np
from certified import gpu
from kernel import poly
from sector import blocks,spin
from run import bound
from parent import parents
import scipy.sparse as sp
import math,json
from pathlib import Path

def block(A,r):
    n=A.shape[0]
    B=A*(4./(4+r))+sp.eye(n,format='csr')*((8.-2*r)/(4.+r))
    B.sort_indices()
    return gpu(B,poly(r))*math.exp(5*r)

def check(n,j):
    z=[[],[],[]]; w=[[],[],[]]
    for d in range(n//2):
        r=bound(*spin(n,d)[:2],j)
        for k,wt,E,H,G in blocks(n,d):
            for m,T in enumerate((H,G)):
                a=wt*block(E*j+T,r)
                z[m].append(a)
                w[m].append(a*((n-1)/2-d)**2)
    for d in range(1+n//2):
        for k,wt,E,raw in parents(n,d,True):
            r=math.ceil(1.e4*raw*j+1.)/1.e4
            a=wt*block(E*j,r)
            z[2].append(a)
            w[2].append(a*(n/2-d)**2)
    c=[math.fsum(a)/math.fsum(b) for a,b in zip(w,z)]
    return [v-c[2] for v in c[:2]]

def main():
    out={}
    for n in (8,10,16):
        tab=out[str(n)]={'Delta':{},'Delta_mod':{}}
        for j in (.4,.5):
            got=check(n,j)
            print(n,j,*got)
            for name,v in zip(('Delta','Delta_mod'),got):
                tab[name][str(j)]=v
    Path('data/baselines.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()

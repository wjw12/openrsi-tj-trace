"""Independent small-sector cross-checks on both signs, using direct scalar graph loops.

Use a one-hole real-space Fock basis with the untransformed fermionic signs.
"""
import numpy as np, itertools as it, math,json
from scipy.linalg import eigvalsh
from sector import torus
from report import read

def direct(N,d,mod):
    bonds=torus(N)[1]
    vec=[(h,down) for h in range(N) for down in it.combinations([i for i in range(N) if i!=h],d)]
    idx={v:i for i,v in enumerate(vec)}
    T=np.zeros((len(vec),len(vec)))
    E=np.zeros_like(T)
    for row,(h,s) in enumerate(vec):
        for i,j in bonds:
            if h==i or h==j:
                k=int(j if h==i else i)
                eta=-1 if mod and k in s else 1
                spins=tuple(sorted(h if t==k else t for t in s))
                T[row,idx[k,spins]]-=eta*(-1)**(abs(h-k)-1)
            elif (i in s)!=(j in s):
                spins=tuple(sorted(set(s)^set((i,j))))
                E[row,idx[h,spins]]+=.5
                E[row,row]-=.5
    assert np.array_equal(E,E.T) and np.array_equal(T,T.T)
    return T,E

def main():
    for n in (8,10):
        worst=0.
        for mod in (0,1):
            for d in range(n//2):
                T,E=direct(n,d,mod)
                for r in read(n,''):
                    if r['mod']!=mod: continue
                    J=r['J']
                    levels=eigvalsh(T+J*E)
                    ref=np.exp(-5*levels).sum()
                    z=math.fsum(w*math.exp(5*R)*part for dd,i,j,w,sz,q,R,p,part in r['data'] if d==dd)
                    worst=max(worst,abs(z/ref-1))
        print(n,'max relative one-hole sector discrepancy (full Fock basis vs GPU)',worst)
        assert worst<1e-10

if __name__=='__main__': main()

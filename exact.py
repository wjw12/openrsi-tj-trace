"""Exact integer blocks of the 18-site one-hole and parent problems."""
import numpy as np
import scipy.sparse as sp
from sector import spin,torus,permute
from functools import lru_cache
from math import comb
N=18
scale=100000
radius=1024
COS=np.array([2,1,-1,-2,-1,1],np.int64)
SIN=np.array([0,1,1,0,-1,-1],np.int64)

def project(U,p,E,C=None,S=None):
    """U is an integer matrix, columns normalized by sqrt(norms) and phased by i^p."""
    norms=np.asarray(U.power(2).sum(axis=0)).ravel()
    assert norms.min()>0 and norms.max()<=72
    assert not (U.T@U-sp.diags(norms,dtype=np.int64)).nnz
    def rot(B,imag):
        a=(U.T@(B@U)).tocoo()
        if imag:
            a.data*=p[a.row]-p[a.col]
        else: a.data*=p[a.row]==p[a.col]
        a.eliminate_zeros()
        return a.tocsr()
    F=rot(E,False)
    T=rot(C,False)+rot(S,True) if C is not None else sp.csr_matrix(F.shape,dtype=np.int64)
    assert F.dtype==T.dtype==np.int64 and (F-F.T).nnz==(T-T.T).nnz==0
    return norms,p,F,T

def split(I,R,real):
    x=np.arange(len(I))
    ix=(x<=I)&(x<=R)&(x<=I[R])
    for r in (1,-1):
        group=[]; sig=[]
        for s in (1,-1):
            u=x[ix&((s==1)|(x!=I))&((r==1)|(x!=R))&((r*s==1)|(I!=R))]
            if len(u)==0: continue
            v=np.stack((u,I[u],R[u],I[R[u]]),axis=1).ravel()
            U=sp.csr_matrix((np.tile([1,s,r,r*s],len(u)),(v,np.repeat(np.arange(len(u)),4))),shape=(len(I),len(u)),dtype=np.int64)
            parity=np.full(len(u),int(s==-1),np.int64)
            if real: yield U,parity
            else: group.append(U); sig.append(parity)
        if group: yield sp.hstack(group,format='csr'),np.concatenate(sig)

def hole(d,mod):
    E,P,I,stars=spin(N,d)
    E=(E*2).astype(np.int64)
    n=E.shape[0]; rows=np.arange(n)
    down=[s.astype(np.int64) if mod else np.ones(n,np.int64) for j,s in P]
    def hop(weights):
        return sum(sp.csr_matrix((w*s,(rows,j)),shape=(n,n)) for w,s,(j,_) in zip(weights,down,P))
    A=2*sum(sp.csr_matrix((np.ones(n,np.int64),(rows,j)),shape=(n,n)) for j,_ in P)
    blocks=[]
    for k,_,w,R in stars:
        assert R is not None and k[0]%3==k[1]%3==0
        terms=np.array([k[0],-k[0],k[1],-k[1]])//3
        C=hop(COS[terms%6]); S=hop(SIN[terms%6])
        assert (C-C.T).nnz==(S+S.T).nnz==0
        for U,p in split(I,R,not np.any(SIN[terms%6])):
            blocks.append((k,w,*project(U,p,E,C,S)))
    assert sum(w*len(m) for k,w,m,p,F,T in blocks)==n*N
    return abs(E),A,blocks

def parent(d):
    reps,_,_,tr,_,stars=torus(N)
    E,bits,lookup=spin(N,d,h=0)
    E=(E*2).astype(np.int64)
    n=len(bits)
    maps=np.stack([lookup[permute(bits,m)] for m in tr])
    members=maps[:,maps.min(axis=0)==np.arange(n)]
    rows,ii=np.unique(members.ravel(),return_index=True)
    slot=ii%members.shape[1]
    loc=ii//members.shape[1]
    assert len(rows)==n
    blocks=[]
    for k,_,w,_ in stars:
        a=(np.array(reps)@k)%N
        assert not np.any(a%3)
        a//=3
        valid=~np.any((a[:,None]!=0)&(members==members[0]),axis=0)
        m=valid.sum()
        if m==0:continue
        keep=valid[slot]
        idx=np.cumsum(valid)[slot[keep]]-1
        def part(tab):
            U=sp.csr_matrix((tab[a[loc[keep]]],(rows[keep],idx)),shape=(n,m))
            U.eliminate_zeros()
            return U
        U=part(COS)
        if np.any(SIN[a]):
            assert w%2==0
            w//=2
            U=sp.hstack([U,part(SIN)],format='csr')
        blocks.append((k,w,*project(U,np.zeros(U.shape[1],np.int64),E)))
    assert sum(w*len(m) for k,w,m,p,F,T in blocks)==n
    return abs(E),sp.csr_matrix(E.shape,dtype=np.int64),blocks

def certify(E,A,j):
    D=E*j+A*scale
    assert D.dtype==np.int64
    assert D.min()>=0 and D.sum(axis=1).max()<=8000000
    # Float iteration proposes the vector. Only the integer comparison is used.
    x=np.ones(E.shape[0])
    if D.nnz:
        B=D.astype(np.float64)
        for _ in range(180):
            y=B@x
            x=y/y.max()
    x=np.maximum(1,(x*2**29).astype(np.int64))
    assert x.min()>0 and x.max()<=2**29
    lhs=(D@x)*radius
    scale_x=(2*scale)*x
    R=int(((lhs+scale_x-1)//scale_x).max())+1
    assert 0<R<25*radius and np.all(lhs<=R*scale_x)
    return R

@lru_cache(None)
def factors():
    # All roots used in entry construction. Validate by enclosing by squaring.
    from fractions import Fraction
    roots=np.zeros((2,72**2+1))
    for b in (0,1):
        for m in range(1,72**2+1):
            val=np.sqrt((1+2*b)/m)
            v=Fraction.from_float(float(val))
            t=Fraction(1+2*b,m)
            assert v>0 and (v*(1-Fraction(1,2**51)))**2<=t<=(v*(1+Fraction(1,2**51)))**2
            roots[b,m]=val
    return roots

def form(j,R,norms,p,F,T):
    a=(F*j+T*scale).tocoo()
    m=norms[a.row]*norms[a.col]
    b=p[a.row]!=p[a.col]
    div=(4*radius+R)
    numer=(2*radius)*a.data
    assert np.max(abs(numer),initial=0)<2**53
    x=(numer.astype(np.float64)/(scale*div))*factors()[b.astype(np.int64),m]
    diag=(8*radius-2*R)/div
    B=sp.csr_matrix((x,(a.row,a.col)),shape=F.shape)+sp.eye(F.shape[0],format='csr')*diag
    B.sort_indices()
    assert B.dtype==np.float64 and B.indices.dtype==B.indptr.dtype==np.int32
    return B

if __name__=='__main__':
    from scipy.sparse import eye
    for mod in [1,0,-1]:
        for d in range(9+(mod==-1)):
            E,A,blocks=parent(d) if mod==-1 else hole(d,mod)
            R=certify(E,A,50000)
            mat=[form(50000,R,*bb) for k,w,*bb in blocks]
            print(mod,d,R/1024,max(B.shape[0] for B in mat))

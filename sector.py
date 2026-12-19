"""Translation and reflection blocks of the one-hole t-J spin trace."""
import itertools as it, math
import numpy as np
import scipy.sparse as sp

def torus(N):
    a,b={8:(2,2),10:(3,1),16:(4,0),18:(3,3),20:(4,2)}[N]
    def p(x,y): return (a*x+b*y)%N,(-b*x+a*y)%N
    reps={}
    for x,y in it.product(range(N), repeat=2): reps.setdefault(p(x,y),(x,y))
    inds={s:i for i,s in enumerate(reps)}
    def idx(x,y): return inds[p(x,y)]
    def perm(f): return np.array([idx(*f(x,y)) for x,y in reps.values()])
    trans=[perm(lambda x,y:(x+i,y+j)) for i,j in reps.values()]
    bonds=[(i,t[i]) for t in [trans[idx(1,0)],trans[idx(0,1)]] for i in range(N)]
    dirs=[(1,0),(-1,0),(0,1),(0,-1)]
    hops=[]
    for x,y in dirs:
        m=trans[idx(-x,-y)].copy()
        i=idx(x,y)
        m[i],m[0]=m[0],m[i]
        hops.append((i,m))
    inv=perm(lambda x,y:(-x,-y))
    swap=perm(lambda x,y:(y,x)) if a==b or b==0 else None
    flip=perm(lambda x,y:(x,-y)) if swap is not None else None
    stars=[]
    ks={(x,y) for x,y in it.product(range(N),repeat=2) if not (a*x+b*y)%N and not (a*y-b*x)%N}
    while ks:
        x,y=min(ks)
        orbit={(x,y),(y,-x),(-x,-y),(-y,x)}
        R=None
        if swap is not None:
            orbit|={(i,-j) for i,j in orbit}
            if 2*y%N==0: R=flip
            elif 2*x%N==0: R=inv[flip]
            elif x==y: R=swap
            elif (x+y)%N==0: R=inv[swap]
        orbit={(i%N,j%N) for i,j in orbit}
        assert orbit<=ks
        ks-=orbit
        ks2=np.asarray([x,y])
        phase=np.exp(2j*np.pi*(np.array(dirs)@ks2)/N)
        stars.append(((x,y),phase,len(orbit),R))
    return list(reps.values()),bonds,hops,trans,inv,stars

def permute(bits,m):
    out=np.zeros_like(bits)
    for i,j in enumerate(m): out|=((bits>>i)&1)<<j
    return out

def spin(N,d,h=1):
    _,bonds,hops,tr,inv,stars=torus(N)
    ids=np.arange(1<<N,dtype=np.int32)
    bits=ids[(np.bitwise_count(ids)==d)&((ids&h)==0)]
    n=len(bits)
    lookup=np.full(1<<N,-1,np.int32)
    lookup[bits]=np.arange(n)
    rows=[]; cols=[]
    for i,j in bonds:
        if i<h or j<h: continue
        r=np.nonzero(((bits>>i)^(bits>>j))&1)[0]
        rows.append(r); cols.append(lookup[bits[r]^(1<<int(i))^(1<<int(j))])
    rows=np.concatenate(rows); cols=np.concatenate(cols)
    E=sp.csr_matrix((np.full(len(rows),-.5),(rows,cols)),shape=(n,n))
    E=E+sp.diags(-E.sum(axis=1).A1)
    if h==0: return E,bits,lookup
    def pr(m): return lookup[permute(bits,m)]
    T=[(pr(m),1.-2*((bits>>i)&1)) for i,m in hops]
    return E,T,pr(inv),[(k,f,t,None if R is None else pr(R)) for k,f,t,R in stars]

def splits(I,R,real):
    n=len(I)
    x=np.arange(n)
    if R is None: R=x
    mask=(x<=I)&(x<=R)&(x<=R[I])
    qs=[]
    for s in [1,-1]:
        for r in [1,-1]:
            u=x[mask & ((x!=I)|(s==1)) & ((x!=R)|(r==1)) & ((I!=R)|(r*s==1))]
            if not len(u): continue
            Q=sp.csr_matrix((np.tile([1,s,r,r*s],len(u)),(np.stack([u,I[u],R[u],R[I[u]]],axis=1).ravel(),np.repeat(np.arange(len(u)),4))),shape=(n,len(u)))
            Q=Q@sp.diags(Q.power(2).sum(axis=0).A1**(-.5))
            if real: yield Q
            else: qs.append((r,Q if s==1 else Q*1j))
    for r in [1,-1]:
        parts=[q for t,q in qs if t==r]
        if parts: yield sp.hstack(parts,format='csr')

def blocks(N,d):
    E,T,I,stars=spin(N,d)
    n=E.shape[0]
    dim=0
    for k,phase,wt,R in stars:
        H=[]
        for mod in [0,1]:
            M=sum(sp.csr_matrix((a*(sgn if mod else np.ones(n)),(np.arange(n),ii)), shape=(n,n)) for (ii,sgn),a in zip(T,phase))
            assert abs(M-M.getH()).max()<1e-13
            H.append(M)
        for Q in splits(I,R,np.max(np.abs(phase.imag))<1e-12):
            dim+=wt*Q.shape[1]
            def project(A):
                B=Q.getH()@(A@Q)
                assert np.max(np.abs(B.imag.data),initial=0)<1e-12
                B=B.real.tocsr()
                B.data[abs(B.data)<1e-13]=0
                B.eliminate_zeros()
                return B
            yield k,wt,project(E),project(H[0]),project(H[1])
    assert dim==N*n

if __name__=='__main__':
    for k,wt,E,H,G in blocks(18,8): print(k,wt,E.shape,E.nnz,G.nnz)

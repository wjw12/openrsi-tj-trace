"""Half-filled traces. CPU diagonalization cross-check, or real Clenshaw calculation."""
import math, json, sys, time
import numpy as np
import scipy.sparse as sp
import scipy.linalg
from sector import torus,spin,permute

def parents(N,d,make_real):
    reps,_,_,tr,_,stars=torus(N)
    E,bits,lookup=spin(N,d,h=0)
    n=len(bits)
    maps=np.stack([lookup[permute(bits,m)] for m in tr])
    members=maps[:,maps.min(axis=0)==np.arange(n)]
    isrep=members==members[0]
    orbit=N//isrep.sum(axis=0)
    rows,ii=np.unique(members.ravel(),return_index=True)
    slot=ii%members.shape[1]
    loc=ii//members.shape[1]
    assert len(rows)==n
    x=np.ones(n)
    absE=abs(E)
    for i in range(200):
        y=absE@x
        r=(y/x).max()
        if r==0: break
        x=y/y.max()
    dim=0
    for k,_,wt,_ in stars:
        angle=(np.array(reps)@k)%N
        valid=~np.any((angle[:,None]!=0)&isrep,axis=0)
        keep=valid[slot]
        s=slot[keep]
        ang=angle[loc[keep]]
        m=valid.sum()
        if m==0: continue
        Q=sp.csr_matrix((np.exp(2j*np.pi*ang/N)/np.sqrt(orbit[s]),(rows[keep],np.cumsum(valid)[s]-1)),shape=(n,m))
        if (2*angle%N==0).all():
            Q=Q.real
        elif make_real:
            Q=sp.hstack([Q.real,Q.imag],format='csr')*math.sqrt(2)
            assert wt%2==0
            wt//=2
        Q.eliminate_zeros()
        B=(Q.getH()@(E@Q)).tocsr()
        assert abs(Q.getH()@Q-sp.eye(Q.shape[1])).max()<5.e-14
        assert abs(E@Q-Q@B).max()<5.e-13
        B.data[abs(B.data)<1.e-12]=0.
        B.eliminate_zeros()
        dim+=wt*B.shape[0]
        yield k,wt*(2 if d*2<N else 1),B,r
    assert dim==n

def go(N,device,js):
    start=time.monotonic()
    if device=='gpu': from kernel import gpu,poly
    assert device in ('cpu','gpu')
    totals={J:[] for J in js}
    for d in range(1+N//2):
        for k,w,B,r in parents(N,d,device=='gpu'):
            if device=='cpu': ev=scipy.linalg.eigvalsh(B.toarray(),driver='evd',overwrite_a=True,check_finite=False)
            for J in js:
                R=math.ceil(1.e4*r*J+1.)/1.e4
                if device=='cpu':
                    z=float(np.exp(5*(J*ev-R)).sum())
                    p=-1
                else:
                    z=gpu(B*J,R)
                    p=len(poly(R))-1
                totals[J].append([d,*k,w,B.shape[0],int(np.diff(B.indptr).max()),R,p,z])
        print(N,device,d,'%.2fs'%(time.monotonic()-start),flush=True)
    for J,data in totals.items():
        Z=sum(w*math.exp(5*r)*z for d,i,j,w,n,q,r,p,z in data)
        W=sum(w*math.exp(5*r)*z*(N*.5-d)**2 for d,i,j,w,n,q,r,p,z in data)
        C=W/Z
        assert sum(n*w for d,i,j,w,n,q,r,p,z in data)==2**N
        print(N,J,'%.15g'%C,'%.15g'%Z,flush=True)
        with open('data/%s%d.jsonl'%(device,N),'a') as f:
            print(json.dumps(dict(N=N,J=J,mod=-1,data=data,Zhalf=Z,C=C)), file=f)

if __name__=='__main__':
    device=sys.argv[1]
    for n in map(int,sys.argv[2:]):
        go(n,device,[.4,.5] if n<18 else [i/100 for i in range(30,101,5)])

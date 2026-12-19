"""Extrapolate work for N=20 from contiguous tiles in one largest block.
No partial trace is used for physical inference.
"""
import time,math
import numpy as np
import cupy as cp
import scipy.sparse as sp
from kernel import compile_step,poly
from sector import blocks,torus
from run import bound,spin

def profile(A,r,W,L,U=4):
    n=A.shape[0]
    c=poly(r)
    B=A*(4./(4+r))+sp.eye(n,format='csr')*((8.-2*r)/(4.+r))
    B.sort_indices()
    step=compile_step(W,L,U)
    I,J,V=[cp.asarray(x) for x in (B.indptr,B.indices,B.data)]
    X=cp.empty((n,W),dtype=cp.float64)
    Y=cp.empty_like(X)
    nt=512//W
    Z=cp.empty(nt,dtype=cp.float64)
    def tile(m):
        nonlocal X,Y
        off=m*W
        X.fill(0.)
        Y.fill(0.)
        cp.fill_diagonal(X[off:],c[-1])
        for i in range(len(c)-2,-1,-1):
            step(((n+3)//4,W//(32*L)),(128,),(np.int32(n),np.int32(off),I,J,V,Y,X,c[i],np.int32(i==0)))
            X,Y=Y,X
        Z[m]=cp.sum(cp.square(X))
    tile(0)
    cp.cuda.Device().synchronize()
    times=[]
    for _ in range(3):
        start=time.monotonic()
        for m in range(nt):tile(m)
        z=float(cp.sum(Z))
        times.append(time.monotonic()-start)
    elapsed=np.median(times)
    storage=(I.nbytes+J.nbytes+V.nbytes+X.nbytes*3+Z.nbytes)/2**20
    sec=elapsed*n/(nt*W)
    rate=1e-9*(len(c)-1)*B.nnz*nt*W/elapsed
    print('W,L,U',W,L,U,'sum512',z,'MiB',round(storage,1),'time seconds',times,'GFMA/s',round(rate,2),'full block est s',round(sec,2))
    return z,sec

def main():
    k,w,E,T,G=next(t for t in blocks(20,9) if t[1]==4)
    A=.5*E+G
    r=bound(*spin(20,9)[:2],.5)
    print('N=20 modified J=0.50, d=9, k=',k,w,A.shape,A.nnz,r,len(poly(r))-1)
    samples=[profile(A,r,W,L,U) for W,L,U in ((32,1,4),(32,1,8),(64,2,4),(128,4,4),(128,4,8),(256,4,4))]
    assert max(v for v,t in samples)/min(v for v,t in samples)<1.000000001
    stars=torus(20)[-1]
    print('stars',[(k,w) for k,p,w,R in stars])
    print('Raw direct and hypothetical physical-only SU(2) initial-subspace estimates at largest-block throughput, hours')
    for su in [False,True]:
        ratio=sum(math.comb(19,d)*(math.comb(19,d)-(math.comb(19,d-1) if su and d else 0)) for d in range(10))/math.comb(19,9)**2
        starsum=sum(.5 if max(abs(p.imag))<1e-9 else 1 for k,p,w,R in stars)
        factor=ratio*starsum
        print('su',su,'equivalent full blocks per grid point',factor,'15-point hours',factor*15*min(t for v,t in samples)/3600)
if __name__=='__main__':main()

import numpy as np
import cupy as cp
import scipy.sparse as sp
from scipy.special import ive
from functools import lru_cache

@lru_cache(maxsize=None)
def compile_step(W,lanes,unroll):
    code=r"""
    extern "C" __global__ void step(int n,int off,const int *__restrict__ ptr,
      const int *__restrict__ idx,const double *__restrict__ a,double *__restrict__ prev,
      const double *__restrict__ cur,double c, int last) {
      const int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
      const int lane=threadIdx.x%32+blockIdx.y*(32*L);
      if(row>=n)return;
      double s[L]={};
      const int b=ptr[row], e=ptr[row+1];
      #pragma unroll U
      for(int i=b;i<e;i++){
          const int ix=idx[i]*W+lane;
          const double z=a[i];
          #pragma unroll
          for(int l=0;l<L;l++) s[l] = fma(z,cur[ix+l*32],s[l]);
      }
      #pragma unroll
      for(int l=0;l<L;l++){
          const int j=row*W+lane+l*32;
          double t=(last ? 0.5*s[l] : s[l])-prev[j];
          if(row==off+lane+l*32)t+=c;
          prev[j]=t;
      }
    }
    """
    return cp.RawKernel(code,'step',options=('-DW='+str(W),'-DL='+str(lanes),'-DU='+str(unroll)))

def poly(r):
    z=1.25*(4+r)
    c=2*ive(np.arange(120),z)
    c[0]*=.5
    assert c[-1]<1e-40
    return c[:np.sum(c>2e-15)]

def gpu(A,r,W=128,lanes=4,unroll=4):
    assert W%(32*lanes)==0
    n=A.shape[0]
    c=poly(r)
    B=A*(4./(4+r))+sp.eye(n,format='csr')*((8.-2*r)/(4.+r))
    B.sort_indices()
    step=compile_step(W,lanes,unroll)
    I,J,V=[cp.asarray(x) for x in (B.indptr,B.indices,B.data)]
    assert I.dtype==J.dtype==cp.int32
    X=cp.empty((n,W),dtype=cp.float64)
    Y=cp.empty_like(X)
    Z=cp.empty((n+W-1)//W,dtype=cp.float64)
    for m in range(len(Z)):
        off=m*W
        X.fill(0.)
        Y.fill(0.)
        cp.fill_diagonal(X[off:],c[-1])
        for i in range(len(c)-2,-1,-1):
            step(((n+3)//4,W//(32*lanes)),(128,),(np.int32(n),np.int32(off),I,J,V,Y,X,c[i],np.int32(i==0)))
            X,Y=Y,X
        Z[m]=cp.sum(cp.square(X))
    return float(cp.sum(Z))

if __name__=='__main__':
    from sector import blocks
    import time
    k,wt,E,H,G=next(t for t in blocks(18,8) if t[2].shape[0]>12000)
    A=.5*E+G
    print(A.shape,A.nnz,len(poly(13.5)))
    for W,L,U in [(128,4,4),(128,4,4),(64,2,4),(128,2,4),(256,4,4),(64,2,8),(128,4,8)]:
        start=time.monotonic()
        z=gpu(A,13.5,W,L,U)
        sec=time.monotonic()-start
        g=A.nnz*A.shape[0]*(len(poly(13.5))-1)/sec*1e-9
        print(W,L,U,z,sec,g)

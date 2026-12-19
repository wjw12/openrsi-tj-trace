"""Interval-trace run, N=18. Usage: python -u certified.py path/to/new.jsonl."""
import sys,time,math,json
from functools import lru_cache
from pathlib import Path
import numpy as np
import cupy as cp
from exact import certify,form,hole,parent,radius
from kernel import compile_step,poly
from coefficients import audit

reduce_step=cp.RawKernel(r"""
extern "C" __global__ void reduce_step(const double *__restrict__ a,
                 double *__restrict__ b, int n, int offset, int square) {
    __shared__ double buf[256];
    int i=threadIdx.x;
    int j=i+256*blockIdx.x;
    double v=j<n ? a[j] : 0.;
    buf[i]=square ? v*v : v;
    __syncthreads();
    for (int m=128;m;m/=2) {
        if (i<m) buf[i]+=buf[i+m];
        __syncthreads();
    }
    if (i==0) b[blockIdx.x+offset]=buf[0];
}
""","reduce_step")

def gpu(B,c):
    W=128
    n=B.shape[0]
    assert 1<=n<=12300
    step=compile_step(W,4,4)
    I,J,V=[cp.asarray(x) for x in (B.indptr,B.indices,B.data)]
    X=cp.empty((n,W),dtype=cp.float64)
    Y=cp.empty_like(X)
    Z=cp.empty((n+W-1)//W,dtype=cp.float64)
    buf=cp.empty((n*W+255)//256,dtype=cp.float64)
    alt=cp.empty((len(buf)+255)//256,dtype=cp.float64)
    total=cp.empty(1,dtype=cp.float64)
    def red(a,b,k,j,s):
        assert a.size>=k and b.size>=(k+255)//256+j
        reduce_step(((k+255)//256,),(256,),(a,b,np.int32(k),np.int32(j),np.int32(s)))
    for m in range(len(Z)):
        off=m*W
        X.fill(0.)
        Y.fill(0.)
        cp.fill_diagonal(X[off:],c[-1])
        for i in range(len(c)-2,-1,-1):
            step(((n+3)//4,1),(128,),(np.int32(n),np.int32(off),I,J,V,Y,X,c[i],np.int32(i==0)))
            X,Y=Y,X
        red(X,buf,X.size,0,1)
        red(buf,alt,len(buf),0,0)
        red(alt,Z,len(alt),m,0)
    red(Z,total,len(Z),0,0)
    return float(total[0])

@lru_cache(None)
def prepare(R):
    c=poly(R/radius)
    assert audit(R/radius,c.tolist())<1.e-13
    return c

def main():
    path=Path(sys.argv[1])
    finished=set()
    if path.exists():
        for s in path.read_text().splitlines():
            r=json.loads(s); finished.add((r['mod'],r['j']))
    for mod in (1,0,-1):
        todo=([36523,36532] if mod>=0 else [])+list(range(30000,100001,5000))
        todo=[j for j in todo if (mod,j) not in finished]
        if not todo: continue
        matrices=[hole(d,mod) if mod>=0 else parent(d) for d in range(9+(mod==-1))]
        for j in todo:
            t=time.monotonic()
            data=[]
            for d,(E,A,blocks) in enumerate(matrices):
                R=certify(E,A,j)
                c=prepare(R)
                for (x,y),w,*proj in blocks:
                    B=form(j,R,*proj)
                    z=gpu(B,c)
                    assert math.isfinite(z) and z>=0
                    if mod==-1 and d<9:w*=2
                    data.append([d,x,y,w,B.shape[0],int(np.diff(B.indptr).max()),R,z])
            def diagnostic(power):
                return sum(w*math.exp(5*R/radius)*z*(9.-.5*(mod>=0)-d)**power for d,x,y,w,n,q,R,z in data)
            C=diagnostic(2)/diagnostic(0)
            print('model',mod,'J',j/1e5,'C',C,'seconds',round(time.monotonic()-t,2),flush=True)
            record=dict(mod=mod,j=j,data=data,coeff={R:prepare(R).tolist() for R in sorted(set(row[6] for row in data))})
            with open(path,'a') as f:print(json.dumps(record,allow_nan=False),file=f)

if __name__=='__main__': main()

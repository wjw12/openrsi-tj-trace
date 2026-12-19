import argparse,functools,time,math,json
import numpy as np
from sector import spin,blocks
from kernel import gpu,poly

def bound(E,T,J):
    A=abs(E)*J
    x=np.ones(A.shape[0])
    for i in range(160):
        y=A@x
        for j,_ in T: y+=x[j]
        r=(y/x).max()
        x=y/y.max()
    return math.ceil(1.e4*r+1)/1.e4

@functools.lru_cache(maxsize=1)
def prep(N):
    return [(spin(N,d)[:2],list(blocks(N,d))) for d in range(N//2)]

def compute(N,J,m):
    t0=time.monotonic()
    data=[]
    for d,((E,T),matrices) in enumerate(prep(N)):
        r=bound(E,T,J)
        for k,w,B,H,G in matrices:
            A=B*J+(G if m else H)
            z=gpu(A,r)
            if z<=0 or not np.isfinite(z): raise ValueError((N,J,m,d,k,w,z))
            data.append([d,*k,w,A.shape[0],int(np.diff(A.indptr).max()),r,len(poly(r))-1,z])
    Z=sum(w*math.exp(5*r)*z for d,i,j,w,n,q,r,p,z in data)
    W=sum(w*math.exp(5*r)*z*((N-1)*.5-d)**2 for d,i,j,w,n,q,r,p,z in data)
    C=W/Z
    assert sum(n*w for d,i,j,w,n,q,r,p,z in data)==N*2**(N-2)
    rec=dict(N=N,J=J,mod=m,data=data,Zhalf=Z,C=C)
    print(N,J,m,'%.15g'%C,'%.15g'%Z,'%.2fs'%(time.monotonic()-t0),flush=True)
    return rec

def main():
    p=argparse.ArgumentParser()
    p.add_argument('N',type=int)
    p.add_argument('out')
    p.add_argument('-m',type=str,default='10')
    p.add_argument('-J',type=float,nargs='+')
    a=p.parse_args()
    Js=a.J or ([.4,.5] if a.N<18 else [i/100 for i in range(30,101,5)])
    with open(a.out,'a') as output:
        for m in map(int,a.m):
            for J in Js:
                print(json.dumps(compute(a.N,J,m)),file=output,flush=True)
if __name__=='__main__': main()

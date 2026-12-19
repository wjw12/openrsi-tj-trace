"""Two high-precision direct exchange points using exact rational coefficients."""
import json,math,sys,time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from exact import radius,certify,hole,factors

DEN=100_000_000
POINTS=(36_527_878,36_527_888)

def form_fine(j,R,norms,p,F,T):
    # This is exactly the same formula as exact.form with a larger denominator.
    a=(F*j+T*DEN).tocoo()
    m=norms[a.row]*norms[a.col]
    b=p[a.row]!=p[a.col]
    div=4*radius+R
    numer=(2*radius)*a.data
    assert np.max(abs(numer),initial=0)<2**53 and DEN*div<2**53
    x=(numer.astype(np.float64)/(DEN*div))*factors()[b.astype(np.int64),m]
    diag=(8*radius-2*R)/div
    B=sp.csr_matrix((x,(a.row,a.col)),shape=F.shape)+sp.eye(F.shape[0],format='csr')*diag
    B.sort_indices()
    assert B.dtype==np.float64 and B.indices.dtype==B.indptr.dtype==np.int32
    return B

def assemble(matrices,j):
    assert j in POINTS
    # A larger coupling increases the nonnegative comparison matrix entrywise.
    ceilj=(j+999)//1000
    assert ceilj*1000>=j
    for d,(E,A,blocks) in enumerate(matrices):
        R=certify(E,A,ceilj)
        for (x,y),w,*proj in blocks:
            B=form_fine(j,R,*proj)
            yield [d,x,y,w,B.shape[0],int(np.diff(B.indptr).max()),R],B

def main():
    from certified import gpu,prepare
    with Path(sys.argv[1]).open('x') as f:
        for m in (1,0):
            matrices=[hole(d,m) for d in range(9)]
            for j in POINTS:
                t=time.monotonic()
                data=[]
                for head,B in assemble(matrices,j):
                    s=gpu(B,prepare(head[-1]))
                    assert math.isfinite(s) and s>=0
                    data.append(head+[s])
                record=dict(mod=m,j=j,den=DEN,data=data,
                            coeff={R:prepare(R).tolist() for R in sorted(set(row[6] for row in data))})
                print(json.dumps(record,allow_nan=False),file=f,flush=True)
                print('model',m,'J',j/DEN,'seconds',round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':main()

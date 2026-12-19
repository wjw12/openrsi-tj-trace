"""Propagate conditional floating-point and deterministic truncation errors."""
import math
from functools import lru_cache

@lru_cache(None)
def residual(r,p,q,h):
    # Uniform projected operator formation bound and per-step residual
    # in normalized Frobenius norm.  See README for the error model.
    assert 0<r<25 and 20<=p<=64 and 0<=q<=100
    u=2**-53
    # Every coefficient c_i is nonnegative. The full sum is 1 and
    # sum(i^2*c_i) = z = 5(4+r)/4 for the untruncated series.
    z=1.25*(4+r)
    # Sum_{k=1}^p ||W_k||_F/sqrt(n) for the exact Clenshaw chain.
    b=(z+math.sqrt(z))*.5+1.e-10
    # Norm bounds on absolute values of sparse B and its construction error.
    m=8*r/(4+r)+abs((8-2*r)/(4+r))
    a=(320 if h==0 else 144)*u*m
    # q rounded FMAs and one subtraction per row, plus diagonal addition.
    delta=a+(q+2)*u*(m+a)+6*u
    # Feedback through U_n bounded by the triangular number. Include
    # the diagonal additions and generous allowance for underflow.
    loop=(delta*b+6*u)/(1.-delta*p*(p+1)/2)
    return loop+1.e-13

def budget(rec):
    """Return direct C and an absolute bound based on the archived block sums."""
    n=rec['N']
    h=int(rec['mod']!=-1)
    Z=[]; W=[]; B=[]; terms=[]
    dims=[0]*(n//2+1-h)
    for d,x,y,w,size,q,r,p,z in rec['data']:
        assert size>0 and w>0 and z>=0
        dims[d]+=size*w
        m2=((n-h)/2-d)**2
        eps=residual(r,p,q,h)
        # At most 128*size squared entries per tile even with serial
        # accumulation. Include final sum of tiles and input conversion.
        gamma=(128*size+size+100)*1.12e-16
        ez=z*(gamma+1.e-12)+2.0001*eps*math.sqrt(size*z)+size*eps**2
        weight=w*math.exp(5*r)
        Z.append(weight*z); W.append(weight*z*m2)
        B.append(weight*ez); terms.append(m2)
    assert dims==[math.comb(n-h,d)*(n if h else (1 if 2*d==n else 2)) for d in range(len(dims))]
    Z=math.fsum(Z)
    C=math.fsum(W)/Z
    assert abs(Z-rec['Zhalf'])<1e-12*Z and abs(C-rec['C'])<1e-12
    assert sum(B)<.01*Z
    error=math.fsum(abs(x-C)*b for x,b in zip(terms,B))/(Z-math.fsum(B))
    return C,1.001*error+1.e-11

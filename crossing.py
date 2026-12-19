"""Rational chord enclosures using the log-trace curvature estimate."""
from fractions import Fraction as F
from decimal import Decimal
from enclosure import enclose, show, decay, sub, down, up
from pathlib import Path
import json
from functools import lru_cache

@lru_cache(None)
def logsmall(x):
    """1 <= x <= 2.  Sum the atanh series with y=(x-1)/(x+1)."""
    assert 1<=x<=2
    y=(x-1)/(x+1)
    p=y
    a=F(0)
    # 0 <= y <= 1/3 so tail <= 3*y^91
    for j in range(1,90,2):
        a+=2*p/j
        p*=y*y
    return down(a),up(a+3*p)

def logbox(x):
    assert x>0
    k=x.numerator.bit_length()-x.denominator.bit_length()
    if x<F(2)**k:k-=1
    l,h=logsmall(x/(F(2)**k))
    i,j=logsmall(F(2))
    return down(l+min(k*i,k*j)),up(h+max(k*i,k*j))

a,l,r,b=map(F,['0.35','0.36523','0.36532','0.40'])
# Each occupied site's k incident singlet projectors sum to at most
# (k+1)/2 by coupling to the neighbors' total spin. After dividing by
# two for double counting, beta P <= 5*(2*32+17)/4.
B=F(405,4)

def area(h,sgn):
    """Integral of (1-t/h)exp(sgn B t) from 0 to h."""
    x=h*B
    lo,hi=decay(x)
    if sgn<0:return (x-1+lo)/(h*B*B)
    return (1/lo-1-x)/(h*B*B)

def envelope(rec):
    q={}
    for j,row in rec.items():
        offset,sums=enclose(row,raw=True)
        q[j]=[(offset+logbox(u)[0],offset+logbox(v)[1]) for u,v in sums]
    result=[]
    for k in (0,1):
        (al,ah),(ll,lh),(rl,rh),(bl,bh)=[q[j][k] for j in (a,l,r,b)]
        Dlo=(bl-rh)/(b-r)-(lh-al)/(l-a)
        Dhi=(bh-rl)/(b-r)-(ll-ah)/(l-a)
        # Difference of secants = integral of curvature with trapezoidal weight.
        I0=decay(B*(r-l))[0]
        Imin=I0*(area(l-a,-1)+(r-l)+area(b-r,-1))
        Imax=(area(l-a,1)+(r-l)+area(b-r,1))/I0
        assert Dhi>0 and 0<Imin<Imax
        cmin=max(F(0),Dlo/Imax)
        cmax=Dhi/Imin
        result.append((ll,lh,rl,rh,cmin,cmax))
    return result

def value(env,t):
    assert l<=t<=r
    out=[]
    for ll,lh,rl,rh,cmin,cmax in env:
        lo=((r-t)*ll+(t-l)*rl)/(r-l)-cmax*(t-l)*(r-t)/2
        hi=((r-t)*lh+(t-l)*rh)/(r-l)-cmin*(t-l)*(r-t)/2
        out.append((lo,hi))
    lo,hi=sub(out[1],out[0])
    assert lo<=hi<0
    return decay(-lo)[0],decay(-hi)[1]

def derivative(env):
    out=[]
    for ll,lh,rl,rh,cmin,cmax in env:
        out.append(((rl-lh)/(r-l)-cmax*(r-l)/2,(rh-ll)/(r-l)+cmax*(r-l)/2))
    return sub(out[1],out[0])

def tighter(records,ts):
    data={(row['mod'],F(row['j'],100000)):row for row in records}
    env=[envelope({j:data[m,j] for j in (a,l,r,b)}) for m in (0,1)]
    slope=sub(derivative(env[0]),derivative(env[1]))
    print('Log-ratio derivative on direct bracket:',*show(slope))
    assert slope[1]<0
    pairs=[]
    for t in ts:
        k=sub(value(env[0],t),value(env[1],t))
        pairs.append(k)
        print('J =',str(Decimal(t.numerator)/Decimal(t.denominator)),'K in',*show(k))
    return pairs

if __name__=='__main__':
    records=list(map(json.loads,Path('data/validated.jsonl').read_text().splitlines()))
    k0,k1=tighter(records,[F("0.36527830"),F("0.36527930")])
    assert k0[0]>0 and k1[1]<0

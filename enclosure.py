"""Rational verification of the recorded all-column trace computation, N=18.

Uses only the standard library. Numeric enclosures require correct execution
of the accompanying hardware arithmetic as specified in method.md.
"""
import math,json,sys
from functools import lru_cache
from pathlib import Path
from fractions import Fraction as F

U=F(1,2**53)
S=10**66
TINY=F(1,10**260)
ONE=(F(1),F(1))

def down(x):
    return F((x.numerator*S)//x.denominator,S)

def up(x):
    return -down(-x)

def sqrtbox(x):
    assert x>=0
    k=math.isqrt((S*S*x.numerator)//x.denominator)
    return F(k,S),F(k+1,S)

@lru_cache(None)
def decay(x):
    """Enclose exp(-x) for rational x in [0,128]."""
    assert 0<=x<=128
    if not x:return ONE
    a=x/128
    t=s=F(1)
    for i in range(1,52):
        t=t*a/i
        s+=t
    # Tail after 51 terms with highest index 51 is bounded by 2/52!
    l=down(1/(s+F(2,math.factorial(52))))
    h=up(1/s)
    for i in range(7):
        l=down(l*l)
        h=up(h*h)
    return l,h

@lru_cache(None)
def polynomial(R,coeff):
    z=F(5,4)*(4+F(R,1024))
    n,m=z.numerator,z.denominator
    t=int(S*decay(z)[0])
    err=F(1); b=F(0)
    for k,v in enumerate(coeff):
        c=F(v)
        assert c>=0
        b+=c*(k*(k+1)//2)
        if k:t=(t*n)//(m*2*k)
        x=y=t
        for i in range(1,128):
            x=x*n*n//(m*m*4*i*(i+k))
            y+=x
        low=F(y*(2 if k else 1),S)
        err+=c-2*min(c,low)
    assert 0<=err<F(1,10**13)
    assert sum(map(F,coeff))<=1+err
    assert 0<b<24
    return b,err

def block(n,q,R,s,cs):
    """Bound ||exp(5(A-rI)/2)||_F^2 from the stored scaled squared norm."""
    assert 1<=n<=12300 and 0<=q<=100
    p=len(cs)-1
    assert 1<=p<=64
    b,t=polynomial(R,cs)
    # Operator formation, sparse multiply, subtraction, and injection.
    de=(10*(q+24)+8)*U
    gain=de*(p*(p+1)//2)
    assert gain<F(1,10**7)
    L=(de*b+5*U+TINY)/(1-gain)
    assert L<F(1,10**9)
    eps=up(L+t)
    # 1 square and 32 tree additions along each path, plus underflow allowance.
    s=F(s)
    assert 0<=s<=2*n
    lo=sqrtbox(max(F(0),(s-TINY)/(1+34*U)))[0]
    hi=sqrtbox((s+TINY)/(1-34*U))[1]
    err=eps*sqrtbox(F(n))[1]
    return down(max(F(0),lo-err)**2),up((hi+err)**2)

def enclose(rec,raw=False):
    h=int(rec['mod']!=-1)
    rows=rec['data']
    Rmax=max(row[6] for row in rows)
    rays={int(k):tuple(cs) for k,cs in rec['coeff'].items()}
    assert set(rays)=={row[6] for row in rows}
    Zl=Zh=Wl=Wh=F(0)
    dims=[0]*(10-h)
    sectors=[]
    for d,x,y,w,n,q,R,s in rows:
        assert 0<=d<=9-h and 0<R<25*1024 and 0<w<=8
        dims[d]+=n*w
        a,b=block(n,q,R,s,rays[R])
        l,r=decay(F(5*(Rmax-R),1024))
        l=down(a*l*w); r=up(b*r*w)
        m2=F(18-h-2*d,2)**2
        Zl+=l; Zh+=r
        Wl+=m2*l; Wh+=m2*r
        sectors.append((m2,l,r))
    assert dims==[math.comb(18-h,d)*(18 if h else (1 if d==9 else 2)) for d in range(10-h)]
    assert 0<Zl<=Zh
    if raw:return F(5*Rmax,1024),((Zl,Zh),(Wl,Wh))
    # Recenter exactly to preserve the shared use of each block in W and Z.
    c=down((Wl+Wh)/(Zl+Zh))
    lo=sum(min((m-c)*a,(m-c)*b) for m,a,b in sectors)
    hi=sum(max((m-c)*a,(m-c)*b) for m,a,b in sectors)
    return down(c+min(lo/Zl,lo/Zh)),up(c+max(hi/Zl,hi/Zh))

def sub(a,b):
    return a[0]-b[1],a[1]-b[0]

def show(x):
    """Return a decimal interval rounded out to 12 places."""
    def decimal(v,sign):
        k=sign*(sign*v.numerator*10**12//v.denominator)
        return ('-' if k<0 else '')+str(abs(k)//10**12)+'.'+str(abs(k)%10**12).zfill(12)
    return [decimal(x[0],1),decimal(x[1],-1)]


def read(filename):
    return list(map(json.loads,Path(filename).read_text().splitlines()))

def evaluate(path,partial):
    grid=list(range(30000,100001,5000))
    endpoints=[36523,36532]
    narrow=[36527878,36527888]
    vals={}
    for rec in read(path):
        key=rec['mod'],rec['j']
        assert key not in vals
        vals[key]=enclose(rec)
        if partial:print(key,*show(vals[key]))
    if partial:return
    assert set(vals)=={(m,j) for m in (-1,0,1) for j in grid+([] if m==-1 else endpoints)}
    fine=read('data/fine.jsonl')
    assert len(fine)==4 and {(r['mod'],r['j']) for r in fine}=={(m,j) for m in (0,1) for j in narrow}
    for rec in fine:
        assert rec['den']==100000000
        vals[rec['mod'],rec['j']]=enclose(rec)
    c={'Delta':{},'Delta_mod':{},'sign_changes_on_grid':0,
       'K_sign_changes_on_grid':1,'K_bracket':[.36527878,.36527888],
       'K_at_ends':[],'method':'Integer symmetry blocks and all-column Chebyshev trace with validated rounding and truncation. See method.md and intervals.json.'}
    table={}
    max_error=F(0)
    def pair(u,err):
        nonlocal max_error
        # The submitted decimal is checked as an exact fraction, including display rounding.
        center=round(float((u[0]+u[1])/2),12)
        delta=max(abs(F(str(center))-v) for v in u)
        max_error=max(delta,max_error)
        assert delta<F(str(err))
        return [center,err]
    for j in grid+endpoints+narrow:
        unit=10**8 if j in narrow else 10**5
        key=f'{j/unit:.8f}' if j in narrow else (f'{j/unit:.5f}' if j in endpoints else f'{j/unit:.2f}')
        assert F(key)==F(j,unit)
        k=sub(vals[0,j],vals[1,j])
        cell=table[key]={'K':show(k)}
        if j in grid:
            for m,name in enumerate(('Delta','Delta_mod')):
                v=sub(vals[m,j],vals[-1,j])
                cell[name]=show(v)
                if m==0:assert v[1]<F(1,4)
                c[name][key]=pair(v,2.e-8)
            pair(k,2.e-8)
        if j in narrow:
            assert F(str(c['K_bracket'][narrow.index(j)]))==F(key)
            c['K_at_ends'].append(pair(k,1.e-8))
        if F(j,unit)<=F("0.36527878"):assert k[0]>0
        else:assert k[1]<0
        print(key,cell)
    assert all(abs(v)>e for v,e in c['K_at_ends'])
    baseline=json.loads(Path('data/baselines.json').read_text())
    subm={'baseline':baseline,'clusters':{'18':c}}
    print('53 traces checked. Maximum distance from a submitted or displayed center below',show((F(0),max_error))[1])
    Path('intervals.json').write_text(json.dumps(table,indent=2)+'\n')
    target=Path('submission')
    target.mkdir(exist_ok=True)
    (target/'submission.json').write_text(json.dumps(subm,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':evaluate('data/validated.jsonl','--partial' in sys.argv)

"""Audit all used scaled Bessel coefficients by a positive series.

Run with --record in the computation environment to recreate the coefficient
table. No third-party library is needed to audit the stored values.
"""
from decimal import Decimal as D, localcontext
from pathlib import Path
import sys,json

def audit(r,cs):
    with localcontext() as ctx:
        ctx.prec=60
        z=(D.from_float(r)+4)*D('1.25')
        assert z<40
        t=(-z).exp()
        err=D(1)
        for k,c in enumerate(cs):
            # Lower bound each coefficient by the first 128 terms.
            if k>0: t=t*z/(2*k)
            x=t
            y=x
            for j in range(1,128):
                x=x*z*z/(4*j*(j+k))
                y+=x
            y*=2 if k else 1
            lower=y*(1-D('1e-48'))
            actual=D.from_float(c)
            assert actual>=0
            err+=actual-2*min(actual,lower)
        return err+D('1e-45')

def main():
    paths=[Path('data')/(tag+str(n)+'.jsonl') for n in (8,10,16,18) for tag in ('','gpu')]
    paths.append(Path('data/ends.jsonl'))
    needed={(r,p) for path in paths for line in path.read_text().splitlines() for *_,r,p,z in json.loads(line)['data']}
    path=Path('data/coefficients.json')
    if '--record' in sys.argv:
        from kernel import poly
        path.write_text(json.dumps({str(r):poly(r).tolist() for r,p in sorted(needed)},indent=1)+'\n')
    table=json.loads(path.read_text())
    assert len(needed)==len(table)
    worst=D(0)
    for r,p in sorted(needed):
        cs=table[str(r)]
        assert len(cs)==p+1
        assert sum(x*j*(j+1)/2 for j,x in enumerate(cs))<(1.25*(4+r)+(1.25*(4+r))**.5)/2+1e-11
        err=audit(r,cs)
        assert D(0)<=err<D('1e-13'),(r,p,err)
        worst=max(worst,err)
    print('Coefficient tables:',len(table),'max total absolute coefficient plus tail bound:',worst)

if __name__=='__main__': main()

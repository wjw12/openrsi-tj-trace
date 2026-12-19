"""One minority spin. Integer walks in a site-ordered Fock basis."""
from decimal import Decimal as D, localcontext
from fractions import Fraction as Q
import json
import math
from pathlib import Path

N = 18


def neighbors(i):
    # Coordinates x+y mod 6, y mod 3
    x, y = i % 6, i // 6
    return [(x+d) % 6 + 6*((y+b) % 3) for d, b in [(1,0), (-1,0), (1,1), (-1,-1)]]


def walk(mod, j):
    J = Q(j, 100000)
    P = J.numerator
    Dn = J.denominator*2
    # B = Dn*(-H). One spin down at l, hole at i. i = -1 denotes half filling.
    basis = [(i, l) for i in (range(N) if mod != -1 else [-1]) for l in range(N) if l != i]
    slot = {x: n for n, x in enumerate(basis)}
    starts = [n for n, (i, l) in enumerate(basis) if (i if i >= 0 else l) == 0]
    edge = []
    for i, l in basis:
        row = []
        for k in neighbors(l):
            if k != i:
                row.append((slot[i, k], -P))
                row.append((slot[i, l], P))
        if i >= 0:
            for k in neighbors(i):
                f = (-1)**(abs(i-k)-1)
                if mod and k == l:
                    f = -f
                row.append((slot[k, i if k == l else l], f*Dn))
        assert sum(abs(a) for m, a in row) <= 8*Dn
        edge.append(row)
    # Closed-walk weights are translation invariant. The Fock ordering signs
    # associated with the change of site ordering cancel along each closed path.
    trace = [0]*221
    for n in starts:
        v = [0]*len(basis)
        v[n] = 1
        trace[0] += 1
        for k in range(1, 221):
            v = [sum(a*v[m] for m, a in row) for row in edge]
            trace[k] += v[n]
    num = trace[0]
    den = five = 1
    for k in range(1, 221):
        five *= 5
        num = num*(k*Dn) + five*trace[k]
        den *= k*Dn
    assert Q(2*len(basis)*40**221, math.factorial(221)) < Q(1, 10**60)
    result = Q(N*num, den)
    return result-Q(1, 10**60), result+Q(1, 10**60)


def positive_exp(x):
    assert 0 <= x <= 40
    num = den = a = 1
    for k in range(1, 221):
        a *= x.numerator
        z = k*x.denominator
        num = num*z + a
        den *= z
    v = Q(num, den)
    return v, v+Q(1, 10**60)


def main():
    checked = set()
    for line in Path('data/validated.jsonl').read_text().splitlines():
        row = json.loads(line)
        j, mod = row['j'], row['mod']
        if j not in (50000, 100000):
            continue
        lo, hi = walk(mod, j)
        vl = vh = Q(0)
        for d, x, y, w, n, q, R, s in row['data']:
            if d != 1:
                continue
            if mod == -1:
                # Parent weights include the spin-reflected sector.
                assert w % 2 == 0
                w //= 2
            a, b = positive_exp(Q(5*R, 1024))
            vl += Q(s)*w*a
            vh += Q(s)*w*b
        assert lo > 0
        err = max(abs(vl-hi), abs(vh-lo))/lo
        with localcontext() as ctx:
            ctx.prec = 30
            print('d=1 mod', mod, 'j', j, 'trace approx', D(lo.numerator)/D(lo.denominator),
                  'relative difference <', (err*10**18 // 1 + 1), '* 10^-18')
        assert err < Q(1, 10**11)
        checked.add((mod, j))
    assert checked == {(m, j) for m in (-1, 0, 1) for j in (50000, 100000)}


if __name__ == '__main__':
    main()

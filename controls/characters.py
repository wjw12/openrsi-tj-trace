"""Independent multiplicities from cycle decompositions on Z6 x Z3."""
from collections import Counter
from functools import lru_cache
import json
from math import comb
from pathlib import Path
import sys


def xy(site):
    return site % 6 - site // 6, site // 6


def index(x, y):
    return (x + y) % 6 + 6 * (y % 3)


@lru_cache(None)
def fixed(perm, h, d):
    """A fixed d-subset is a union of cycles. Extract [x^d] prod(1+x^k)."""
    left = set(range(h, 18))
    f = [1] + [0] * d
    while left:
        i = left.pop()
        j = perm[i]
        k = 1
        while j != i:
            left.remove(j)
            k += 1
            j = perm[j]
        for m in range(d, k - 1, -1):
            f[m] += f[m-k]
    return f[d]


def character(h, d, transform):
    perm = tuple(index(*transform(*xy(i))) for i in range(18))
    return fixed(perm, h, d)


def counts(h, d):
    momenta = {(x, y) for x in range(18) for y in range(18)
               if (x+y) % 6 == (x-y) % 6 == 0}
    blocks = Counter()
    while momenta:
        x, y = min(momenta)
        star = {(a*i % 18, b*j % 18) for i, j in [(x,y), (y,x)]
                for a in (-1, 1) for b in (-1, 1)}
        assert star <= momenta
        momenta -= star
        real = x % 9 == y % 9 == 0
        if not h:
            # Translation projection. Integer table = twice the real phase.
            count = 0
            for t in range(18):
                i, j = xy(t)
                c = [2, 1, -1, -2, -1, 1][(x*i+y*j) % 18 // 3]
                count += c * character(0, d, lambda a, b: (a+i, b+j))
            assert count >= 0 and count % 36 == 0
            pair = 1 if real else 2
            n = (count // 36) * pair
            w = len(star) * (1 if d == 9 else 2) // pair
            if n:
                blocks[d, x, y, w, n] += 1
            continue

        # A reflection fixing the chosen representative.
        if y % 9 == 0:
            reflect = lambda u, v: (u, -v)
        elif x % 9 == 0:
            reflect = lambda u, v: (-u, v)
        elif x == y:
            reflect = lambda u, v: (v, u)
        else:
            assert (x+y) % 18 == 0
            reflect = lambda u, v: (-v, -u)
        I = character(1, d, lambda u, v: (-u, -v))
        R = character(1, d, reflect)
        IR = character(1, d, lambda u, v: reflect(-u, -v))
        # At non-real momenta both inversion parities form one real block.
        for r in (-1, 1):
            for s in ([-1, 1] if real else [0]):
                count = comb(17, d) + r*R + s*I + r*s*IR
                z = 4 if real else 2
                assert count >= 0 and count % z == 0
                if count:
                    blocks[d, x, y, len(star), count // z] += 1
    return blocks


def main():
    witnesses = {}
    for line in Path(sys.argv[1]).read_text().splitlines():
        h, d, j, radius = map(int, line.split())
        assert (h, d, j) not in witnesses
        witnesses[h, d, j] = radius
    assert len(witnesses) == 312
    dims = {h: sum((counts(h, d) for d in range(10-h)), Counter()) for h in [0, 1]}
    slack = []
    tested = set()
    for name, den in [('validated', 100000), ('fine', 100000000)]:
        lines = Path(f'data/{name}.jsonl').read_text().splitlines()
        for line in lines:
            row = json.loads(line)
            h = int(row['mod'] != -1)
            assert row.get('den', 100000) == den
            # Round J up to the nearest 1/100000 in the comparison matrix.
            j = (100000*row['j'] + den - 1) // den
            actual = Counter()
            for d, x, y, w, n, q, R, s in row['data']:
                actual[d, x, y, w, n] += 1
                tested.add((h, d, j))
                slack.append(R - witnesses[h, d, j])
            assert actual == dims[h]
    assert tested == set(witnesses) and min(slack) >= 0
    print(len(slack), 'blocks checked against character multiplicities')
    print(len(tested), 'independent sector bounds, minimum slack in units of 1/1024:', min(slack))


if __name__ == '__main__':
    main()

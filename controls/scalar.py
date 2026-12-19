"""Independent scalar replay of the stored GPU block sums."""
from fractions import Fraction as Q
from functools import lru_cache
import json
from math import factorial, comb, isqrt
from pathlib import Path

S = 2**400
U = Q(1, 2**53)
assert Q(2*125**600, factorial(600)) < Q(1, S)


@lru_cache(None)
def exponential(x):
    """Lower integer bound for S*exp(x), error < 2."""
    assert 0 <= x <= 125
    a = b = t = 1
    for k in range(1, 600):
        t *= x.numerator
        m = k*x.denominator
        a = a*m + t
        b *= m
    return a*S//b


@lru_cache(None)
def coefficient(R, coeff):
    # Powers of cos(theta) to Fourier coefficients by binomial expansion.
    z = Q(5, 4)*(4 + Q(R, 1024))
    r = z/2
    a = S
    n = len(coeff)
    nums = [0]*n
    for k in range(221):
        if k:
            a = a*r.numerator // (k*r.denominator)
        for j in range(k % 2, min(n, k+1), 2):
            nums[j] += a*comb(k, (k-j)//2)
    den = exponential(z) + 2
    err = Q(1)
    for j, c in enumerate(coeff):
        low = Q(nums[j]*(1 + int(j > 0)), den)
        err += c - 2*min(c, low)
    assert 2 <= n <= 65 and all(c >= 0 for c in coeff)
    b = sum(c*(j*(j+1)//2) for j, c in enumerate(coeff))
    assert 0 < b <= 24 and 0 <= err < Q(1, 10**13)

    # Uniform cap of 74 positions on each projected row, including diagonal.
    # Use the affine majorant for the specific radius and the degree cap 64.
    r = Q(R, 1024)
    m = (8*r + abs(8-2*r))/(4+r)
    delta = ((74+16)*m + 5)*U
    assert 2080*delta < Q(1, 10**7)
    eps = (delta*b + 6*U)/(1-2080*delta) + Q(1, 10**13)
    return err, eps


def record(row):
    total = num = Q(0)
    pieces = []
    parent = row['mod'] == -1
    nsp = 17 + int(parent)
    dims = [0]*(nsp//2 + 1)
    bounds = {int(R): coefficient(int(R), tuple(map(Q, cs))) for R, cs in row['coeff'].items()}
    assert set(bounds) == {data[6] for data in row['data']}
    for d, x, y, w, n, q, R, s in row['data']:
        assert 0 < R < 25*1024 and 1 <= n <= 12300 and 0 <= q <= 74
        assert 0 <= s <= 2*n and 1 <= w <= 8
        dims[d] += w*n
        m2 = Q(nsp-2*d, 2)**2
        s = Q(s)
        # Enclose n times the squared norm before the floating-point reduction.
        es = Q(5, 10**15)*s + Q(1, 10**250)
        v = (s + es)*n
        root = Q(1 + isqrt(S*S*v.numerator//v.denominator), S)
        eps = bounds[R][1]
        es += 2*eps*root + n*eps**2
        lo = exponential(Q(5*R, 1024))
        t = w*lo*s
        # Work throughout in units scaled by S.
        e = w*((lo+2)*es + 2*s)
        total += t
        num += t*m2
        pieces.append((e, m2))
    assert dims == [comb(nsp, d)*(2-int(d == 9) if parent else 18)
                    for d in range(nsp//2+1)]
    lower = total - sum(e for e, m in pieces)
    assert lower > 0
    center = num/total
    err = sum(e*abs(m-center) for e, m in pieces)/lower
    return center, err, max(e for e, eps in bounds.values())


def difference(data, j, i, k):
    a, ae, _ = data[i, j]
    b, be, _ = data[k, j]
    return a-b, ae+be


def show(k):
    sign = '-' if k < 0 else ''
    return f'{sign}{abs(k)//10**12}.{abs(k)%10**12:012d}'


def main():
    sub = json.loads(Path('submission/submission.json').read_text(), parse_float=Q)['clusters']['18']
    data = {}
    grid = list(range(30000, 100001, 5000))
    ends = [36523, 36532]
    fine = [36527878, 36527888]
    for name, den in [('validated', 100000), ('fine', 100000000)]:
        for line in Path(f'data/{name}.jsonl').read_text().splitlines():
            row = json.loads(line)
            key = (row['mod'], row['j'])
            assert row.get('den', 100000) == den and key not in data
            assert (key[1] in fine) == (name == 'fine')
            data[key] = record(row)
    assert set(data) == {(m, j) for m in (-1, 0, 1) for j in grid + ([] if m == -1 else ends + fine)}
    ce = max(e for a, b, e in data.values())
    print(len(data), 'trace records, max coefficient plus tail error <', ce*10**18//1 + 1, '* 10^-18')
    maxima = {'Delta': Q(0), 'Delta_mod': Q(0), 'K_grid': Q(0), 'K_fine': Q(0)}
    for j in grid:
        label = f'{j//100000}.{(j//1000)%100:02d}'
        ref = []
        for i, name in enumerate(('Delta', 'Delta_mod')):
            c, e = difference(data, j, i, -1)
            v, allowance = sub[name][label]
            ref.append(v)
            if i == 0:
                assert c + e < Q(1, 4)
            maxima[name] = max(maxima[name], abs(c-v) + e)
            assert abs(c-v) + e < allowance
        c, e = difference(data, j, 0, 1)
        assert c-e > 0 if j <= 35000 else c+e < 0
        maxima['K_grid'] = max(maxima['K_grid'], abs(c-ref[0]+ref[1]) + e)
    assert list(map(Q, sub['K_bracket'])) == [Q(j, 10**8) for j in fine]
    for points in [ends, fine]:
        for i, j in enumerate(points):
            c, e = difference(data, j, 0, 1)
            assert c-e > 0 if i == 0 else c+e < 0
            print('K at J =', show(j*(10**4 if j in fine else 10**7)),
                  'in', show((c-e)*10**12//1), show(-((-e-c)*10**12//1)))
            if j in fine:
                v, allowance = sub['K_at_ends'][i]
                maxima['K_fine'] = max(maxima['K_fine'], abs(c-v) + e)
                assert abs(c-v) + e < allowance
    for name, e in maxima.items():
        print('maximum distance to submitted center for', name, '<', show(e*10**12//1 + 1))


if __name__ == '__main__':
    main()

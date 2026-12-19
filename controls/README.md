# Independent CPU checks on the 18-site calculation

From the package root run

```sh
sh controls/check.sh
```

This requires Python 3.10+ with its standard library, a shell and a C++17 compiler supporting 128-bit integers (tested with GCC). The checks use the two archived trace files and submission JSON. They import no solver code and require no GPU. The full trace error estimates assume the archived sums are outputs of the stated binary64 algorithm. Only the selected high-spin traces below are recomputed independently.

## Geometry and spectral bounds

We represent a site by $(x+y\bmod 6,y\bmod 3)$. The kernel consists of $(3a,3b)$ with $a+b$ even, precisely the period lattice.

* `characters.py` counts fixed spin configurations from permutation cycles. If cycle lengths are $k_i$, the fixed count for $d$ down spins is the coefficient of $x^d$ in $\prod_i(1+x^{k_i})$. Taking the character sum for the parent translations, and for the one-hole inversion and reflection when applicable, gives every projected block dimension and multiplicity.
* `radius.cpp` builds the absolute comparison matrices in these coordinates, using unsigned hops. It proposes a positive integer vector by power iteration, then computes $\lceil 1024\max_i(D_0 v)_i/(200000 v_i)\rceil$ exactly using the notation in [the derivation](../method.md). Before the final 128-bit calculation, the largest numerator is bounded by $8\cdot10^6\,2^{29}$. The character checker compares the resulting bound with every archived radius. The fine points share the upper exchange $0.36528$.

## Numerical checks

`scalar.py` uses exact rational arithmetic. It independently bounds all polynomial coefficients by expanding $\exp(z\cos\theta)$ through degree 220 in $\cos\theta$ and extracting Fourier coefficients by the binomial theorem. All terms are nonnegative. The code rounds down on a $2^{-400}$ mesh and divides by an upper bound on $\exp(z)$. A degree-599 positive exponential series suffices for $0\le x\le125$, since $2\cdot125^{600}/600!<2^{-400}$. The missing coefficient mass is included using the exact sum of one.

For a separate bound on each sparse multiply, each original row reaches at most 37 states counting its diagonal. The parent has at most 36 active exchange bonds, and one hole leaves 32 exchange bonds and four hops. Translations for the parent and the inversion-reflection group for the hole map neighbors to neighbors. In a retained symmetry block each reachable orbit contributes at most two components. The resulting cap of 74 entries includes the affine diagonal.

We use the recurrence proof in [method.md](../method.md), retaining $m=(8r+|8-2r|)/(4+r)$ and bounding the multiplicative error by $(1+12u)(1+u)^{77}-1<90u$. The previous-state term costs at most $3u$, so $\delta=(90m+5)u$ suffices. The code uses degree cap 64 and reserves $6u$ for injections and underflow. It expands the square of the norm perturbation bound directly, with an allowance $5\cdot10^{-15}s+10^{-250}$ for the square and reduction. For central weights $t_i$ and errors $e_i$ it computes $c=\sum M_i^2t_i/\sum t_i$ and checks the error using $\sum |M_i^2-c|e_i/\sum(t_i-e_i)$.

`fock.py` constructs the one-minority-spin matrices on 306 states for each one-hole model and on 18 states for the parent. Hopping uses the Fock sign $(-1)^{|i-j|-1}$ directly. We evaluate the trace at $J=0.5,1$ by integer closed walks through degree 220. Translation preserves closed-walk weights, so fixing the starting hole or parent down spin at site zero and multiplying by 18 counts all starts. The absolute row sums of $-5H$ are at most 40, giving an absolute trace remainder below $2\cdot306\cdot40^{221}/221! < 10^{-60}$. This checks the recorded weighted block sums in these six sectors.

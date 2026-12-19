# Trace and numerical error bounds

We use the finite projected Hamiltonian, nearest-neighbour exchange including the density term, and exactly zero or one hole. All momenta and magnetizations contribute. There is no sampling, Trotter step or spectral cutoff. All reported errors are absolute and conditional on the floating-point model below. We do not claim interval arithmetic through the GPU stack.

## Spin sectors and space group

Let $A=-H$, $t=1$, $\beta=5$, $N=a^2+b^2$. Use representatives labeled by
$(ax+by,-bx+ay)\bmod N$.
The kernel is the lattice spanned by $(a,b),(-b,a)$. We use $(a,b)=(2,2),(3,1),(4,0),(3,3)$ for $N=8,10,16,18$. Each site contributes its positive $x$ and $y$ bond. A pair of occupied antiparallel spins gives $+J/2$ diagonally and $-J/2$ to the swapped pair in $A$. Together these give $J$ times the singlet projector. Other bonds give zero exchange.

Number occupied sites in increasing order of the underlying site index. For a hole at $i$ and electron at $j$ the Fock sign is $(-1)^{|i-j|-1}$. Rephase a basis state by $(-1)^i$ times the bipartite sign of site $i$. Then the hopping entry of $A$ is $+\eta_\sigma$. The code fixes the hole at the origin. A hop by displacement $v$ brings the spin at $v$ to the origin and translates the new state by $-v$. Since the hole translates freely, the Fourier basis contributes the phase $\exp(2\pi i k\cdot v/N)$ (its conjugate gives the same traces). The labels $k$ are orthogonal to the two period vectors modulo $N$.

For $d$ down spins, $M=(N-h)/2-d$. We retain $M\ge0$. A global spin flip pairs the other sectors. In the modified model this flip changes every hopping sign, undone by the bipartite sign of the hole. The factor of two thus cancels from the one-hole ratio. The parent retains it for $M>0$. Only $M^2$ occurs in the trace. The code uses no total-spin reduction in either model.

Rotation and, when well-defined on the quotient, reflection relate the momenta in a star. Each chosen momentum gets the size of its star as weight. A reflection $R$ fixing $k$ commutes with the Bloch matrix. Inversion $I$ conjugates it. In a fixed $R$ parity take orthonormal orbit sums on $\{1,R,I,RI\}$ of each allowed inversion parity. Incompatible stabilizer characters vanish. For real phases, the two inversion parities form separate blocks. For complex phases, within the same reflection sector, multiply inversion-odd columns by $i$ and join both inversion parities. Inversion composed with complex conjugation fixes the resulting basis, hence its matrix is real symmetric. If there is no reflection use the identity for $R$. The largest one-hole block on 18 sites has 12,300 rows.

For the parent the code constructs each full translation orbit and tests whether its stabilizer annihilates the momentum modulo $N$. On each compatible orbit normalize a Fourier vector by the square root of the orbit size. The GPU run takes non-real pairs as $\sqrt{2}$ times real and imaginary parts and halves the star weight. An independent CPU cross-check retains the complex basis and diagonalizes each block. We check parent invariance and orthonormality. Multiplicity-weighted dimensions are verified for each $M$. The one-hole dimension for that $M$ is $N\binom{N-1}{d}$.

## Fixed deterministic trace

For each spin sector choose a scalar $r$ with $-4\le A\le r$ in spectral order. Exchange is positive semidefinite and each hopping term is a signed permutation, so the lower bound follows by the triangle inequality. For the upper bound take the nonnegative matrix $D$ equal to the entrywise absolute exchange plus all four unsigned hop permutations before reflection projection, or just the absolute exchange in the parent. For any positive $x$, $\|A\|_2\le\rho(D)\le\max_i (Dx)_i/x_i$ before projection. The last inequality follows by diagonal similarity and the maximum row sum. The code chooses $x$ by positive power iteration. Convergence is unnecessary. It rounds the final maximum up to a multiple of $10^{-4}$ with a further $10^{-4}$ margin. For zero parent exchange on a fully polarized sector the code directly obtains zero before padding. Under the binary64 model the last dot product and division incur relative error below $10^{-12}$ (at most 41 positive terms), far below this margin.

In each block of size $n$ put
$$
X=2(A+4I)/(4+r)-I,\quad z=5(4+r)/4,\quad F=\exp[z(X-I)] .
$$
Then $\|X\|_2\le1$, and the trace is $e^{5r}\|F\|_F^2$. Expanding $e^{z\cos\theta}$ as $\exp(ze^{i\theta}/2)\exp(ze^{-i\theta}/2)$ gives Chebyshev coefficients $c_j=(2-\delta_{j0})e^{-z}I_j(z)$ with $I_j$ the modified Bessel function. They sum to one. We approximate $F$ by $\sum_{j=0}^p \hat c_j T_j(X)$. The archived coefficients are audited by `coefficients.py`. It computes lower bounds $\ell_j$ on $c_j$ from 128 positive terms of
$$
c_j=(2-\delta_{j0}) e^{-z}\sum_{s\ge0}
\frac{(z/2)^{2s+j}}{s!(s+j)!}.
$$
With 60-digit Decimal arithmetic, fewer than 2,000 rounded operations on positive quantities and correctly rounded exponential, shaving $10^{-48}$ relatively covers the arithmetic in each lower bound. The check reserves another $10^{-45}$ for final sums. The uniform total error including the omitted tail is bounded by $1+\sum_{j\le p}(\hat c_j-2\min(\ell_j,\hat c_j))<10^{-13}$ since $|T_j|\le1$. The scalar $r$ in each check is its actual binary64 value.

The Clenshaw recurrence is
$$
W_{p+1}=0,\quad W_p=\hat c_p I,\quad W_j=2XW_{j+1}-W_{j+2}+\hat c_j I\quad (j=p-1,\ldots,1)
$$
with final value $XW_1-W_2+\hat c_0 I$. We apply it in tiles of 128 identity columns, including every column, and sum squares. Zero padding in the last tile stays zero. The GPU multiplies a real sparse matrix by each tile in binary64.

## Conditional roundoff model and propagation

Here are explicit assumptions so the computation can be checked or the error budget changed. Assume ordinary nearest binary64 arithmetic with $u=2^{-53}$, no significant underflow or overflow, correctly implemented sparse operations, double-precision fused multiply-adds in the GPU recurrence and double-precision sums of squares. We allow $16u$ absolute error in each unit phase component (argument reduction included), $8u$ relative in normalizing factors and $10^{-12}$ relative for scalar conversion and rescaling of block weights. The independent coefficient check covers SciPy's Bessel values. We take the following conservative assembly bounds for $N=18$ as part of the model. They are about matrix formation only, never estimates of the final trace.

Let $B=2X$ and $\widetilde B$ be its stored sparse matrix. With $m=8r/(4+r)+|8-2r|/(4+r)$ we use
$$
\|\,|B|\,\|_2\le m,\qquad
\|\,|\widetilde B-B|\,\|_2\le a,
\qquad a=144um\text{ (one hole) or }320um\text{ (parent)}.
$$
Inner absolute values are entrywise. For one hole, the absolute orbit transform has norm at most $\sqrt2$ by separating even and odd inversion columns with disjoint support within each parity. For the parent use the real and imaginary Fourier columns in the same way. The absolute matrix before transformation has norm at most $r$. Thus absolute propagation through both basis factors and the affine shift gives the first bound. Assembly counts for the second bound are as follows.

* With a hole each orbit column has at most four components of magnitudes $1,1/\sqrt2,1/2$. Before the shift, projected entries are real sums over at most four predecessor sites and four successor sites. Each spin exchange has half-integer entries and each hop matrix is a sum of four phased permutations. Computing $Q^\dagger(AQ)$ uses at most four contributions per orbit at each stage, with real or purely imaginary basis entries. The input phases, normalization factors, sums, two products, coupling and shift fit in $144u$ times the corresponding absolute contributions, including a margin for higher orders.
* In the parent the phase factors are sixth roots of unity. Each real Fourier column is a sine or cosine column with support at most 18. Each exchange row has at most 37 entries. Nonzero sine and cosine components are at least $1/2$ in magnitude before normalization. Rounding phase zeros can be accounted for against the envelope with both sine and cosine replaced by 1. In using the stated $320u$ bound, a more direct count uses the exact absolute Fourier columns for the product and sum error and the envelope only for the phase errors. The envelope normalized by $\sqrt{2/\text{orbit size}}$ has matrix norm at most 2. Thus two phase errors together cost at most $64u$ in units of the $2r$ envelope. Two normalizations and the two sparse products, summations and shift use less than the remaining $256u$.
* Eliminating entries below $10^{-13}$ in the one-hole pieces and $10^{-12}$ in the parent removes only exact zeros at $N=18$. The real part of a projected hop uses only real phase components between equal parities and only imaginary phase components between opposite parities. Among sixth roots these are multiples of $1/2$ or of $\sqrt3/2$, respectively. Orbit normalization can reduce nonzero magnitudes by at most a factor four. The exchange is half-integral before transformation. For parent sine and cosine columns each product type separately has multiples of $1/4$ or $\sqrt3/4$ before normalization, with at most a further factor 18 from orbit lengths and a factor two from exchange. All spacings exceed assembly errors by many orders of magnitude.

For clarity use normalized Frobenius norm $\|\cdot\|_* = \|\cdot\|_F/\sqrt n$ across the full set of right-hand sides. The exact intermediate norms sum to at most
$$
b=(z+\sqrt z)/2+10^{-10}
$$
for $j=1,\ldots,p$. Indeed $W_j$ is the sum of $\hat c_i U_{i-j}(X)$ over $i\ge j$ where the second-kind Chebyshev polynomials obey $\|U_k(X)\|_2\le k+1$. For the exact coefficients $\sum i^2 c_i=z$ by differentiation at $X=1$ and $\sum i c_i\le\sqrt z$. The actual coefficient perturbation is checked separately. Equivalently one may apply the recurrence bound to the exact coefficients, adding the $10^{-13}$ coefficient perturbations to the local errors.

Write $q$ for the largest stored row count before adding the affine diagonal. Thus the GPU makes at most $q+1$ rounded FMAs in a dot product. Set
$$
\delta=a+(q+2)u(m+a)+6u .
$$
The extra units allow for the subtraction, diagonal addition and higher orders. If $L$ sums all normalized local recurrence residuals including the final step, their induced errors in the intermediate $W_j$ sum to at most $p(p+1)L/2$ by the same $U_k$ bound. Hence $L\le\delta(b+p(p+1)L/2)+6u$. Each residual in the final result enters multiplied by $T_j(X)$ of norm at most one. We use the resulting normalized bound
$$
\epsilon=10^{-13}+\frac{\delta b+6u}{1-\delta p(p+1)/2}.
$$
Here the intermediate-coefficient allowance in $b$ can be checked directly with `coefficients.py`.

For the recorded sum of squares $s$ in one block, an absolute error bound is
$$
e_s=s\big((129n+100)1.12\cdot10^{-16}+10^{-12}\big)
+2.0001\epsilon\sqrt{ns}+n\epsilon^2 .
$$
This includes even serial summation within each tile followed by the tile sum. The last two terms are the Frobenius norm perturbation inequality. The small additional factors allow conversion from exact to computed norms. Finally form $Z=\sum w e^{5r}s$ and the ratio $C$ with numerator weighted by $M^2$. Apply
$$
|\delta C|\le
\frac{\sum w e^{5r}|M^2-C|e_s}{Z-\sum w e^{5r}e_s}.
$$
The reporting code adds a factor 1.001 and $10^{-11}$ for scalar arithmetic, and adds the two relevant absolute errors for each difference. In $K$, the parent cancels exactly. All block rows, row counts, radii, degrees and squared norms are archived. The user-facing errors round these calculations upward. The smaller control lattices are a numerical reproduction test against published floating-point numbers.

# Trace and numerical error bounds

We use the finite projected Hamiltonian, nearest-neighbour exchange including the density term, and exactly zero or one hole. All momenta and magnetizations contribute. There is no sampling, Trotter step or spectral cutoff. The validation encloses the 18-site observables directly by tracking truncation and roundoff in the finite traces. No individual many-body eigenvalues are inferred. As in any such computer-assisted bound, the implementation, compiler and hardware must perform their specified operations correctly. The exact assumptions and checks are given below.

## Spin sectors and space group

Let $A=-H$, $t=1$, $\beta=5$, $N=a^2+b^2$. Use representatives labeled by
$(ax+by,-bx+ay)\bmod N$.
The kernel is the lattice spanned by $(a,b),(-b,a)$. We use $(a,b)=(2,2),(3,1),(4,0),(3,3)$ for $N=8,10,16,18$. Each site contributes its positive $x$ and $y$ bond. A pair of occupied antiparallel spins gives $+J/2$ diagonally and $-J/2$ to the swapped pair in $A$. Together these give $J$ times the singlet projector. Other bonds give zero exchange.

Number occupied sites in increasing order of the underlying site index. For a hole at $i$ and electron at $j$ the Fock sign is $(-1)^{|i-j|-1}$. Rephase a basis state by $(-1)^i$ times the bipartite sign of site $i$. Then the hopping entry of $A$ is $+\eta_\sigma$. The code fixes the hole at the origin. A hop by displacement $v$ brings the spin at $v$ to the origin and translates the new state by $-v$. Since the hole translates freely, the Fourier basis contributes the phase $\exp(2\pi i k\cdot v/N)$ (its conjugate gives the same traces). The labels $k$ are orthogonal to the two period vectors modulo $N$.

For $d$ down spins, $M=(N-h)/2-d$. We retain $M\ge0$. A global spin flip pairs the other sectors. In the modified model this flip changes every hopping sign, undone by the bipartite sign of the hole. The factor of two thus cancels from the one-hole ratio. The parent retains it for $M>0$. Only $M^2$ occurs in the trace. The code uses no total-spin reduction in either model.

Rotation and, when well-defined on the quotient, reflection relate the momenta in a star. Each chosen momentum gets the size of its star as weight. A reflection $R$ fixing $k$ commutes with the Bloch matrix. Inversion $I$ conjugates it. In a fixed $R$ parity take orthonormal orbit sums on $\{1,R,I,RI\}$ of each allowed inversion parity. Incompatible stabilizer characters vanish. For real phases, the two inversion parities form separate blocks. For complex phases, within the same reflection sector, multiply inversion-odd columns by $i$ and join both inversion parities. Inversion composed with complex conjugation fixes the resulting basis, hence its matrix is real symmetric. If there is no reflection use the identity for $R$. The largest one-hole block on 18 sites has 12,300 rows.

For the parent the code constructs each full translation orbit and tests whether its stabilizer annihilates the momentum modulo $N$. On each compatible orbit normalize a Fourier vector by the square root of the orbit size. The GPU run takes non-real pairs as $\sqrt{2}$ times real and imaginary parts and halves the star weight. An initial CPU cross-check retained the complex basis and diagonalized each block. We check parent invariance and orthonormality. Multiplicity-weighted dimensions are verified for each $M$. The one-hole dimension for that $M$ is $N\binom{N-1}{d}$.

## Integer construction on 18 sites

The verified run uses `exact.py` for its matrices and `certified.py` for the polynomial. The two narrow endpoints use `fine.py`, which differs only in the exchange denominator and the choice of nonnegative comparison matrix. Lower-case $q$ below denotes a row length. Write $J=j/D$ with $D=10^5$ for the main grid and coarser endpoints, or $D=10^8$ for the narrow endpoints.

The phases are sixth roots of unity. In the hole basis the hopping matrix before point symmetry reduction is $(C+i\sqrt3 S)/2$, with integer $C,S$ formed from cosine and sine tables. Exchange is $JE/2$ with $E$ integer. The initial spin routine uses only exact multiples of one half in forming $E/2$. If $U_i$ is an integer orbit column, write $m_i=U_i^TU_i$ and $p_i=0,1$ for the even and odd inversion parities. The normalized column is $i^{p_i}U_i/\sqrt{m_i}$, using $i$ in the exponent base for the imaginary unit. For the parent work directly in the real Fourier representation, using columns of twice the cosine or $2/\sqrt3$ times the sine, and set $p_i=0$. The normalization cancels those scalar factors. In both cases the code checks the integer Gram matrix and $1\le m_i\le72$.

Let $F_{ij}=U_i^T E U_j$ when the parities agree and zero otherwise. For equal parities, put $T_{ij}=U_i^TC U_j$. For opposite parities, put $T_{ij}=(p_i-p_j)U_i^T S U_j$. Take $T=0$ for the parent. The resulting real $A$ has entries

$$
A_{ij}=\frac{j F_{ij}+D T_{ij}}{2D}
\sqrt{\frac{1+2[p_i\ne p_j]}{m_i m_j}} .
$$

Here the $j$ multiplying $F$ is the exchange numerator. In this formula and in the code, the integer contraction precedes all floating operations. Each unprojected row has absolute sum at most 72 for $E$, and at most 8 for the other real integer pieces. The columns have at most 18 entries with magnitude at most 4. An absolute expansion of any projected entry is bounded by $18\cdot4^2\cdot72$. All integer combinations through multiplication by $2\cdot1024$ fit in signed 64 bits, even at $D=10^8$. The smaller bound $2^{53}$ is checked separately before conversion of each scaled numerator. The initial indexing, sign and translation logic uses bounded small integers.

### Spectral enclosure

On the original spin space for each $d$, let $P$ be the entrywise absolute exchange and let $V$ be the sum of unsigned hop permutations (zero in the parent). More precisely the comparison matrix before projection is

$$
D_0=j_0|E|+2\cdot10^5 V,\qquad j_0=\lceil10^5 J\rceil .
$$

Its quotient by $2\cdot10^5$ dominates the absolute physical and modified matrices, including complex phases. The upper spectral bound is $r=R/1024$ with the exact integer inequality

$$
1024 D_0 x\le R\,(2\cdot10^5)x,\quad 1\le x_i\le2^{29},\quad 0<R<25\cdot1024 .
$$

Indeed divide rows and multiply columns by the entries of $x$ and use the maximum row sum. Floating-point powers only propose $x$, so none of their errors contributes to this certificate. In `exact.certify`, the checked maximum row sum of $D_0$ is at most $8,000,000$. The left side is at most $1024\cdot8,000,000\cdot2^{29}$ and the right side at most $25\cdot1024\cdot2\cdot10^5\cdot2^{29}$, both below $2^{63}$. This also leaves room for the integer ceiling calculation. The lower bound $-4I\le A$ follows from positive exchange and the four unit-norm signed hopping permutations. Both bounds survive projection. The CPU replay regenerates positive witnesses, verifies the integer inequalities, and requires the reported radii, block order, dimensions, row counts and multiplicities to match.

## Full trace and polynomial coefficients

For a block of size $n$ put

$$
X=2(A+4I)/(4+r)-I,\qquad z=5(4+r)/4,\qquad G=\exp[z(X-I)].
$$

Then $\|X\|_2\le1$ and the full Boltzmann trace is $e^{5r}\|G\|_F^2$. All columns enter. Expanding $e^{z\cos\theta}$ as $\exp(ze^{i\theta}/2)\exp(ze^{-i\theta}/2)$ gives Chebyshev coefficients

$$
c_k=(2-\delta_{k0})e^{-z}\sum_{s\ge0}\frac{(z/2)^{2s+k}}{s!(s+k)!}.
$$

They are nonnegative and sum to one by evaluation at $\theta=0$. The numerical vector $\hat c_0,\ldots,\hat c_p$ is merely a candidate. The GPU uses these recorded binary64 numbers. The replay converts them to exact rationals and directly verifies $p\le64$ and all signs. It computes lower bounds $\ell_k$ by taking 128 positive series terms with a floor at each step on a $10^{-66}$ mesh. Thus even omitted terms of the infinite Chebyshev expansion are covered by

$$
t=1+\sum_{k=0}^p(\hat c_k-2\min(\ell_k,\hat c_k))<10^{-13}.
$$

The uniform operator error is at most $t$ since $|T_k(x)|\le1$ for $|x|\le1$. No accuracy of the candidate-generating special-function library is required.

For all rational exponential bounds, `enclosure.decay` evaluates $e^{-x}$ for $0\le x\le128$. Sum through degree 51 for $e^{x/128}$ with exact fractions, bound the positive remainder by $2/52!$, reciprocate the interval and square seven times with outward rounding on the same mesh. Square roots elsewhere in the interval computation use integer square root followed by enclosing adjacent mesh points.

## Roundoff of the sparse recurrence

We require IEEE 754 binary64 round-to-nearest basic operations, including fused multiply-add on the GPU, gradual underflow, and exact execution of the integer computations in range. No fast math is requested. The only floating operations in the validated trace after the exact integer projections are the normalization and affine map, the explicit recurrence, and a fixed reduction tree. All other approximate values that can affect the calculation, including the radii, roots and polynomial coefficients, pass independent checks. Timing and printed diagnostic ratios are unused in the enclosures.

Let $u=2^{-53}$. A rounded basic operation has absolute error at most $u$ times the exact result magnitude plus $2^{-1074}$. Write $B=2X$. Before the final diagonal sum, the entry formula for $4A/(4+r)$ uses an exact binary64 integer numerator, an exact binary64 integer denominator, one division, a tabulated root, and one multiplication. All roots $\sqrt{(1+2b)/m}$ for $b=0,1$ and $m=1,\ldots,72^2$ have their stored values $v$ verified by rational squaring against $v(1\pm 2^{-51})$. This costs at most $5u$ relative to the true value. The affine diagonal $(8-2r)/(4+r)$ uses one division of exactly represented integers. One addition combines it with the computed diagonal. Consequently the absolute error in each stored entry is bounded by $12u$ times the sum of absolute values of these two pieces.

A nonnegative matrix majorizing these pieces before any cancellation is

$$
M=\frac{4}{4+r}|Q|^T\frac{D_0}{2\cdot10^5}|Q|
   +\frac{|8-2r|}{4+r}I ,
$$

where $Q$ is the normalized orbit or Fourier matrix. In each parity, or each sine/cosine family, absolute columns are orthonormal due to disjoint supports. Thus $\||Q|\|_2\le\sqrt2$. Since $D_0$ is symmetric, $\|M\|_2\le(8r+|8-2r|)/(4+r)<10$. The entry errors are bounded by $12uM$ even under cancellation.

The exact candidate polynomial is evaluated by Clenshaw's recurrence

$$
W_{p+1}=0,\quad W_p=\hat c_p I,\quad
W_j=B W_{j+1}-W_{j+2}+\hat c_j I\quad(j=p-1,\ldots,1),
$$

with final value $XW_1-W_2+\hat c_0I$. Tiling uses 128 columns of the identity at a time, and the last tile is padded by exact zeros. Initial assignments are exact. Let $\|Y\|_*=\|Y\|_F/\sqrt n$ across all columns. The sum of the exact intermediate norms for $j=1,\ldots,p$ is bounded by

$$
b=\sum_{j=1}^p j(j+1)\hat c_j/2<24 ,
$$

since $W_j=\sum_{i=j}^p \hat c_i U_{i-j}(X)$ and $\|U_k(X)\|_2\le k+1$. Here $U_k$ is the Chebyshev polynomial of the second kind.

For each step take the computed output minus the exact operation on its computed inputs as the local residual, with $B$ exact in that comparison. Let $L$ be the sum of these normalized residual norms. A residual entering at step $i$ has cumulative amplification at most $p(p+1)/2$ into all later intermediates by the same $U_k$ bound. Let $q\le100$ be the largest row count **including** the diagonal of the stored matrix. The GPU accumulates at most $q$ FMAs, scales by exactly $1/2$ at the final step, subtracts one previous-state value and adds the diagonal coefficient. On the input product, the rounded-operation factor including the $12u$ matrix allowance is at most $(1+12u)(1+u)^{q+3}-1\le(q+24)u$. On the subtracted value it is at most $3u$, and on the added coefficient at most $u$. These inequalities and $\|M\|_2<10$ give

$$
\eta=(10(q+24)+8)u,\qquad
L\le\eta\left(b+\frac{p(p+1)}2 L\right)+5u+10^{-260}.
$$

The additive underflow allowance is generous. Fewer than $10^{13}$ basic operations occur per block for $n\le12300$, including the padding. Within a step each additive error is passed through at most 104 rounded additions or FMAs with unit coefficient on the accumulated value. Inter-step propagation is already counted in $L$. Overflow is excluded by induction. Every partial sequence of steps satisfies the same inequality, with the right side using previously accumulated errors. The resulting bound on $L$ is below $10^{-9}$, so every intermediate norm is below 25, each entry below $25\sqrt n$ and each dot product and square far below overflow. This argument starts from the exact assignments and applies before the next step.

A step residual enters the final result multiplied by $T_i(X)$ with norm at most one. For the computed matrix $Y$, this proves

$$
\|Y-G\|_*\le\epsilon=t+
\frac{\eta b+5u+10^{-260}}{1-\eta p(p+1)/2}.
$$

The denominator is checked positive. The proof includes roundoff in the recurrence itself. A bound on a truncated exact polynomial alone would miss this contribution.

## Squaring, normalization and reported intervals

`certified.reduce_step` uses balanced trees of 256 leaves. Three reductions per tile and one across tiles suffice since $12300\cdot128<256^3$ and there are at most 97 tiles. Every term follows one square and at most 32 rounded additions. All terms are nonnegative. With recorded result $s$ we obtain

$$
\frac{s-10^{-260}}{1+34u}\le\|Y\|_F^2\le\frac{s+10^{-260}}{1-34u}.
$$

This uses $(1+u)^{33}-1<34u$ and the analogous lower bound. The expression also includes more than $10^{13}$ additive underflow allowances. Clamp the lower bound at zero. Take outward square roots, widen by $\epsilon\sqrt n$ on both sides, intersect with the nonnegative axis and square outwards. This encloses the entire block trace scaled by $e^{-5r}$.

For each model and exchange multiply each enclosure by the exact multiplicity and an enclosure for $e^{-5(r_{\max}-r)}$. The interval for $Z$ sums those contributions. The interval for $W$ additionally weights each by $M^2$. The common scalar rescaling cancels. To retain cancellation of shared errors, choose a rational center $c$ near $W/Z$ and sum block intervals weighted by $M^2-c$ with the correct sign. The resulting interval divided by the positive $Z$ interval and shifted by $c$ encloses $C$. Subtract intervals for the increments, or directly subtract the two one-hole responses for $K$ so the parent cancels. `enclosure.py` tests each sign and verifies the decimal output against the full unrounded interval.

This is a direct trace validation. The checks treat the recorded GPU results as outputs of the specified deterministic computation. `geometry.py --gpu` is available to rerun every tile and verify those outputs. A CPU-only replay validates the mathematical error bounds and integer inputs without repeating the GPU trace.

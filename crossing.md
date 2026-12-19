# Local uniqueness and an independent bracket from four exchanges

The final narrow bracket uses **direct** evaluations. This separate calculation uses only $J=0.35,0.36523,0.36532,0.40$. It proves that the zero is unique within $[0.36523,0.36532]$. The proof makes no inference about the number of roots elsewhere between grid points.

## A curvature estimate

For Hermitian matrices $A,B$ in finite dimension let

$$
q(t)=\log\operatorname{Tr}\exp(A+tB),\qquad
D=\lambda_{\max}(B)-\lambda_{\min}(B).
$$

We will use $q''\ge0$ and $|q'''|\le Dq''$. This also applies to a positive mixture of sector traces by taking a direct sum and adding the logarithm of each weight to the corresponding diagonal. Sectors with zero weight may be omitted.

Fix $t_0$, set $\rho=e^{A+t_0B}/\operatorname{Tr}e^{A+t_0B}$, and freeze $C=B-\operatorname{Tr}(\rho B)I$. Then $\|C\|\le D$. Centering this way makes the first trace derivative zero at $t_0$ and preserves all log derivatives of order at least two. Put $I(s)=\operatorname{Tr}(\rho^s C\rho^{1-s}C)$. It is symmetric about $1/2$ and nonnegative by the squared Hilbert–Schmidt norm. Duhamel differentiation at this point gives

$$
q''=\int_0^1 I(s)\,ds,\qquad
q'''=2\int_{b,c\ge0,\,b+c\le1}
\operatorname{Tr}(\rho^a C\rho^b C\rho^c C)\,db\,dc,
\qquad a=1-b-c .
$$

For instance expand $\operatorname{Tr}\exp(\log\rho+hC)$ in powers of $h$. The coefficient of order $m$ is an integral of the trace with $m$ insertions of $C$ and $m+1$ nonnegative intervals summing to one. This follows by iterating the integral equation for the exponential. Under the trace the two outer intervals merge, producing a factor equal to their sum. By cyclic symmetry its average is $1/m$. Thus the coefficient for the $m$th derivative after merging is $(m-1)!$. At orders two and three the centered first derivative removes all product terms from the log derivatives.

When $b,c\le1/2$, take $X=\rho^{1/2-b}C\rho^b$ and $Y=\rho^c C\rho^{1/2-c}$. Cyclicity and Cauchy–Schwarz give

$$
|\operatorname{Tr}(XCY)|\le D\sqrt{I(2b)I(2c)}
\le\frac{D}{2}(I(2b)+I(2c)).
$$

If one interval is at least $1/2$, relabel it $a$ by cyclicity. Over the three such triangles the absolute contribution to the third derivative is at most $6D\int_0^{1/2}(1/2-b)I(2b)\,db=3Dq''/4$. In the remaining triangle $1/2-b\le c\le1/2$ it is at most $2D\int_0^{1/2}bI(2b)\,db=Dq''/4$. This proves the estimate. In particular

$$
e^{-D|u-t|}q''(t)\le q''(u)\le e^{D|u-t|}q''(t).
$$

This follows by differentiating $e^{\pm Dt}q''(t)$, including the zero-curvature case.

## Applying the estimate

In each of the physical and modified one-hole ensembles apply this to $\log Z$ and $\log W$ where $W$ is the $M^2$-weighted partition trace. Each has $B=5$ times the singlet-projector sum. On the occupied graph, summing the $k$ incident singlet projectors at a site gives $k/4-\mathbf S_i\cdot\mathbf S_{\rm neighbors}$. The neighbor spin is at most $k/2$. Coupling it to a spin half bounds this sum by $(k+1)/2$. Divide by two to correct the double counting of all 32 bonds on 17 occupied sites. Positivity then permits the uniform bound $D=5(2\cdot32+17)/4=405/4$. Exchange is block diagonal in the location of the hole.

Let $a=0.35$, $l=0.36523$, $r=0.36532$, $b=0.40$. The difference

$$
S=\frac{q(b)-q(r)}{b-r}-\frac{q(l)-q(a)}{l-a}
$$

is the integral of $q''$ against the trapezoid of height one on $[l,r]$, rising linearly on $[a,l]$ and falling linearly on $[r,b]$. For any $t\in[l,r]$ bracket $S/q''(t)$ by applying the exponential bounds on this trapezoid, or multiply through to avoid division by a possibly vanishing curvature. With $h=r-l$ the lower and upper factors are respectively

$$
e^{-Dh}(F_-(l-a)+h+F_-(b-r)),\qquad
e^{Dh}(F_+(l-a)+h+F_+(b-r)),
$$

where $F_\pm(x)=(e^{\pm Dx}-1\mp Dx)/(D^2x)$ integrates $(1-u/x)e^{\pm Du}$ from zero to $x$. Divide the bounds on $S$ by these positive factors in the appropriate order to get uniform $m\le q''\le M$ on the inner interval. If $P$ interpolates $q$ linearly between $l,r$, convexity after subtracting a quadratic yields

$$
P(t)-M(t-l)(r-t)/2\le q(t)\le P(t)-m(t-l)(r-t)/2.
$$

The derivative differs from the chord slope by at most $Mh/2$ since the chord slope is the mean derivative. Apply this to the four logs with their correct signs in $L=\log C_1-\log C_1^{\rm mod}$. The original contrast $K$ and $L$ have the same sign. The rational replay [crossing.py](crossing.py) obtains

* $-0.474697975941\le L'\le-0.436266634157$ on the inner interval.
* $K(0.3652783)\in[0.000000043470,0.000000412666]$.
* $K(0.3652793)\in[-0.000000381610,-0.000000013725]$.

These bounds imply existence and local uniqueness. In the replay logarithms are reduced by powers of two to $x\in[1,2]$, and evaluated by the odd power series for $2\operatorname{atanh}((x-1)/(x+1))$. The first omitted power is 91, giving an upper tail of $3((x-1)/(x+1))^{91}$. Other exponential bounds use the outward rational procedure of [method.md](method.md).

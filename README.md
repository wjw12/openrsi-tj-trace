# The two one-hole spin variances agree near J/t = 0.3652788 on 18 sites

A validated finite-temperature trace calculation for [Physics Commons PC-90347](https://github.com/OpenRSI-Foundation/physics-commons/issues/3236), covering all three items on the 18-site torus and the optional question of rounding errors there.

At $\beta t=5$ and $t=1$, the physical increment $\Delta_{18}$ stays below $1/4$ on all 15 requested grid points. The grid count for $\Delta_{18}-1/4$ is zero and item 2 needs no bracket. The physical minus reversed-hopping contrast $K_{18}$ changes sign once on the grid between $0.35$ and $0.40$. **Two direct traces per endpoint put a zero in $[0.36527878,0.36527888]$**, width $10^{-7}$. A separate [log-trace curvature bound](crossing.md) shows local uniqueness on $[0.36523,0.36532]$.

The physical one-hole spin variance is larger at $J=0.35$ and smaller at $J=0.40$. The sign reversal occurs below the $0.5$–$0.6$ window reported on 16 sites. Size and geometry both change. This calculation makes no thermodynamic extrapolation, global uniqueness claim, or 20-site prediction.

## What the verification adds

[Issue #3620](https://github.com/OpenRSI-Foundation/physics-commons/issues/3620) and its [materials](https://github.com/hmyuuu/OP/tree/main/problems/PC-090347-tj-hole-18site-curie-crossing) computed the 18-site physical grid and motivated our symmetry checks. [Issue #3921](https://github.com/OpenRSI-Foundation/physics-commons/issues/3921) appeared during this calculation and reports both required sizes and global uniqueness under numerical assumptions. Its [18-site contrast bracket](https://github.com/QingyunQian/OpenProblemHunter/tree/bdb7405c8dd0e647edf31cd8aae416bb4635f13e/problems/PC-090347-tj-thermal-grid) has width $0.00003662109375$. It explicitly leaves validation of all rounding errors open.

Here every 18-site grid entry and the narrower bracket are enclosed directly from all basis columns of a matrix polynomial. [The proof](method.md) covers the exact integer symmetry reduction, the numerical error of the sparse recurrence, all floating-point operations contributing to the resulting intervals and the omitted polynomial tail. It uses the specified IEEE binary64 behavior of the CPU and GPU. The enclosures are for the observables themselves, with no individual eigenvalue or eigensolver assumption. All signs and new central values come from this calculation. No earlier table contributes to a trace or numerical error estimate.

## Results

| $J$ | $\Delta_{18}$ | $\Delta^{\rm mod}_{18}$ | $K_{18}$ |
|---:|---:|---:|---:|
| 0.30 | 0.23269969753 | 0.19883841586 | +0.03386128167 |
| 0.35 | 0.21780066938 | 0.21093607170 | +0.00686459768 |
| 0.40 | 0.20487907573 | 0.21778389588 | -0.01290482015 |
| 0.45 | 0.19298541078 | 0.21825447775 | -0.02526906697 |
| 0.50 | 0.18307578689 | 0.21472645258 | -0.03165066569 |
| 0.55 | 0.17561871263 | 0.20942897082 | -0.03381025819 |
| 0.60 | 0.17055906113 | 0.20382590025 | -0.03326683913 |
| 0.65 | 0.16760234172 | 0.19875761059 | -0.03115526888 |
| 0.70 | 0.16639678308 | 0.19465426986 | -0.02825748678 |
| 0.75 | 0.16661224848 | 0.19169199555 | -0.02507974707 |
| 0.80 | 0.16796360157 | 0.18989294661 | -0.02192934504 |
| 0.85 | 0.17021061301 | 0.18918811926 | -0.01897750625 |
| 0.90 | 0.17315067217 | 0.18945740418 | -0.01630673201 |
| 0.95 | 0.17661121449 | 0.19055577076 | -0.01394455626 |
| 1.00 | 0.18044405449 | 0.19233061360 | -0.01188655912 |

| Direct endpoint $J$ | $K_{18}$ | Absolute error |
|---:|---:|---:|
| 0.36527878 | +0.000000023973 | 1e-08 |
| 0.36527888 | -0.000000018601 | 1e-08 |

The absolute errors on each displayed grid value are below $2\times10^{-8}$. [intervals.json](intervals.json) gives individual intervals rounded outward to 12 places. The [submission](submission/submission.json) follows the proposed format. The [pinned consistency check](check_output.txt) covers the required 12 controls to $10^{-9}$ and the grid and bracket consistency. Its final line is plain text.
The largest absolute difference between the 12 control values and the pinned references is below $8.4\times10^{-14}$. The maximum interval half-width among the 30 directly enclosed increments is below $6.9\times10^{-9}$.

## Reproduction

Run all commands from this directory, keeping Python assertions enabled. The first two require only Python 3 and the archived block data.

```sh
python3 -B enclosure.py
python3 -B crossing.py
```

The first recomputes exact rational intervals from the recorded GPU results, checks the signs and reconstructs the submission. The second verifies the local uniqueness estimate. For independent checks of the symmetry counts, radii, real-space sectors and scalar error propagation run `sh controls/check.sh` with a C++17 compiler and Python 3. The [control notes](controls/README.md) specify their coverage.

* `python3 geometry.py` requires NumPy and SciPy. It regenerates integer matrices and checks reported dimensions, row counts, multiplicities and upper spectral bounds. `python3 geometry.py --gpu` additionally recomputes the recorded norms and requires exact matches. Identical hardware and compiler arithmetic is advisable for a bitwise replay.
* `sh reproduce.sh` starts from the model, writes fresh numerical data and intervals under `recomputed.*`, and runs the CPU geometry checks. It uses NumPy, SciPy and CuPy on a CUDA GPU. We used NumPy 2.5.4, SciPy 1.18.1, CuPy 14.2.0 and one RTX 4060 Ti. The main one-hole cost was about 16–22 seconds per exchange per model. Full recomputation takes roughly 13 minutes on that GPU.
* `sh verify.sh` retrieves the proposal's [checker and baseline files](https://github.com/wjw12/openrsi-tj-curie-sizes/tree/6b5f6c4db0f3e17fc62750c62e404434a3df9abf), verifies their hashes and runs the isolated checker. It needs network access, curl and sha256sum. To check fresh output, add the resulting submission JSON path as an argument.

### Files

* `sector.py` constructs the spin spaces, translations and symmetries. `exact.py` constructs the integer 18-site blocks. `kernel.py`, `certified.py` and `fine.py` implement the sparse polynomial recurrence and explicit sum-of-squares tree. `independent.py` uses the same trace routine on the controls, with their own momentum phases from `sector.py` and `parent.py`. The controls are a numerical agreement test.
* `data/validated.jsonl` contains both one-hole grids, both coarse endpoints and the half-filled parents. `data/fine.jsonl` contains both models at both fine endpoints. Each record includes model (−1 parent, 0 physical, 1 reversed), exchange numerator, actual polynomial coefficients by radius and block rows `[d,kx,ky,weight,dimension,max_row_nonzeros,R,s]`. The exchange denominator is 100000 unless stated, $r=R/1024$, and $s$ is the scaled squared norm. The one-hole sums omit the common spin-flip factor of two.
* `initial/` archives the exploratory implementation, cross-checks and a 20-site timing pilot. These exploratory results are separate from the validated interval computation. To repeat its scalar comparisons use `cd initial`, then `python3 report.py`, `python3 prior.py` and optionally `PYTHONPATH=.. python3 checks.py`. The [work log](log.md) records the order of calculations, including the initial conditional result and a corrected comparison matrix.

## Physical context

[Veberič, Prelovšek and Evertz, Fig. 6](https://arxiv.org/pdf/cond-mat/0002220) discuss the effective Curie increment in finite-temperature calculations. [Wu, Weng and Zaanen, Eq. (3)](https://arxiv.org/pdf/0802.0273) isolate the sign from hopping past down spins for one hole. [Lu et al.](https://arxiv.org/pdf/2303.13498) describe the spin-dependent sign modification. The specific torus, control values and numerical test come from the linked proposal.

## Credit and license

Jiewen Wang | Independent researcher | wjw12

Developed with OpenAI Codex, including GPT-6.3 Astra workers at xhigh effort for research and independent checks. The checks are internal. The author’s original code, text, data and agent trajectories in this revision are licensed under a [custom license based on MITNC-1.1](LICENSE). It explicitly excludes **Anthropic, PBC**, Anthropic Ireland, Limited and their Controlled Group, including for training and evaluating Claude. Independent users retain the limited inference exception in Section 2(d). Third-party materials retain their own terms. Earlier grants and Physics Commons submission terms remain unchanged. Referenced works retain their own licenses.

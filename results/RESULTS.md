# Results

Paper: Pierpaolo Armilio, Luciano Campi, Umut Çetin, *A Kyle-Back mean-field model with a large population of insiders*,
arXiv:2612.30973 [q-fin.MF], December 2026.

All results are deterministic ODE / operator computations (no market data, no randomness). Every experiment ran its
full paper configuration (`python -m exp.<name>`; `./reproduce.sh` runs everything). Numbers below come from the files in
`results/` written by the final run. Parameters not given in the paper (solver, tolerances, truncation distances) are in
`src/config.py` (ODE tolerances rtol 1e-10 / atol 1e-13; truncation 1-t = 1e-8 for (q, r), 1e-6 for the Riccati and
(e, f, h) systems and for the kernel grid).

Verdict rule for the paper-table comparisons: an entry is *reproduced* if it is within the paper's printed rounding or
within 10% of the paper value, *partially reproduced* if within 50% (or twice the rounding), otherwise *not reproduced*;
counts per table are in `comparison_summary.csv`. The paper's figure tables are printed to two decimals (three in
Figure 4), and several of them are read off plots, so entry-wise agreement is judged with this rule.

| Table (paper) | entries | reproduced | partial | not reproduced | max abs diff |
|---|---|---|---|---|---|
| Figure 1: market depth | 45 | 44 | 1 | 0 | 0.059 |
| Figure 2: residual uncertainty | 180 | 125 | 36 | 19 | 0.034 |
| Figure 3: trading intensity | 120 | 120 | 0 | 0 | 0.036 |
| Figure 4: cumulative profit | 144 | 123 | 21 | 0 | 0.0066 |
| Figure 5: terminal profit | 120 | 90 | 30 | 0 | 0.016 |
| Figure 6: relative elasticity E_A (dense table) | 75 | 42 | 33 | 0 | 0.26 |

## Numerical solution of the equilibrium ODE system (q, r) and construction of K and H* (`exp1_*`)

Files: `exp1_properties.csv`, `exp1_closed_form_rho1.csv`, `exp1_solution.png`, `exp1_kernel.png`.

- Proposition A.4 properties (rho in {0.2, 0.5, 0.9, 1}, c in {0.1, 1, 10}, sigma^0 in {0.5, 1, 2}): q in (0, 1], q strictly
  decreasing, q <= 1-t, q(1-) = 0, r <= 0 and r >= -rho^3/(c sigma^0) hold in every case (all boolean columns True). Verdict: reproduced.
- rho = 1 closed forms (Corollary 4.4): numerical r, q, lambda and the kernel (4.12) agree with the closed forms to the
  printed precision (max abs errors over c in {0.1, 1, 10}, sigma^0 in {0.5, 1, 2}: r 1.1e-11, q 1e-15, lambda 5e-14, kernel 4.5e-10; `exp1_closed_form_rho1.csv`). Verdict: reproduced.
- K(1,1) = 1/(sigma^0 (1 - r_1)) with r_1 = lim r: e.g. rho = 0.2, c = 0.1, sigma^0 = 0.5 gives 1.86008169 (formula) vs
  1.86008168 (kernel diagonal near t = 1); relative error column `K11_relative_error` is at most 1e-6 over all 36 cases. Delta by cumulative quadrature agrees with the ODE-based Delta to 8e-4 at most;
  the kernel on the 500x500 triangular grid agrees with the ODE-based kernel to within 0.12 in the worst case (rho = 1, c = 0.1, sigma^0 = 0.5, where K reaches 42, i.e. 0.3%) and to 2e-4 or better when K_max <= 3. Verdict: reproduced.

## Market depth 1/lambda(t) = 1/(rho K(t,t)) (Figure 1) (`exp2_*`)

Files: `exp2_depth.png`, `exp2_depth_vs_paper.csv`, `exp2_summary.csv`, `exp2_rho1_formulas.csv`.

- rho = 1 formulas lambda(0; c) = 1/sigma^0 + 1/(c (sigma^0)^2) and lambda(1; c) = c/(1 + c sigma^0) hold numerically
  (e.g. c = 0.5: 3 and 1/3; c = 2: 1.5 and 2/3). lambda(0; c) decreases and lambda(1; c) increases in c. Verdict: reproduced.
- Table values: 44 of 45 entries reproduced; the exception is rho = 1, c = 0.5 at t = 0 (computed 0.333 = 1/3, which follows
  exactly from the paper's own formula lambda(0; 0.5) = 3; the paper prints 0.30). Verdict: reproduced (one printed entry differs from the paper's own closed form).

## Residual uncertainty Sigma^N(t) (Figure 2) (`exp3_*`)

Files: `exp3_uncertainty.png`, `exp3_uncertainty_vs_paper.csv`, `exp3_summary.csv`, `exp3_checks.csv`.

- Sigma^N(0) = rho^2 + (1-rho^2)/N holds exactly; Sigma^N is non-increasing for all 27 (rho, c, N) combinations, lies above
  the mean-field curve rho^2 q(t), and dot Sigma^N = -R_N lambda_N^2 is verified (max deviation of the finite-difference derivative of Sigma^N from the identity over all 27 cases:
  0.012, evaluated at t <= 0.9; column `max_abs_dSigma_identity_err`). Verdict: reproduced (qualitative properties).
- Table comparison: 125/180 reproduced, 36 partial, 19 not reproduced. 16 of the 19 are at t = 1: the table prints 0.01-0.03 at t = 1 for N = infinity and N = 100 (e.g. 0.02 for N = infinity, rho = 0.5), while Sigma^infty(1-) = rho^2 q(1-) = 0
  (computed ~2e-7), consistent with the paper's statement that the conditional variance tends to zero. The other 3 are at t = 0.75
  (differences up to 0.025). The cause of the difference at t = 1 was not identified. Verdict: partially reproduced.

## Trading intensity beta_N^OLS(t) (Figure 3) (`exp4_*`)

Files: `exp4_intensity.png`, `exp4_intensity_vs_paper.csv`, `exp4_summary.csv`, `exp4_checks.csv`.

- For rho = 1, beta = 1/c at every N and t; for rho < 1 beta lies below 1/c, is non-increasing in t, increases in N, and is 0 at t = 1 (k*(1) = 0)
  (all boolean columns True in `exp4_checks.csv`). Example rho = 0.5, c = 0.5, t = 0: 1.538 (N = 10), 1.818 (N = 30), 1.942 (N = 100) vs paper 1.55, 1.82, 1.95.
- Table comparison: 120/120 reproduced (max abs diff 0.036). Verdict: reproduced.

## Expected profit per insider (Figures 4 and 5) (`exp5_*`)

Files: `exp5_fig4_profit.png`, `exp5_fig4_summary.csv`, `exp5_fig4_vs_paper.csv`, `exp5_fig5_terminal_profit.png`,
`exp5_fig5_summary.csv`, `exp5_fig5_vs_paper.csv`, `exp5_checks.csv`, `exp5_c_maximum.csv`.

- Decomposition Jbar^N = Jbar^infty + pi^infty/N holds (error 0), pi^infty > 0 in all 9 panels, J increasing in t and decreasing in N (`exp5_checks.csv`).
  Example rho = 1, c = 0.5, t = 1: 0.202 (N = 10), 0.190 (30), 0.186 (100), 0.184 (infinity) vs paper 0.205, 0.190, 0.185, 0.182.
- Figure 4 table: 123/144 reproduced, 21 partial (max abs diff 0.0066 at three-decimal printing). Verdict: reproduced.
- Figure 5 tables: 90/120 reproduced, 30 partial (max abs diff 0.016). Verdict: reproduced for the shape; entries are partial only
  because of the tight 10% rule at small values. Profit increases with rho in all three panels; against c on the grid {1e-2, 1e-1, 1, 10} an
  interior maximum exists for each rho (mean-field maximiser on a dense grid: c* = 0.018 for rho = 0.5, 0.178 for rho = 0.9, 0.316 for rho = 1;
  `exp5_c_maximum.csv`), consistent with the paper's maximum near c = 1e-1 for rho = 0.9. Verdict: reproduced.

## Bell-shape decomposition: informational advantage and elasticities (Figure 6) (`exp6_*`)

Files: `exp6_elasticity.csv`, `exp6_dense_vs_paper.csv`, `exp6_threshold_crossing.csv`, `exp6_small_rho.csv`, `exp6_elasticity.png`.

- J^infty = A/(2c) matches the Proposition 4.2 profit (columns `J_inf`, `J_inf_prop42` coincide); E_J = E_A - 1; the sign relation dJ/dc > 0 iff E_A > 1 holds on a dense c-grid for every rho
  (`sign_relation_holds` True). Verdict: reproduced.
- Coarse table (c in {1e-2, 1e-1, 1, 10}; 11 entries with a paper value): max abs difference 0.0145 (central difference in log c; the spline estimate gives the same values to 4 decimals); e.g. rho = 1: 1.740, 1.374, 0.488, 0.065 vs 1.74, 1.36, 0.49, 0.07. Verdict: reproduced.
- Dense table of the paper (25 c-values per rho): 42/75 reproduced, 33 partial, none unreproduced; max abs diff 0.26. rho = 0.5 and
  rho = 0.9 agree to within 0.14 (largest for rho = 0.9, c in 0.06-0.1 where computed E_A is 0.03-0.12 above the printed value). For rho = 1 the largest differences are at c = 0.1-0.5 (computed 1.37, 1.14, 0.76 at c = 0.1, 0.2, 0.5 vs printed 1.12, 0.88, 0.58); the dense table and the coarse values in
  Figure 6 (1.36 at c = 0.1, 0.49 at c = 1 for rho = 1) are not consistent with each other in the paper, and our values follow the coarse ones. The cause of the difference in the dense table was not
  identified. Verdict: partially reproduced.
- Crossing E_A = 1 (`exp6_threshold_crossing.csv`): c = 0.020 (rho = 0.5), 0.179 (rho = 0.9), 0.284 (rho = 1); it shifts to lower c as rho decreases, as stated. Verdict: reproduced.
- Small-rho asymptotics: A/rho^4 = 0.3307, 0.3346, 0.3339, 0.3335, 0.3334 for rho = 0.4, 0.2, 0.1, 0.05, 0.02 (c = 1) -> 1/3; 6c J/rho^4 -> 1. Verdict: reproduced.

## Coercivity threshold of the closed-loop price-impact operator (Remark 7) (`exp7_*`)

Files: `exp7_kappa_scan.csv`, `exp7_threshold.csv`, `exp7_grid_convergence.csv`, `exp7_endpoint_sensitivity.csv`.

- rho = 0.7, c = 1e-3, sigma^0 = 1, 2000 cells: kappa_N < 0 for N = 2, ..., 6 (kappa_6 = -1.6e-4, kappa_2 = -1.2e-2) and kappa_N > 0 for all
  N >= 7 up to N = 100 (kappa_7 = +2e-6, kappa_8 = 1.0e-4, ..., kappa_100 = 4.8e-4 -> c/2 = 5e-4). N_0 = 7 (`exp7_threshold.csv`). Verdict: reproduced.
- tau_N * N decreases slowly from 0.148 (N = 2) to 0.075 (N = 100), i.e. tau_N <= C_P/N with C_P < 0.15 on the scanned range. Verdict: reproduced.
- kappa_7 is very close to zero (+2e-6 vs c/2 = 5e-4). Its sign is stable for 500-4000 cells but is negative with 250 cells (-2e-6), so the N = 7 conclusion is stable only at
  resolutions of at least 500 cells; N = 6 and N = 8 are unambiguous at all resolutions. Truncation distance 1-t_end from 1e-6 to the values in `exp7_endpoint_sensitivity.csv` does not change the sign pattern.
- For N <= 6 the minimiser f of the quadratic form has Q_N(f) = kappa_N < 0 (`Q_at_minimiser` column), which gives unbounded deviation gains, i.e. epsilon_N = +infinity.

## Deviations from the paper

- Numerical scheme, time grids, tolerances and truncation distances are not specified in the paper; chosen values are in `src/config.py`. Values at t = 1 are the limits computed at 1-t = 1e-6 (1e-8 for q, r).
- Several entries of the paper's printed figure tables are plot read-offs and differ from the exact values implied by the paper's own closed forms or limits: Figure 1 (rho = 1, c = 0.5, t = 0: printed 0.30, closed form 1/3), the Figure 2 values at t = 1 for N = infinity (printed 0.01-0.03, limit 0), and the rho = 1 column of the dense Figure 6 table (see above). Our values follow the paper's formulas.
- The paper does not state the differentiation scheme for E_A; a central difference in log c (half-width in `src/config.py`) is used, cross-checked with a cubic spline of log A versus log c.
- Figure 5 (a)-(c) at rho = 0: the model is excluded by assumption; the value 0 is used as the trivial limit.
- The Remark 7 operator is discretised on a time grid refined near t = 0 and uniform up to 1 - 1e-6; the paper does not describe its discretisation.

## Not reproduced

- Nothing is missing: all seven experiments ran in the paper's configuration. Entries of the printed tables listed as partially or not reproduced above are discussed in the experiment sections.

"""Experiment parameters (Armilio, Campi, Cetin: A Kyle-Back mean-field model with a large population of insiders)."""

# ---- Common model parameters (Section 5 baseline) ----
SIGMA0 = 1.0  # noise-trader volatility sigma^0 of the common demand component; Section 5 baseline
SIGMA = 1.0  # idiosyncratic noise-trader volatility sigma entering R_N = sigma0^2 + sigma^2/N; Section 5 baseline
RHO_LIST = [0.5, 0.9, 1.0]  # signal correlation levels rho; Figures 1-4, 6
C_LIST = [0.5, 1.0, 2.0]  # quadratic trading-cost coefficients c; Figures 1-4
N_LIST = [10, 30, 100]  # finite populations N; Figures 2-5
T_TABLE_FIG1_3 = [0.0, 0.25, 0.5, 0.75, 1.0]  # time points of the tables in Figures 1-3; Section 5
T_TABLE_FIG4 = [0.0, 0.25, 0.5, 1.0]  # time points of the tables in Figure 4; Section 5

# ---- Numerical settings (not specified in the paper) ----
EPS_ODE = 1e-8  # distance 1-t_end of the truncation point of the (q, r) system; not specified in the paper
EPS_FILTER = 1e-6  # distance 1-t_end for the Riccati and (e, f, h) systems; not specified in the paper
RTOL = 1e-10  # relative tolerance of ODE solvers; not specified in the paper
ATOL = 1e-13  # absolute tolerance of ODE solvers; not specified in the paper
N_GRID_KERNEL = 500  # points per axis of the triangular kernel grid; not specified in the paper
EPS_KERNEL = 1e-6  # distance 1-t_max of the kernel grid; not specified in the paper

# ---- Exp 1: equilibrium ODE, kernel, closed forms ----
EXP1_RHO_LIST = [0.2, 0.5, 0.9, 1.0]  # correlation levels checked for Proposition A.4; Section 4
EXP1_C_LIST = [0.1, 1.0, 10.0]  # cost levels checked for Proposition A.4; Section 4
EXP1_SIGMA0_LIST = [0.5, 1.0, 2.0]  # sigma^0 levels checked for Proposition A.4; Section 4

# ---- Exp 5: expected profits (Figures 4, 5) ----
EXP5_RHO_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]  # correlation grid of Figure 5 (a)-(c); Section 5
EXP5_C_GRID = [1e-2, 1e-1, 1e0, 1e1]  # trading-cost grid of Figure 5 (d)-(f) and Figure 6; Section 5
EXP5_C_CURVE = 25  # points of the log-spaced cost grid used to draw the Figure 5 (d)-(f) curves; not specified in the paper
EXP5_C_CURVE_RANGE = (1e-2, 1e1)  # range of the cost grid of the Figure 5 (d)-(f) curves; Figure 5
EXP5_RHO_CURVE = 21  # points of the rho grid used to draw the Figure 5 (a)-(c) curves; not specified in the paper

# ---- Exp 6: informational advantage and elasticity (Figure 6) ----
EXP6_C_GRID = [1e-2, 1e-1, 1e0, 1e1]  # cost grid of the Figure 6 table; Section 5
EXP6_LOG_STEP = 0.02  # half-width of the central difference in log(c) for E_A; not specified in the paper
EXP6_SPLINE_C_RANGE = (1e-3, 1e3)  # range of the spline grid in c for the cross-check of E_A; not specified in the paper
EXP6_SPLINE_POINTS = 41  # number of log-spaced cost points of the spline cross-check; not specified in the paper
EXP6_SMALL_RHO = [0.4, 0.2, 0.1, 0.05, 0.02]  # sequence rho -> 0 of the asymptotic check; Section 5
EXP6_SMALL_RHO_C = 1.0  # fixed cost level of the small-rho check; Section 5

# ---- Exp 7: coercivity threshold (Remark 7) ----
EXP7_RHO = 0.7  # signal correlation of the Remark 7 example
EXP7_C = 1e-3  # trading cost of the Remark 7 example
EXP7_SIGMA0 = 1.0  # sigma^0 of the Remark 7 example
EXP7_N_LIST = list(range(2, 13)) + [15, 20, 30, 50, 100]  # populations scanned for the threshold N_0
EXP7_GRID_RUN = 2000  # number of time cells of the operator discretisation (executed)
EXP7_GRID_CONVERGENCE = [250, 500, 1000, 2000, 4000]  # cell counts of the discretisation-convergence study; not specified in the paper
EXP7_GRID_POWER = 1.0  # cell-concentration exponent near t = 1 (1 = uniform cells); not specified in the paper
EXP7_T_MIN = 1e-9  # right edge of the first (finest) cell of the operator grid; not specified in the paper
EXP7_FRAC_LOG = 0.4  # fraction of cells geometrically spaced on [EXP7_T_MIN, EXP7_T_SPLIT]; not specified in the paper
EXP7_T_SPLIT = 0.05  # end of the geometric part of the operator grid; not specified in the paper
EXP7_EPS = 1e-6  # distance 1-t_end of the operator domain; not specified in the paper

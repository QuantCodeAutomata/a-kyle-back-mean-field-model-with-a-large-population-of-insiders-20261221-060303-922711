# A Kyle-Back mean-field model with a large population of insiders

Paper: Pierpaolo Armilio, Luciano Campi, Umut Çetin, *A Kyle-Back mean-field model with a large population of insiders*, arXiv:2612.30973 [q-fin.MF], December 2026.

The repository reproduces the paper's numerical results. All quantities come from deterministic ODE systems and operator
discretisations, so no market data is used and the `data/` package only holds an empty `__init__.py`.

## Contents

| Experiment | Paper content | Script |
|---|---|---|
| 1 | ODE system (4.1)-(4.2), Delta, k*, kernel K(t,s) (4.5), Proposition A.4 properties, Corollary 4.4 closed forms, K(1,1) | `exp/exp1_equilibrium.py` |
| 2 | Market depth 1/lambda(t) (Figure 1) | `exp/exp2_depth.py` |
| 3 | Residual uncertainty Sigma^N(t) and mean-field limit (Figure 2) | `exp/exp3_uncertainty.py` |
| 4 | Trading intensity beta_N^OLS(t) (Figure 3) | `exp/exp4_intensity.py` |
| 5 | Expected profit per insider (Figures 4, 5) | `exp/exp5_profit.py` |
| 6 | Informational advantage and elasticities (Figure 6) | `exp/exp6_elasticity.py` |
| 7 | Coercivity threshold of the operator T_N (Remark 7) | `exp/exp7_coercivity.py` |
| - | Entry-wise comparison of all tables with the paper | `exp/summarize_comparisons.py` (run after experiments 2-6) |

Layout: `src/` (library modules; all parameters in `src/config.py`), `exp/` (experiment scripts), `tests/` (pytest),
`results/` (summary tables, static figures, `RESULTS.md`). Values transcribed from the paper's figure tables are in
`src/paper_reference.py` and are used only for comparison.

## Usage

```
pip install -r requirements.txt
python -m pytest
python -m exp.exp1_equilibrium   # likewise exp2_depth, exp3_uncertainty, exp4_intensity, exp5_profit, exp6_elasticity, exp7_coercivity
./reproduce.sh                   # tests and all experiments (about 25 minutes, dominated by experiment 7)
```

Every experiment runs the paper's full configuration; no scalable count was reduced. Findings, comparisons with the
paper and deviations are in `results/RESULTS.md`.

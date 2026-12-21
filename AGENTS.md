# Guide for coding agents

Implements the numerics of Armilio, Campi, Çetin, "A Kyle-Back mean-field model with a large population of insiders"
(arXiv:2612.30973): the equilibrium ODE system for (q, r), the pricing kernel, finite-N Kalman-Bucy/Riccati filtering,
trading intensity, profits, elasticities and the coercivity threshold of the operator T_N.

## Layout
- `src/config.py`: all parameters as module-level variables (meaning, unit, source in comments).
- `src/equilibrium.py`: `Equilibrium` (ODE solution, Delta, k*, kernel), closed forms for rho = 1.
- `src/finite_population.py`: finite-N Riccati ODE; `src/panels.py`: shared panel computation and comparison tables;
  `src/advantage.py`: A(c) and elasticities; `src/coercivity.py`: operator T_N; `src/paper_reference.py`: paper table values.
- `exp/exp1_...exp7_...`: experiment scripts, run from the repository root as `python -m exp.<name>`.
- `tests/`: pytest tests; `results/`: aggregate tables, static `.png` figures and `RESULTS.md`; `data/`: only `__init__.py` (no market data is used).

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest` (equivalently `python -m pytest -m "not market_data"`; there are no market-data tests)
- Experiments: `python -m exp.exp1_equilibrium` ... `python -m exp.exp7_coercivity`, or `./reproduce.sh`; every experiment already runs the paper's full configuration. After experiments 2-6, `python -m exp.summarize_comparisons` writes `results/comparison_summary.csv`; numbers and verdicts in `results/RESULTS.md` must be checked by hand against new files.

## Conventions
- Parameters only in `src/config.py`; no sys.path edits; type hints on functions.
- Never commit time series, `.html` plots or caches; results hold only aggregate tables and static images.
- API keys (not needed here) would go only in an uncommitted `.env`.
- Rerunning an experiment overwrites its files in `results/`; numbers and verdicts in `results/RESULTS.md` must then be checked against the new files and updated by hand.

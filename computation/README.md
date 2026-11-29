# Computation

The numbers in the paper come from closed forms for the power kernel and, for other kernels, from a Galerkin solver. This folder contains the solver, the scripts that produce the tables and figures, and the scripts with which the identities and theorems were checked numerically. The proofs do not depend on any of it.

## Run

In Python 3.13, from this directory:

```bash
python -m pip install -r requirements.txt
cd code
python figures.py
```

Every script is run from `code/`, prints its results and needs no network access. The versions used were CPython 3.13.12, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2 and pandas 3.1.1.

## The solver

`code/game.py` restricts the traders to piecewise-constant trading rates on a grid refined toward both ends of the window. With $`F(x)=\int_0^x(x-u)\,G(u)\,du`$, the integral of the kernel over any pair of cells is a second difference of $`F`$, so all double integrals are exact and the discrete equations are linear systems. Because the discrete solutions satisfy the defining equations against every test measure in the same space, the Gram identity and the cost formulas of Sections 3 and 6 hold for them to rounding error; this is used as a check on the code. Appendix C.3 of the paper describes the method and its accuracy. `code/kernels.py` adds the kernels outside the power family that the checks use.

The discrete solutions are not constrained to be nonnegative. Next to an endpoint at which a schedule has a singular density they oscillate over the last few cells, and a single cell can carry a small negative mass: for the residual schedule at $`\gamma=0.26`$ it is the second cell from the deadline, with mass $`-0.020`$, $`-0.014`$ and $`-0.010`$ for 200, 400 and 800 cells. This decreases as the grid is refined and does not affect the constants, whose errors `acc_check.py` prints next to it. The schedules themselves are nonnegative by Theorem 2.4.

## Scripts

| Script | What it does | In the paper |
| --- | --- | --- |
| `figures.py` | Draws Figures 1 to 4 into `computation/figures/`. | Figures 1 to 4 |
| `tables.py` | Prints Tables 1 and 2 from the closed forms for the power kernel. | Tables 1 and 2 |
| `verify_family.py` | Closed forms for the power kernel, time reversal and the Gram identity; the standstill costs against a direct solution; the monotonicity statements on kernels that satisfy condition (H). | Sections 3 to 6 |
| `acc_check.py` | Accuracy of the discrete constants against the closed forms, with the smallest cell of the discrete residual schedule. | Appendix C.3 |
| `check_constants.py` | The participation threshold, the cost of a coalition that pools its inventories, and the bounds with a permanent component against a direct solution, with the limiting standstill costs. | Propositions 3.7 and 6.1, Section 6.2 |
| `check_price_path.py` | The duality between schedules and price paths: the exact dual solution for the power kernel, by quadrature; monotone price paths for completely monotone kernels; a finite-range kernel for which condition (H) fails. | Theorems 5.2 and 5.3 |
| `check_counterexample.py` | The kernel of the proposition on kernels outside condition (H): schedules and price paths for small $`\epsilon`$ against the limits used in the proof. The proposition is proved in the paper; this is a check. | Proposition 5.4 |
| `check_standstill_theorem.py` | The cost formulas against a direct solution for three kernels; the growth bound for five kernels; the consequences for the power kernel. | Proposition 3.5, Theorems 6.2 and 6.3 |
| `check_first_defector.py` | The first trader to leave full cooperation, for three kernels. | Theorem 6.3(i) |
| `check_lone.py` | The constant $`\vartheta`$ against its closed form; the lone defector's sign change and sales. | Proposition 6.4 |
| `check_standstill_claims.py` | The standstill game from the closed forms, for all $`N\le60`$. | Section 6.2 |
| `check_sellonly.py` | The game in which nobody may buy: the equilibrium on the grid by an extragradient iteration, the Kuhn–Tucker conditions, and the costs against the game without the constraint. The example quoted after the proposition is a computation. | Proposition 2.6 |
| `check_sellonly_standstill.py` | A lone defector who may only sell, for the power kernel: her minimal cost on the grid against the bounds of the proposition, the additional cost of the committed traders, and the growth of her cost with the number of traders. The proposition is proved in the paper; this is a check, and the six-trader example quoted after it is a computation. | Proposition 6.5 |
| `archegos_prices.py` | The price changes of the Archegos stocks quoted in the text. Needs the price series described below. | Section 6.3 |

Most scripts finish within a minute. `check_sellonly_standstill.py` takes about two minutes and `verify_family.py` about four.

## Data

The computation needs no data. The one exception is the price series behind the price changes quoted in Section 6.3: daily closes of eight stocks and two exchange-traded funds from 15 March to 28 May 2021, read from Yahoo Finance, three of them from Internet Archive captures of Yahoo pages because the tickers have since changed. The series are not redistributed here. [`data/price-sources.csv`](data/price-sources.csv) lists the page from which each one was read; to reproduce the numbers, save them as `data/prices/closes_wide.csv` with a `date` column and one column per ticker.

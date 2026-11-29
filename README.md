# Crowded Execution under Singular Price Impact

**Letao (Theodore) Ouyang** · Independent research · Working draft, November 2026

[PDF](paper/paper.pdf) · [LaTeX source](paper/source/manuscript.tex) · [Computation](computation/README.md)

**What does a race to sell cost, and why do agreements to slow it down fail?**

Several traders must sell overlapping positions over the same window, and every sale displaces the price by an amount that decays over time. Each of them gains by selling before the others. For the exponential decay kernel this game has no Nash equilibrium in continuous time unless extra trading costs are added. For convex, decreasing kernels with an integrable singularity at the origin, the class that contains the power laws measured in order-flow data, the game was known to have at most one equilibrium. The paper proves that it has one, for all inventories, with no regularization. It then computes what the race costs and what happens to an agreement to sell slowly.

## Three results to start with

| Result | Why it matters | Where |
| --- | --- | --- |
| **One equilibrium, two schedules** | Each trader executes the average inventory on a *crowd schedule* and her deviation from the average on a *residual schedule*: $`\mu_i=\bar x\,m_N+(x_i-\bar x)\,m_0`$. Shares that everybody must sell are sold early and cost $`\kappa_NX`$ each; shares by which a trader differs are sold late and cost $`c_0X`$ each. If nobody may buy, the game still has exactly one equilibrium. | Theorems 2.4, 2.5 and 3.4, Proposition 2.6 |
| **A race costs at most $`2N/(N+1)`$ times a coordinated sale** | The bound is sharp, and the cost rises with every additional trader, for every kernel in the class. At the measured exponent $`\gamma=0.42`$, six traders pay 16% more than under coordination and a large crowd 27% more. When most of the impact is permanent the cost of the race approaches the bound. | Corollary 3.6, Proposition 3.7; Table 1 |
| **A standstill is not stable** | If some traders keep to the cooperative schedule, the first to leave gains, a group of defectors is better off than under cooperation exactly when it has fewer than $`\sqrt N`$ members, and those who stay always pay more. In the two-stage game in which traders first decide whether to commit and then trade, full commitment, and every outcome with two or more but not all traders outside the agreement, is upset by a single trader; for the power kernel the race is the only subgame-perfect outcome. The first trader to leave gains an amount of order $`N^2`$ if she may sell more than she holds and buy the excess back, and of order $`N`$ if she may only sell; in both cases the traders who stay pay for it. A trader whose position is below about two fifths of the average does not want an agreement at all. With six traders and $`\gamma=0.42`$ the first defector saves 38% of her cost. | Proposition 6.1, Theorems 6.2 and 6.3, Propositions 6.4 and 6.5, Corollary 6.6; Table 2 |

The percentages are for the power kernel $`G(t)=t^{-\gamma}`$; the exponents 0.26, 0.42 and 0.48 used in the paper are taken from three empirical studies of order flow.

## The standstill game

<p align="center"><img src="assets/standstill.png" alt="The standstill game for the power kernel: schedules, costs by number of defectors, and the cost of a single defector" width="100%"></p>

Six traders, $`\gamma=0.42`$. Left: the committed traders follow the cooperative schedule; a lone defector sells one and a half times her inventory and buys the excess back. Middle: costs relative to full cooperation as the number of defectors grows. Right: a single defector among $`N`$ traders, at the three measured exponents.

## The mathematical idea

The first-order condition of a trader says that the displacement created by everyone's past trades, plus the displacement her own trade inflicts on her own later trades, is the same at all times. Averaging over the traders gives an equation in which past flow carries the weight $`N`$ and future flow the weight $`1`$; subtracting the average gives an equation with no past at all. Both are instances of one problem: for $`\theta\ge0`$ find a probability measure $`m_\theta`$ on $`[0,T]`$ with

```math
\theta\int_{[0,t)}G(t-s)\,m_\theta(ds)+\int_{(t,T]}G(s-t)\,m_\theta(ds)=c_\theta .
```

For $`\theta=1`$ this is the classical equilibrium measure of an interval. For $`\theta\ne1`$ the kernel is not symmetric and there is no energy to minimize. The paper solves a variational inequality and then uses the convexity of $`G`$: in a gap of the support the potential is a convex function of time, so it cannot exceed its boundary values. Convexity takes the place of the maximum principle.

The family has more structure than the game needs. Time reversal maps $`\theta`$ to $`1/\theta`$. A Gram identity makes every cost in the game a rational function of the constants $`c_\theta`$. An energy identity,

```math
\mathcal E(m_\theta-m_\varphi)=\frac{2\,(\theta-\varphi)\,(\kappa_\theta-\kappa_\varphi)}{\theta\varphi-1},\qquad \kappa_\theta=\frac{c_\theta}{1+\theta},
```

makes the cost of the race increase with the size of the crowd. For the power kernel $`m_\theta`$ is a Beta law whose exponent solves $`\theta\sin\pi(p-\gamma)=\sin\pi p`$.

## What else is in the paper

- **Sellers who may not buy.** In the unconstrained equilibrium a trader who holds less than the average may sell more than she holds and buy the excess back. If every schedule must be nonnegative, as for a broker who liquidates collateral, the game has exactly one equilibrium, for every kernel in the class; it is characterized by first-order conditions in which the marginal cost is constant while a seller sells and at least as high while she does not, and it coincides with the unconstrained one for equal inventories (Proposition 2.6).
- **The power kernel.** For $`G(t)=t^{-\gamma}`$ every schedule, constant and cost is explicit, the price of anarchy increases with the size of the crowd, and the bound $`2N/(N+1)`$ is attained as $`\gamma\downarrow0`$ (Theorem 4.1, Proposition 4.2).
- **The price path.** When impact decays at a decreasing rate, the path of the expected price during a crowded sale is itself the equilibrium schedule of a dual game, the expected price falls monotonically, the displacement caused by the sale has no jumps, and a larger crowd sells earlier (Theorems 5.2 and 5.3). Both statements fail for some convex kernels: for a small power law added to an impact that decays linearly and ends at a finite lag, the expected price recovers during the sale and a crowd sells less at the open than a single trader (Proposition 5.4).
- **The singular game as a limit.** With a kernel shifted to a bounded one and a quadratic cost on the trading rate, the equilibrium schedules and costs converge to those of the singular game and the regularizing cost vanishes (Theorem 7.1).
- **Private inventories, in a remark.** If traders know only their own inventories and commit to schedules, a private surprise is executed on $`m_\theta`$ with $`\theta=\mathrm{Var}(X)/\sum_i\mathrm{Var}(x_i)`$ (Remark 2.8). The game in which traders learn from the price is not treated.

## An illustration, and what it does not show

In the liquidation of Archegos in March 2021, three prime brokers signed a managed liquidation agreement and three declined; the three that signed bore \$8.5 billion of the \$9.9 billion of losses. The facts are taken from the Credit Suisse Special Committee report, the sentencing memorandum filed by the United States, and the banks' own disclosures. The model accounts for the direction of this outcome and not for its size: most of the losses came from a fall in prices that did not revert, a large part of the positions was sold in blocks, and the liquidation lasted weeks (Section 6.3). The conclusion of the paper says what a test of the theory on execution data would require.

## Status

This is a working draft, formatted as a manuscript for *Mathematical Finance*: double-spaced, with a separate title page, references in APA style and the appendices after the references. It has not been peer reviewed. Every theorem, proposition and lemma is proved in the paper; numerical computations are used for tables and figures and are labelled as computations wherever a statement rests on them. Questions that the paper leaves open include the game in closed-loop strategies and with private inventories, in which traders learn from the price; the exact class of kernels with monotone price paths; and nonlinear impact.

## Repository

| Path | Contents |
| --- | --- |
| [`paper/paper.pdf`](paper/paper.pdf) | The paper: 67 double-spaced pages with proofs, four figures and bibliography |
| [`paper/titlepage.pdf`](paper/titlepage.pdf) | The separate title page |
| [`paper/source/`](paper/source/) | Their LaTeX source (`manuscript.tex`, `titlepage.tex`) and the figures |
| [`paper/citation.bib`](paper/citation.bib) | The BibTeX entry |
| [`computation/`](computation/README.md) | The Galerkin solver, the scripts behind the tables and figures, and the numerical checks of the identities |

## Citation

Letao (Theodore) Ouyang, *Crowded Execution under Singular Price Impact*, working draft (2026). See [CITATION.cff](CITATION.cff).

© Letao (Theodore) Ouyang. All rights reserved.

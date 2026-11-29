# How residuals shape an optimization problem

A least-squares solution can have a small total error while missing the one equation that matters. A fitted curve can converge while still missing the observations. A penalized minimum can have a good objective while sitting outside the feasible region. These three NumPy experiments make each distinction measurable.

![Three numerical experiments showing a weighted matrix row, a damped curve-fitting step and a penalty path approaching a feasible set](assets/architecture.svg)

## Give one equation priority

Fit a four-equation system in three unknowns, then require the first equation to hold within an absolute residual of **0.001**. The solver multiplies that row and its target by the square root of the desired weight before calling least squares. This makes the first *squared* residual 1,000 times as expensive as any other. Its signed value moves from −0.60000000 at unit weight to **−0.00080741**, inside the specified tolerance.

## Fit a nonlinear curve and inspect convergence

Use 99 daily US case counts to estimate the amplitude, width parameter and center of a Gaussian, **a exp(−b(t − c)²)**. The original comparison followed both steepest descent and damped Gauss–Newton. The Python runner reproduces the latter. It forms the three-column analytical Jacobian, adds 0.01 to the diagonal of the approximate Hessian, then halves the trial step until it achieves Armijo decrease.

![Daily observations and fitted Gaussian on the same 99-day interval](assets/curve-fit.svg)

After 100 updates, the in-sample RMSE is **13,818.18 cases**. The sample ends on a rising trajectory. The fitted line tracks the broad rise, but the data shown here do not establish when the curve peaks. The historical trace below answers a different question. Its vertical axis measures progress toward the objective minimum during optimization.

![Historical objective-gap traces for damped Gauss–Newton and steepest descent](assets/original-convergence.png)

## Approach a constrained minimum

Minimize **(x + y)² − 10(x + y)** on the line **3x + y = 6**, inside the disk **x² + y² ≤ 5**, with **x ≥ 0**. Square the equality residual at every point. For each inequality, penalize only the amount by which the point violates it. At each penalty value, gradient descent with backtracking starts from the preceding solution.

| Penalty | Solution (x, y) | Absolute equality residual |
| ---: | --- | ---: |
| 0.01 | (2.09380, 2.56990) | 2.85129 |
| 0.1 | (1.67379, 2.15486) | 1.17623 |
| 1 | (1.44539, 1.82724) | 0.16341 |
| 10 | (1.42630, 1.73616) | 0.01505 |
| 100 | (1.42585, 1.72392) | 0.00147 |

The residual column measures distance from satisfying the *equation* in equation units. The final point still has a small disk violation. All table values, the curve RMSE and the weighted residuals come from the [three executable experiments](src/experiments.py).

## Getting started

```bash
python -m pip install -r requirements.txt
python src/experiments.py
```

The 99 daily observations are bundled as a plain-text file. The original data description credits Our World in Data.

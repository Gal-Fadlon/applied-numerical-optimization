# How residuals shape an optimization problem

## The problem

A least-squares solution can have a small total error while missing the one equation that matters. A fitted curve can converge while still missing the observations. A penalized minimum can have a good objective while sitting outside the feasible region. These three NumPy experiments make each distinction measurable.

Each experiment begins with a different definition of an acceptable answer. For the linear system, one named equation has an explicit tolerance even though all four equations enter the fit. For the time series, the output is a curve with only three parameters and its residuals have units of cases. For the constrained objective, an attractive point must also satisfy a line, a disk and a sign restriction. The input data, the rule for moving the parameters and the quantity used to judge the answer all change between these experiments.

The implementation puts one solver in each of three functions. The linear fit can be solved directly. The other two problems repeatedly propose a direction, try a full step and shorten it until the objective decreases sufficiently. Keeping the line search common makes it possible to see which behavior comes from the choice of objective or direction.

## Solver architecture and residual definitions

![Three numerical experiments showing a weighted matrix row, a damped curve-fitting step and a penalty path approaching a feasible set](assets/architecture.svg)

## Give one equation priority

Fit a four-equation system in three unknowns, then require the first equation to hold within an absolute residual of **0.001**. The solver multiplies that row and its target by the square root of the desired weight before calling least squares. This makes the first *squared* residual 1,000 times as expensive as any other. Its signed value moves from −0.60000000 at unit weight to **−0.00080741**, inside the specified tolerance.

### Which equation pays for the improvement?

With unknowns ordered as (x, y, z), the preferred row is **2x + y + 2z = 6**. The remaining three target values are 1, 5 and 2. At unit weight the direct solution is (1.7, 0.6, 0.7). Raising the preferred weight to 1,000 moves it to approximately (2.17244, 0.69218, 0.48106). Evaluating both solutions in the original, unscaled system gives the following signed residuals.

| Weight on first squared error | Row 1 | Row 2 | Row 3 | Row 4 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | −0.60000 | 0.20000 | ≈0 | 1.00000 |
| 1,000 | −0.00081 | 0.26914 | ≈0 | 1.34569 |

The gain on row 1 costs accuracy on rows 2 and 4. Scaling its coefficients *and* its target by √1,000 leaves the requested equation intact while changing its influence in the sum of squares. Scaling by 1,000 before squaring would give the row a weight of one million.

## Fit a nonlinear curve and inspect convergence

Use 99 daily US case counts to estimate the amplitude, width parameter and center of a Gaussian, **a exp(−b(t − c)²)**. The original comparison followed both steepest descent and damped Gauss–Newton. The Python runner reproduces the latter. It forms the three-column analytical Jacobian, adds 0.01 to the diagonal of the approximate Hessian, then halves the trial step until it achieves Armijo decrease.

![Daily observations and fitted Gaussian on the same 99-day interval](assets/curve-fit.svg)

After 100 updates, the in-sample RMSE is **13,818.18 cases**. The sample ends on a rising trajectory. The fitted line tracks the broad rise, but the data shown here do not establish when the curve peaks. The historical trace below answers a different question. Its vertical axis measures progress toward the objective minimum during optimization.

![Historical objective-gap traces for damped Gauss–Newton and steepest descent](assets/original-convergence.png)

### How the update is constructed

At each iterate, form a vector of 99 differences between the curve and the observations. Each row of the Jacobian contains the sensitivities of one day's estimate to amplitude, width and center. Multiplying its transpose by the residual vector produces the gradient. Gauss–Newton uses the three-by-three matrix JᵀJ to incorporate the different scales and couplings of the parameters. The diagonal damping term keeps the linear system solvable even when two columns of the Jacobian carry very similar information.

The solver starts at amplitude 1,000,000, width coefficient 0.001 and center day 110. A full step based on the local linearization can overshoot because changing the center and width also changes the shape of the Jacobian. Backtracking evaluates the *nonlinear* objective at each trial point before accepting it. The convergence trace describes the iterative solution of this fitting problem. An independent future interval would be needed to evaluate the curve as a forecast.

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

### A geometric check on the final point

On the line, substitute y = 6 − 3x into the disk inequality. This gives **10x² − 36x + 31 ≤ 0**, so the feasible segment runs between x = (18 − √14)/10 and x = (18 + √14)/10. Along it, x + y = 6 − 2x is below 5, where increasing the sum lowers the objective. The constrained minimum is therefore at the smaller root, approximately **(1.42583, 1.72250)**. This independent calculation gives the penalty path an endpoint against which to check the numerical solutions. The difference at μ = 100 is consistent with a finite penalty that still allows small violations.

## Results across the three objectives

| Question | Numerical check | Interpretation |
| --- | --- | --- |
| Did the preferred equation meet its tolerance? | 0.000807 < 0.001 | Row weighting met the requirement while moving other residuals. |
| How closely did the Gaussian track the observations? | 13,818.18 cases RMSE | The error is measured over the same 99 points used to fit the curve. |
| Where did the penalty sequence finish? | At μ = 100, x differs from the feasible optimum by about 0.00002 and y by about 0.00142. | A small finite-penalty error remains at the intersection of the line and the disk. |

## Getting started

```bash
python -m pip install -r requirements.txt
python src/experiments.py
```

The 99 daily observations are bundled as a plain-text file. The original data description credits Our World in Data.

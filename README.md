# Applied numerical optimization

Three small experiments expose what happens when a solver is asked to satisfy one equation more precisely, fit a nonlinear curve, or enforce a constraint through a penalty. The Python implementations reconstruct calculations preserved in the original reports. The metrics below come from running the packaged code.

![Observed US case counts and fitted curve across the 99-day sample](assets/curve-fit.svg)

| Experiment | Method | Reproduced result |
| --- | --- | --- |
| Weighted least squares | Increase the weight of the first row of an overdetermined system from 1 to 1,000. | Its absolute residual falls from 0.60 to 0.000807. |
| Nonlinear curve fitting | Fit a three-parameter Gaussian with an analytical Jacobian, damped Gauss–Newton steps and Armijo backtracking. | In-sample RMSE is 13,818 cases across 99 historical observations. |
| Equality and inequality constraints | Increase a quadratic penalty through five values and warm-start gradient descent at each stage. | Raising the penalty from 0.01 to 100 reduces the equality residual from 2.85 to 0.00147. |

## What the curves measure

The Gaussian fit minimizes squared error on the supplied historical series. Its RMSE describes interpolation over these observations. The earlier comparison below tracks objective gaps during optimization for damped Gauss–Newton and steepest descent. Those gaps measure numerical convergence; they do not estimate predictive error.

![Original convergence traces of Gauss–Newton and steepest descent](assets/original-convergence.png)

## Getting started

```bash
python -m pip install -r requirements.txt
python src/experiments.py
```

The 99 daily observations are bundled as a plain-text file. The original data description credits Our World in Data.

"""Three numerical experiments in weighting, nonlinear fitting and constraints."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def armijo(fn, x, value, gradient, direction):
    alpha = 1.0
    slope = gradient @ direction
    for _ in range(80):
        candidate = x + alpha * direction
        if fn(candidate) <= value + 1e-4 * alpha * slope:
            return candidate
        alpha *= 0.5
    raise RuntimeError("Line search failed")


def weighted_fit():
    matrix = np.array([[2, 1, 2], [1, -2, 1], [1, 2, 3], [1, 1, 1]])
    target = np.array([6, 1, 5, 2])
    for weight in [1, 1000]:
        scale = np.sqrt([weight, 1, 1, 1])
        solution = np.linalg.lstsq(matrix * scale[:, None], target * scale, rcond=None)[0]
        print(f'Weight {weight}, first residual {(matrix @ solution - target)[0]:.8f}')


def fit_curve():
    y = np.loadtxt(ROOT / 'observations/us-case-counts.txt')
    days = np.arange(1, len(y) + 1)
    def values(theta):
        a, b, c = theta
        with np.errstate(over='ignore', invalid='ignore'):
            return a * np.exp(-b * (days-c)**2)
    def loss(theta):
        with np.errstate(over='ignore'):
            return np.linalg.norm(values(theta)-y)**2 / 2
    theta = np.array([1e6, 0.001, 110.0])
    for _ in range(100):
        a, b, c = theta
        estimate = values(theta)
        jac = np.column_stack((estimate/a, -estimate*(days-c)**2, 2*b*(days-c)*estimate))
        gradient = jac.T @ (estimate-y)
        direction = np.linalg.solve(jac.T @ jac + 0.01*np.eye(3), -gradient)
        theta = armijo(loss, theta, loss(theta), gradient, direction)
    print(f'{len(y)} observations, in-sample RMSE {np.sqrt(2*loss(theta)/len(y)):.2f}')
    return days, y, values(theta)


def penalty_path():
    x = np.zeros(2)
    for mu in [0.01, 0.1, 1, 10, 100]:
        def objective(v):
            total = v.sum()
            h = 3*v[0] + v[1] - 6
            circle = max(v @ v - 5, 0)
            negative = min(v[0], 0)
            return total**2 - 10*total + mu*(h*h + circle*circle + negative*negative)
        for _ in range(20000):
            h = 3*x[0] + x[1] - 6
            gradient = (2*x.sum()-10)*np.ones(2) + 2*mu*(
                h*np.array([3, 1]) + max(x@x-5, 0)*2*x + np.array([min(x[0],0), 0]))
            if np.linalg.norm(gradient) < 1e-5:
                break
            x = armijo(objective, x, objective(x), gradient, -gradient)
        print(f'Penalty {mu:6.2f}, solution {x.round(5)}, equality residual {abs(3*x[0]+x[1]-6):.5f}')


if __name__ == '__main__':
    weighted_fit()
    fit_curve()
    penalty_path()

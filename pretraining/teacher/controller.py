import time
import numpy as np
from scipy.optimize import minimize
from analytical_model import predict, inertia_and_bias


class Allocator:
    def __init__(self, c):
        self.c = c
        self.last = None

    def solve(self, theta, omega):
        start = time.perf_counter()
        c = self.c
        desired = c.kp * (c.target - theta) - c.kd * omega
        inertia, bias = inertia_and_bias(c, theta, omega)
        target = inertia * desired + bias
        low = max(c.alpha_limits[0], -np.pi / 2 - theta)
        high = min(c.alpha_limits[1], np.pi / 2 - theta)
        bounds = [(low, high)] * 2 + ([(0, c.thrust_max)] * 2 if c.variable_thrust else [])

        def forces(x):
            return x[2:] if c.variable_thrust else np.full(2, c.thrust)

        def model(x):
            return predict(c, theta, omega, x[:2], forces(x))

        def margins(x):
            return model(x)[2:] - [c.min_wall, c.min_floor]

        def objective(x):
            return ((model(x)[0] - target) / (c.thrust * c.length)) ** 2

        seeds = [
            np.array([i, j] + ([c.thrust] * 2 if c.variable_thrust else []))
            for i, j in [
                (0.0, 0.0),
                (low, high),
                (high, low),
                ((low + high) / 2,) * 2,
                (low, low),
                (high, high),
            ]
        ]
        if self.last is not None:
            seeds.insert(0, self.last)
        record = dict(
            desired_acc=desired,
            desired_q=target,
            objective=np.nan,
            pred=np.full(4, np.nan),
            residual=np.full(6, np.nan),
            ok=False,
            attempts=0,
            message="empty angle intersection",
        )
        if low <= high and 0 < c.thrust <= c.thrust_max:
            lo, hi = np.array(bounds).T
            for seed in seeds:
                r = minimize(
                    objective,
                    np.clip(seed, lo, hi),
                    method="SLSQP",
                    bounds=bounds,
                    constraints=[dict(type="ineq", fun=margins)],
                    options=dict(ftol=1e-10, maxiter=80),
                )
                x = r.x
                residual = np.r_[margins(x), theta + x[:2] + np.pi / 2, np.pi / 2 - theta - x[:2]]
                record.update(
                    attempts=record["attempts"] + 1,
                    message=str(r.message),
                    residual=residual,
                    objective=r.fun,
                    pred=model(x),
                )
                if (
                    r.success
                    and np.all(np.isfinite(np.r_[x, residual, r.fun]))
                    and min(residual) >= -1e-7
                    and np.all(x >= lo - 1e-8)
                    and np.all(x <= hi + 1e-8)
                ):
                    self.last = x.copy()
                    record.update(ok=True, alpha=x[:2].copy(), force=forces(x).copy())
                    break
        record["solve_ms"] = (time.perf_counter() - start) * 1000
        return record

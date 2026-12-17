"""Parameter identification.

(i)  ols()            : linear least squares on the inverse-dynamics regressor.
(ii) fit_physical()   : the same torque residual, but parameterised by physical
                        quantities with bounds (positive masses, inertias,
                        armature, damping, friction), solved with
                        scipy.optimize.least_squares.
(iii) fit_rollout()   : trajectory matching through MuJoCo itself: multiple
                        short open-loop rollouts driven by the measured torque,
                        minimising joint-angle error (see rollout.py).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import least_squares

from .data import Trajectory
from .params import BASE_NAMES, L1, PhysParams
from .regressor import regressor


def stack(trajs: Sequence[Trajectory], decimate: int = 5, l1: float = L1):
    """Stack regressor rows and torques of all valid samples.

    Returns Y (2M, P), y (2M,), joint index (2M,) and trajectory index (2M,).
    """
    Ys, ys, js, ts = [], [], [], []
    for k, tr in enumerate(trajs):
        idx = np.flatnonzero(tr.valid)[::decimate]
        Y = regressor(tr.q[idx], tr.qd[idx], tr.qdd[idx], l1=l1)
        Ys.append(Y.reshape(-1, Y.shape[-1]))
        ys.append(tr.tau[idx].reshape(-1))
        js.append(np.tile([0, 1], len(idx)))
        ts.append(np.full(2 * len(idx), k))
    return np.vstack(Ys), np.concatenate(ys), np.concatenate(js), np.concatenate(ts)


def column_scaled_condition(Y: np.ndarray) -> float:
    s = np.linalg.norm(Y, axis=0)
    s[s == 0] = 1.0
    return float(np.linalg.cond(Y / s))


def ols(Y: np.ndarray, y: np.ndarray) -> dict:
    beta, *_ = np.linalg.lstsq(Y, y, rcond=None)
    r = y - Y @ beta
    dof = max(len(y) - Y.shape[1], 1)
    sigma2 = float(r @ r) / dof
    cov = sigma2 * np.linalg.pinv(Y.T @ Y)
    scale = np.linalg.norm(Y, axis=0)
    scale[scale == 0] = 1.0
    return {
        "beta": beta,
        "cov": cov,
        "std": np.sqrt(np.diag(cov)),
        "sigma": np.sqrt(sigma2),
        "cond": column_scaled_condition(Y),
        "singular_values": np.linalg.svd(Y / scale, compute_uv=False),
    }


def bootstrap_by_trajectory(
    trajs: Sequence[Trajectory], n_boot: int = 200, seed: int = 0, decimate: int = 5
) -> np.ndarray:
    """OLS estimates over trajectory-level bootstrap resamples, shape (n_boot, P).

    Samples within one trajectory are strongly correlated, so resampling whole
    trajectories gives a more honest spread than the textbook OLS covariance.
    """
    rng = np.random.default_rng(seed)
    parts = [stack([tr], decimate=decimate)[:2] for tr in trajs]
    out = np.empty((n_boot, len(BASE_NAMES)))
    for b in range(n_boot):
        pick = rng.integers(0, len(trajs), len(trajs))
        Y = np.vstack([parts[i][0] for i in pick])
        y = np.concatenate([parts[i][1] for i in pick])
        out[b] = np.linalg.lstsq(Y, y, rcond=None)[0]
    return out


# ----------------------------------------------------------------------------
# physically consistent fit
# ----------------------------------------------------------------------------

# Parameters optimised in fit_physical(). m1 and m2 are NOT identifiable from
# joint torques (see docs/MODEL.md); they are held fixed at the supplied
# values and arm1 is tied to arm2 (same motor model on both joints).
PHYS_FREE = ["c1y", "c1z", "I1", "c2y", "c2z", "I2", "arm2", "b1", "b2", "fc1", "fc2", "o1", "o2"]

PHYS_BOUNDS = {
    "c1y": (-0.1, 0.1),
    "c1z": (-0.4, 0.0),
    "I1": (1e-7, 0.05),
    "c2y": (-0.1, 0.1),
    "c2z": (-0.5, 0.0),
    "I2": (1e-7, 0.05),
    "arm2": (0.0, 0.02),
    "b1": (0.0, 1.0),
    "b2": (0.0, 1.0),
    "fc1": (0.0, 1.0),
    "fc2": (0.0, 1.0),
    "o1": (-0.5, 0.5),
    "o2": (-0.5, 0.5),
}


def _with(p0: PhysParams, x: np.ndarray, free: Sequence[str]) -> PhysParams:
    d = p0.as_dict()
    for k, v in zip(free, x, strict=True):
        d[k] = float(v)
    if "arm2" in free:
        d["arm1"] = d["arm2"]
    return PhysParams(**d)


def _x0_bounds(p0: PhysParams, free: Sequence[str], bounds: dict):
    lo = np.array([bounds[k][0] for k in free])
    hi = np.array([bounds[k][1] for k in free])
    x0 = np.clip(np.array([getattr(p0, k) for k in free]), lo, hi)
    # least_squares wants strictly interior starts
    span = hi - lo
    x0 = np.clip(x0, lo + 1e-6 * span, hi - 1e-6 * span)
    return x0, lo, hi


def fit_physical(
    Y: np.ndarray,
    y: np.ndarray,
    p0: PhysParams,
    free: Sequence[str] = PHYS_FREE,
    bounds: dict = PHYS_BOUNDS,
    l1: float = L1,
) -> tuple[PhysParams, dict]:
    x0, lo, hi = _x0_bounds(p0, free, bounds)

    def resid(x):
        return Y @ _with(p0, x, free).to_base(l1) - y

    sol = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac", method="trf")
    p = _with(p0, sol.x, free)
    tol = 1e-6 * (hi - lo) + 1e-9
    active = [
        k for k, v, a, b, e in zip(free, sol.x, lo, hi, tol, strict=True) if min(v - a, b - v) < e
    ]
    return p, {
        "cost": float(sol.cost),
        "nfev": int(sol.nfev),
        "active_bounds": active,
        "status": int(sol.status),
    }


# ----------------------------------------------------------------------------
# trajectory matching through MuJoCo
# ----------------------------------------------------------------------------

ROLLOUT_FREE = PHYS_FREE


def fit_rollout(
    sim,
    p0: PhysParams,
    free: Sequence[str] = ROLLOUT_FREE,
    bounds: dict = PHYS_BOUNDS,
    max_nfev: int = 40,
    verbose: int = 0,
) -> tuple[PhysParams, dict]:
    """Minimise rollout joint-angle error; `sim` is a rollout.WindowSim."""
    x0, lo, hi = _x0_bounds(p0, free, bounds)

    def resid(x):
        return sim.residual(_with(p0, x, free))

    r0 = resid(x0)
    sol = least_squares(
        resid,
        x0,
        bounds=(lo, hi),
        x_scale="jac",
        method="trf",
        diff_step=1e-3,
        max_nfev=max_nfev,
        verbose=verbose,
    )
    p = _with(p0, sol.x, free)
    return p, {
        "cost_initial": float(0.5 * r0 @ r0),
        "cost_final": float(sol.cost),
        "nfev": int(sol.nfev),
        "status": int(sol.status),
        "message": str(sol.message),
    }

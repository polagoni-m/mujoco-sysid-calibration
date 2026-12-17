"""Metrics for held-out validation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .data import Trajectory
from .regressor import predict


def torque_metrics(beta: np.ndarray, trajs: Sequence[Trajectory]) -> dict:
    """Torque RMSE and NRMSE per joint over the valid samples of `trajs`.

    NRMSE = RMSE / std(measured torque) on the same samples, so 1.0 means
    "no better than predicting the mean". Scored against the filtered
    measured torque (same filter as the regressor inputs) and, separately,
    against the unfiltered torque.
    """
    pred, meas, raw = [], [], []
    for tr in trajs:
        m = tr.valid
        pred.append(predict(beta, tr.q[m], tr.qd[m], tr.qdd[m]))
        meas.append(tr.tau[m])
        raw.append(tr.tau_raw[m])
    pred, meas, raw = (np.vstack(x) for x in (pred, meas, raw))
    out = {}
    for name, ref in (("filtered", meas), ("raw", raw)):
        rmse = np.sqrt(np.mean((pred - ref) ** 2, axis=0))
        std = ref.std(axis=0)
        out[name] = {
            "rmse": rmse.tolist(),
            "nrmse": (rmse / std).tolist(),
            "std_meas": std.tolist(),
        }
    out["n_samples"] = int(pred.shape[0])
    return out


def per_trajectory_torque_rmse(beta, trajs: Sequence[Trajectory]) -> dict[str, list[float]]:
    res = {}
    for tr in trajs:
        m = tr.valid
        p = predict(beta, tr.q[m], tr.qd[m], tr.qdd[m])
        res[tr.name] = np.sqrt(np.mean((p - tr.tau[m]) ** 2, axis=0)).tolist()
    return res


def replay_metrics(err: np.ndarray, dt: float, horizons: Sequence[float]) -> dict:
    """Summarise rollout angle errors err (B, H, 2) at several horizons.

    For each horizon T (<= window length) report, per joint, the RMS over
    windows of the angle error at time T, and the median absolute error.
    Diverged windows (NaN) count as failures and are reported separately.
    """
    out = {}
    for T in horizons:
        k = int(round(T / dt)) - 1
        if k >= err.shape[1]:
            continue
        e = err[:, k, :]
        finite = np.isfinite(e).all(axis=1)
        ef = e[finite]
        out[f"{T:g}"] = {
            "rms_rad": np.sqrt(np.mean(ef**2, axis=0)).tolist(),
            "median_abs_rad": np.median(np.abs(ef), axis=0).tolist(),
            "n_windows": int(e.shape[0]),
            "n_diverged": int((~finite).sum()),
        }
    return out

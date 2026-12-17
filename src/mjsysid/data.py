"""Loading and preprocessing of the recorded double-pendulum trajectories.

Each CSV of the dataset has the columns
time, pos_meas1, pos_meas2, vel_meas1, vel_meas2, pos_filt1, pos_filt2,
vel_filt1, vel_filt2, tau_con1, tau_con2, tau_fric1, tau_fric2, tau_meas1,
tau_meas2. We use time, pos_meas*, vel_meas* and tau_meas* (the torque the
motor controllers report). Sampling is irregular (nominally 2 ms, with
occasional longer gaps), so every trajectory is resampled to a uniform grid
before filtering and differentiation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

COL = {"t": 0, "q": [1, 2], "qd": [3, 4], "tau_cmd": [9, 10], "tau": [13, 14]}

DT = 0.002  # s, uniform grid used throughout (matches the MJCF timestep)
CUTOFF_HZ = 8.0  # low-pass cutoff for position and torque
FILTER_ORDER = 4
CLIP_LEVEL = 7.95  # N m; the logged torques saturate at +-8.00 N m
GUARD_S = 0.1  # s, samples this close to a clipped sample are discarded
EDGE_S = 0.25  # s, filter transients at both ends are discarded
GAP_S = 0.010  # s, raw sample gaps longer than this invalidate their surroundings


@dataclass
class Trajectory:
    name: str
    t: np.ndarray  # (N,)
    q: np.ndarray  # (N, 2) filtered positions
    qd: np.ndarray  # (N, 2) derivative of filtered positions
    qdd: np.ndarray  # (N, 2) second derivative of filtered positions
    tau: np.ndarray  # (N, 2) filtered measured torque
    tau_raw: np.ndarray  # (N, 2) measured torque, resampled but not filtered
    q_raw: np.ndarray  # (N, 2) measured position, resampled
    qd_meas: np.ndarray  # (N, 2) velocity reported by the motor, resampled
    valid: np.ndarray  # (N,) bool, usable for identification / scoring

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0])


def load_csv(path: Path | str) -> dict[str, np.ndarray]:
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    return {
        "t": d[:, COL["t"]],
        "q": d[:, COL["q"]],
        "qd": d[:, COL["qd"]],
        "tau": d[:, COL["tau"]],
        "tau_cmd": d[:, COL["tau_cmd"]],
    }


def lowpass(x: np.ndarray, dt: float = DT, cutoff: float = CUTOFF_HZ, order: int = FILTER_ORDER):
    sos = butter(order, cutoff, btype="low", fs=1.0 / dt, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def _dilate(mask_bad: np.ndarray, n: int) -> np.ndarray:
    if n <= 0 or not mask_bad.any():
        return mask_bad
    k = np.ones(2 * n + 1)
    return np.convolve(mask_bad.astype(float), k, mode="same") > 0


def preprocess(
    raw: dict[str, np.ndarray],
    name: str = "",
    dt: float = DT,
    cutoff: float = CUTOFF_HZ,
) -> Trajectory:
    t_raw = raw["t"]
    keep = np.concatenate([[True], np.diff(t_raw) > 0])  # drop duplicate stamps
    t_raw = t_raw[keep]
    t = np.arange(t_raw[0], t_raw[-1], dt)

    def interp(x):
        x = x[keep]
        return np.stack([np.interp(t, t_raw, x[:, j]) for j in range(x.shape[1])], axis=1)

    q_raw = interp(raw["q"])
    qd_meas = interp(raw["qd"])
    tau_raw = interp(raw["tau"])

    q = lowpass(q_raw, dt, cutoff)
    qd = np.gradient(q, dt, axis=0)
    qdd = np.gradient(qd, dt, axis=0)
    tau = lowpass(tau_raw, dt, cutoff)

    bad = np.zeros(t.shape, bool)
    clipped = (np.abs(tau_raw) >= CLIP_LEVEL).any(axis=1)
    bad |= _dilate(clipped, int(round(GUARD_S / dt)))
    gaps = np.where(np.diff(t_raw) > GAP_S)[0]
    for i in gaps:
        bad |= (t > t_raw[i] - GUARD_S) & (t < t_raw[i + 1] + GUARD_S)
    edge = int(round(EDGE_S / dt))
    bad[:edge] = True
    bad[-edge:] = True
    return Trajectory(name, t - t[0], q, qd, qdd, tau, tau_raw, q_raw, qd_meas, ~bad)


def load_trajectory(path: Path | str, **kw) -> Trajectory:
    path = Path(path)
    return preprocess(load_csv(path), name=path.stem, **kw)

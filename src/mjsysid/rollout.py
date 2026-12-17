"""Open-loop replay of recorded torques in MuJoCo over short windows.

A window starts from the (filtered) measured state at time t0, applies the
measured motor torque as actuator control for `horizon` seconds and records
the simulated joint angles. Comparing them with the measured angles is the
sim-vs-real replay test, and minimising that error over many windows is the
trajectory-matching calibration (multiple shooting with fixed, short
windows; a double pendulum is chaotic, so long single rollouts are not
informative).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy as np
from mujoco import rollout as mj_rollout

from .data import DT, Trajectory
from .model import apply_params
from .params import PhysParams

STATE_SPEC = mujoco.mjtState.mjSTATE_FULLPHYSICS


@dataclass
class Windows:
    q0: np.ndarray  # (B, 2)
    qd0: np.ndarray  # (B, 2)
    ctrl: np.ndarray  # (B, H, 2)
    q_meas: np.ndarray  # (B, H, 2) measured angle after each step
    traj: np.ndarray  # (B,) index into the trajectory list
    t0: np.ndarray  # (B,)


def make_windows(
    trajs: Sequence[Trajectory],
    horizon: float,
    stride: float,
    dt: float = DT,
    use_raw_position: bool = True,
) -> Windows:
    """Cut every trajectory into windows fully inside its valid region."""
    h = int(round(horizon / dt))
    s = max(int(round(stride / dt)), 1)
    q0, qd0, ctrl, qm, ti, t0 = [], [], [], [], [], []
    for k, tr in enumerate(trajs):
        n = len(tr.t)
        for i in range(0, n - h - 1, s):
            if not tr.valid[i : i + h + 1].all():
                continue
            q0.append(tr.q[i])
            qd0.append(tr.qd[i])
            ctrl.append(tr.tau[i : i + h])
            target = tr.q_raw if use_raw_position else tr.q
            qm.append(target[i + 1 : i + h + 1])
            ti.append(k)
            t0.append(tr.t[i])
    if not q0:
        raise ValueError("no valid windows")
    return Windows(
        np.array(q0), np.array(qd0), np.array(ctrl), np.array(qm), np.array(ti), np.array(t0)
    )


class WindowSim:
    """Batched MuJoCo rollouts of a fixed set of windows."""

    def __init__(self, model: mujoco.MjModel, windows: Windows, nthread: int | None = None):
        self.model = model
        self.w = windows
        nthread = nthread or min(8, os.cpu_count() or 1)
        self.datas = [mujoco.MjData(model) for _ in range(nthread)]
        self.nstate = mujoco.mj_stateSize(model, STATE_SPEC)
        d = mujoco.MjData(model)
        self.state0 = np.empty((len(windows.q0), self.nstate))
        for b in range(len(windows.q0)):
            mujoco.mj_resetData(model, d)
            d.qpos[:] = windows.q0[b]
            d.qvel[:] = windows.qd0[b]
            mujoco.mj_getState(model, d, self.state0[b], STATE_SPEC)
        self.qpos_slice = slice(1, 1 + model.nq)  # FULLPHYSICS = [time, qpos, qvel, ...]

    def simulate(self, p: PhysParams | None = None) -> np.ndarray:
        """Simulated joint angles, shape (B, H, 2)."""
        if p is not None:
            apply_params(self.model, p)
        state, _ = mj_rollout.rollout(self.model, self.datas, self.state0, self.w.ctrl)
        return state[:, :, self.qpos_slice]

    def errors(self, p: PhysParams | None = None) -> np.ndarray:
        return self.simulate(p) - self.w.q_meas

    def residual(self, p: PhysParams) -> np.ndarray:
        e = self.errors(p)
        e = np.nan_to_num(e, nan=10.0, posinf=10.0, neginf=-10.0)
        return e.reshape(-1) / np.sqrt(e.size)

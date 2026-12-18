"""MuJoCo side of the Simscape Multibody comparison.

1. Forward cross-check reference (no dataset needed): the MJCF with a given
   parameter set is driven by a fixed synthetic torque from a fixed initial
   state for 5 s. Three MuJoCo variants are written to
   results/simscape/crosscheck_mujoco.json for matlab/run_crosscheck.m:

   * "rk4_tanh":  RK4 at 0.1 ms, Coulomb friction as fc*tanh(qd/0.02) added
                  through MuJoCo's passive-force callback (frictionloss off).
                  This is the same friction law as the Simscape model, so it
                  isolates implementation differences.
   * "implicitfast_tanh": the MJCF's own integrator (implicitfast, 2 ms) with
                  the same tanh friction: isolates the integrator.
   * "p23_default": the MJCF exactly as P23 uses it (implicitfast, 2 ms,
                  Coulomb friction as MuJoCo frictionloss).

2. Wall-clock cost of the held-out replay in MuJoCo (needs the dataset and
   scripts/simscape_export.py): the 78 one-second test windows simulated with
   a plain single-thread mj_step loop and with P23's batched mujoco.rollout,
   written to results/simscape/timing_mujoco.json.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import mujoco
import numpy as np

from mjsysid.model import apply_params, load_model
from mjsysid.params import PhysParams
from mjsysid.regressor import COULOMB_VS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "simscape"
CACHE = ROOT / "results" / "cache" / "simscape"

DT_IN = 0.002  # s, input sample period
T_END = 5.0  # s
Q0 = [0.6, -0.4]
QD0 = [0.0, 0.5]
PARAM_SETS = ["nominal", "ls_physical", "rollout_0.5s"]
SAVE_EVERY = 5  # samples of 2 ms -> 10 ms output grid


def synthetic_torque(n: int) -> np.ndarray:
    """Deterministic multisine torque (N m), held over each 2 ms sample."""
    t = np.arange(n) * DT_IN
    return np.column_stack(
        [
            0.9 * np.sin(2 * np.pi * 0.4 * t) + 0.3 * np.sin(2 * np.pi * 1.3 * t + 1.0),
            0.5 * np.sin(2 * np.pi * 0.7 * t + 0.5) + 0.2 * np.sin(2 * np.pi * 1.9 * t),
        ]
    )


def simulate(p: PhysParams, tau: np.ndarray, variant: str) -> np.ndarray:
    """Joint angles at t = 2 ms, 4 ms, ..., shape (n, 2)."""
    m = apply_params(load_model(), p)
    fc = np.array([p.fc1, p.fc2])
    if variant == "p23_default":
        sub = 1
    else:
        m.dof_frictionloss[:] = 0.0
        if variant == "rk4_tanh":
            m.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
            m.opt.timestep = 1e-4
        sub = int(round(DT_IN / m.opt.timestep))

        def passive(model, data):
            data.qfrc_passive[:] -= fc * np.tanh(data.qvel / COULOMB_VS)

        mujoco.set_mjcb_passive(passive)
    try:
        d = mujoco.MjData(m)
        d.qpos[:] = Q0
        d.qvel[:] = QD0
        out = np.empty((len(tau), 2))
        for k in range(len(tau)):
            d.ctrl[:] = tau[k]
            for _ in range(sub):
                mujoco.mj_step(m, d)
            out[k] = d.qpos
    finally:
        mujoco.set_mjcb_passive(None)
    return out


def crosscheck() -> None:
    params = json.loads((ROOT / "results" / "params.json").read_text())
    n = int(round(T_END / DT_IN))
    tau = synthetic_torque(n)
    res = {
        "description": "MuJoCo reference trajectories for the Simscape forward cross-check",
        "mujoco": mujoco.__version__,
        "dt_input": DT_IN,
        "t_end": T_END,
        "q0": Q0,
        "qd0": QD0,
        "save_every": SAVE_EVERY,
        "coulomb_tanh_vs": COULOMB_VS,
        "tau": np.round(tau, 12).tolist(),
        "t": np.round(np.arange(1, n + 1)[SAVE_EVERY - 1 :: SAVE_EVERY] * DT_IN, 9).tolist(),
        "sets": {},
    }
    for name in PARAM_SETS:
        p = PhysParams(**params[name])
        res["sets"][name] = {"params": p.as_dict(), "q": {}}
        for variant in ("rk4_tanh", "implicitfast_tanh", "p23_default"):
            q = simulate(p, tau, variant)[SAVE_EVERY - 1 :: SAVE_EVERY]
            res["sets"][name]["q"][variant] = np.round(q, 12).tolist()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "crosscheck_mujoco.json").write_text(json.dumps(res) + "\n")
    print("wrote results/simscape/crosscheck_mujoco.json")


def timing() -> None:
    from scipy.io import loadmat

    from mjsysid.rollout import Windows, WindowSim

    w = loadmat(CACHE / "windows_test_1s.mat")
    params = json.loads((ROOT / "results" / "params.json").read_text())
    p = PhysParams(**params["ls_physical"])
    win = Windows(w["q0"], w["qd0"], w["ctrl"], w["q_meas"], w["traj"].ravel(), w["t0"].ravel())
    B, H = win.ctrl.shape[:2]
    sim_s = B * H * DT_IN
    m = apply_params(load_model(), p)
    d = mujoco.MjData(m)
    reps = 5
    t0 = time.perf_counter()
    for _ in range(reps):
        for b in range(B):
            mujoco.mj_resetData(m, d)
            d.qpos[:] = win.q0[b]
            d.qvel[:] = win.qd0[b]
            for k in range(H):
                d.ctrl[:] = win.ctrl[b, k]
                mujoco.mj_step(m, d)
    loop_s = (time.perf_counter() - t0) / reps
    ws = WindowSim(m, win)
    ws.simulate(p)
    t0 = time.perf_counter()
    for _ in range(reps):
        ws.simulate(p)
    batch_s = (time.perf_counter() - t0) / reps
    res = {
        "workload": f"{B} held-out windows x {H * DT_IN:g} s = {sim_s:g} simulated s",
        "n_windows": B,
        "simulated_s": sim_s,
        "repeats": reps,
        "mujoco": mujoco.__version__,
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "single_thread_mj_step": {
            "wall_s": loop_s,
            "wall_s_per_simulated_s": loop_s / sim_s,
        },
        "batched_rollout": {
            "threads": len(ws.datas),
            "wall_s": batch_s,
            "wall_s_per_simulated_s": batch_s / sim_s,
        },
    }
    (OUT / "timing_mujoco.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-timing", action="store_true")
    args = ap.parse_args()
    crosscheck()
    if not args.skip_timing:
        timing()


if __name__ == "__main__":
    main()

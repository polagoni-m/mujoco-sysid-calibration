import mujoco
import numpy as np

from mjsysid.data import Trajectory
from mjsysid.identify import fit_rollout
from mjsysid.model import apply_params, load_model
from mjsysid.params import PhysParams
from mjsysid.rollout import WindowSim, make_windows


def simulate_recording(p: PhysParams, rng, duration=6.0):
    """A 'recording' produced by MuJoCo itself with known parameters."""
    m = apply_params(load_model(), p)
    d = mujoco.MjData(m)
    n = int(duration / m.opt.timestep)
    t = np.arange(n) * m.opt.timestep
    tau = np.column_stack(
        [
            0.9 * np.sin(2 * np.pi * 0.4 * t) + 0.3 * np.sin(2 * np.pi * 1.3 * t + 1),
            0.5 * np.sin(2 * np.pi * 0.7 * t + 0.5) + 0.2 * rng.normal(size=n).cumsum() / 50,
        ]
    )
    q, qd = np.zeros((n, 2)), np.zeros((n, 2))
    for i in range(n):
        q[i], qd[i] = d.qpos, d.qvel
        d.ctrl[:] = tau[i]
        mujoco.mj_step(m, d)
    return Trajectory("sim", t, q, qd, np.zeros_like(q), tau, tau, q, qd, np.ones(n, bool))


def test_replay_with_true_parameters_is_exact(true_params, rng):
    tr = simulate_recording(true_params, rng)
    sim = WindowSim(
        load_model(), make_windows([tr], horizon=0.5, stride=0.5, use_raw_position=False)
    )
    err = sim.errors(true_params)
    assert np.abs(err).max() < 1e-9


def test_trajectory_matching_recovers_friction_and_armature(true_params, rng):
    tr = simulate_recording(true_params, rng)
    sim = WindowSim(load_model(), make_windows([tr], horizon=0.3, stride=0.15))
    start = PhysParams(
        **{
            **true_params.as_dict(),
            "b1": 0.0,
            "b2": 0.04,
            "fc1": 0.05,
            "fc2": 0.25,
            "arm1": 0.001,
            "arm2": 0.001,
        }
    )
    free = ["arm2", "b1", "b2", "fc1", "fc2"]
    p, info = fit_rollout(sim, start, free=free, max_nfev=60)
    assert info["cost_final"] < 1e-3 * info["cost_initial"]
    for k, tol in (("fc1", 0.01), ("fc2", 0.01), ("b1", 0.01), ("b2", 0.01), ("arm2", 3e-4)):
        assert abs(getattr(p, k) - getattr(true_params, k)) < tol, k

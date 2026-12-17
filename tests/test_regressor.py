import mujoco
import numpy as np

from mjsysid.model import apply_params, base_from_model, inverse_dynamics, load_model
from mjsysid.params import PhysParams, realize
from mjsysid.regressor import predict, regressor


def _states(rng, n=200):
    return (
        rng.uniform(-np.pi, np.pi, (n, 2)),
        rng.uniform(-8, 8, (n, 2)),
        rng.uniform(-40, 40, (n, 2)),
    )


def test_regressor_matches_mujoco_inverse_dynamics(true_params, rng):
    m = apply_params(load_model(), true_params)
    q, qd, qdd = _states(rng)
    tau_mj = inverse_dynamics(m, q, qd, qdd)
    tau_y = predict(base_from_model(m), q, qd, qdd)
    np.testing.assert_allclose(tau_y, tau_mj, atol=1e-10)


def test_regressor_matches_mujoco_forward_dynamics(true_params, rng):
    """Apply the regressor torque as ctrl; MuJoCo must produce the same qacc.

    Friction loss is switched off here because MuJoCo treats it as a soft
    constraint (checked separately in test_rollout.py).
    """
    p = PhysParams(**{**true_params.as_dict(), "fc1": 0.0, "fc2": 0.0})
    m = apply_params(load_model(), p)
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER  # qacc is integrator independent
    d = mujoco.MjData(m)
    beta = base_from_model(m)
    q, qd, qdd = _states(rng, 50)
    for i in range(len(q)):
        d.qpos[:], d.qvel[:] = q[i], qd[i]
        d.ctrl[:] = predict(beta, q[i : i + 1], qd[i : i + 1], qdd[i : i + 1])[0]
        mujoco.mj_forward(m, d)
        np.testing.assert_allclose(d.qacc, qdd[i], rtol=1e-8, atol=1e-8)


def test_regressor_shape_and_static_gravity(true_params):
    Y = regressor(np.zeros((3, 2)), np.zeros((3, 2)), np.zeros((3, 2)))
    assert Y.shape == (3, 2, 13)
    # hanging straight down with no motion: only the offsets remain
    tau = Y @ true_params.to_base()
    expected = -np.array([true_params.o1, true_params.o2]) + 9.81 * np.array(
        [
            true_params.m1 * true_params.c1y + true_params.m2 * true_params.c2y,
            true_params.m2 * true_params.c2y,
        ]
    )
    np.testing.assert_allclose(tau, np.tile(expected, (3, 1)), atol=1e-12)


def test_realize_reproduces_base_parameters(true_params):
    beta = true_params.to_base()
    p, _ = realize(beta, m1=0.5, m2=0.5, arm1=true_params.arm1)
    assert p.violations() == []
    np.testing.assert_allclose(p.to_base(), beta, atol=1e-6)

import numpy as np

from mjsysid.data import Trajectory, load_csv, preprocess
from mjsysid.identify import bootstrap_by_trajectory, fit_physical, ols, stack
from mjsysid.model import apply_params, inverse_dynamics, load_model
from mjsysid.params import BASE_NAMES, nominal


def multisine(rng, t, n_harm=5, w0=2 * np.pi * 0.15, amp=0.6):
    """Joint trajectory with analytic derivatives (finite Fourier series)."""
    q = np.zeros((len(t), 2))
    qd = np.zeros_like(q)
    qdd = np.zeros_like(q)
    for j in range(2):
        for k in range(1, n_harm + 1):
            a, b = rng.normal(0, amp / k, 2)
            w = k * w0
            q[:, j] += a * np.sin(w * t) + b * np.cos(w * t)
            qd[:, j] += w * (a * np.cos(w * t) - b * np.sin(w * t))
            qdd[:, j] += -(w**2) * (a * np.sin(w * t) + b * np.cos(w * t))
    return q, qd, qdd


def synthetic_set(true_params, rng, n_traj=6, noise=0.02, duration=8.0, dt=0.01):
    m = apply_params(load_model(), true_params)
    out = []
    for k in range(n_traj):
        t = np.arange(0, duration, dt)
        q, qd, qdd = multisine(rng, t)
        tau = inverse_dynamics(m, q, qd, qdd) + rng.normal(0, noise, q.shape)
        out.append(Trajectory(f"syn{k}", t, q, qd, qdd, tau, tau, q, qd, np.ones(len(t), bool)))
    return out


def test_ols_recovers_known_base_parameters(true_params, rng):
    trajs = synthetic_set(true_params, rng)
    Y, y, _, _ = stack(trajs, decimate=1)
    r = ols(Y, y)
    truth = true_params.to_base()
    for i, name in enumerate(BASE_NAMES):
        assert abs(r["beta"][i] - truth[i]) < 5 * r["std"][i] + 1e-4, name
    assert r["cond"] < 50


def test_physical_fit_is_consistent_and_accurate(true_params, rng):
    trajs = synthetic_set(true_params, rng)
    Y, y, _, _ = stack(trajs, decimate=1)
    p0 = nominal()
    p0.m1, p0.m2 = true_params.m1, true_params.m2  # unidentifiable: given
    p, info = fit_physical(Y, y, p0)
    assert p.violations() == []
    np.testing.assert_allclose(p.to_base(), true_params.to_base(), atol=3e-3)
    assert info["status"] > 0


def test_bootstrap_spread_covers_truth(true_params, rng):
    trajs = synthetic_set(true_params, rng, n_traj=6)
    boots = bootstrap_by_trajectory(trajs, n_boot=40, seed=0, decimate=2)
    lo, hi = np.percentile(boots, [0.5, 99.5], axis=0)
    truth = true_params.to_base()
    inside = (truth >= lo - 1e-3) & (truth <= hi + 1e-3)
    assert inside.mean() > 0.8


def test_preprocessing_recovers_derivatives_from_irregular_samples(tmp_path, rng):
    # 2 ms nominal sampling with jitter and a few gaps, like the real logs
    t = np.cumsum(np.r_[0.0, 0.002 + rng.uniform(0, 0.0005, 4999)])
    w = 2 * np.pi * 0.7
    q = np.column_stack([0.8 * np.sin(w * t), 0.5 * np.cos(w * t)])
    tau = np.column_stack([np.sin(t), np.cos(t)])
    rows = np.zeros((len(t), 15))
    rows[:, 0] = t
    rows[:, [1, 2]] = q + rng.normal(0, 2e-4, q.shape)
    rows[:, [13, 14]] = tau
    path = tmp_path / "syn.csv"
    np.savetxt(path, rows, delimiter=",", header="h" * 15, comments="")
    tr = preprocess(load_csv(path), name="syn")
    m = tr.valid
    qdd_true = -(w**2) * np.column_stack([0.8 * np.sin(w * tr.t), 0.5 * np.cos(w * tr.t)])
    err = np.abs(tr.qdd[m] - qdd_true[m]).max()
    assert err < 0.05 * np.abs(qdd_true).max()


def test_clipped_torque_samples_are_masked(tmp_path):
    t = np.arange(0, 4, 0.002)
    rows = np.zeros((len(t), 15))
    rows[:, 0] = t
    rows[1000:1010, 13] = 8.0
    path = tmp_path / "clip.csv"
    np.savetxt(path, rows, delimiter=",", header="h" * 15, comments="")
    tr = preprocess(load_csv(path))
    assert not tr.valid[995:1015].any()
    assert tr.valid[1200:1300].all()

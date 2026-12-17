"""Inverse-dynamics regressor of the planar 2R pendulum: tau = Y(q, qd, qdd) @ beta.

Derived by hand from the Lagrangian of models/double_pendulum.xml (see
docs/MODEL.md). With s2 = sin q2, c2 = cos q2, q12 = q1 + q2 and

    k(q2)  = -l1 (X2 s2 + Z2 c2)       (link coupling term of the mass matrix)
    k'(q2) = -l1 (X2 c2 - Z2 s2)       (its derivative)

the rigid-body part reads

    M = [[J1 + J2 + 2k, J2 + k], [J2 + k, J2 + a2]]
    tau1 = M[0] qdd + k' (2 qd1 qd2 + qd2^2) + g (X1 c1 - Z1 s1 + X2 c12 - Z2 s12)
    tau2 = M[1] qdd - k' qd1^2               + g (X2 c12 - Z2 s12)

plus friction b_i qd_i + fc_i tanh(qd_i / v_s) and an actuator offset: the
measured motor torque equals the generalized force minus o_i (o_i is what the
MuJoCo actuator adds as biasprm[0]).
"""

from __future__ import annotations

import numpy as np

from .params import BASE_NAMES, GRAVITY, L1

COULOMB_VS = 0.02  # rad/s, width of the tanh used to smooth sign(qd)


def regressor(
    q: np.ndarray,
    qd: np.ndarray,
    qdd: np.ndarray,
    l1: float = L1,
    g: float = GRAVITY,
    v_s: float = COULOMB_VS,
) -> np.ndarray:
    """Return Y with shape (N, 2, len(BASE_NAMES)) for N samples."""
    q = np.atleast_2d(q)
    qd = np.atleast_2d(qd)
    qdd = np.atleast_2d(qdd)
    n = q.shape[0]
    q1, q2 = q[:, 0], q[:, 1]
    v1, v2 = qd[:, 0], qd[:, 1]
    a1, a2 = qdd[:, 0], qdd[:, 1]
    s1, c1 = np.sin(q1), np.cos(q1)
    s2, c2 = np.sin(q2), np.cos(q2)
    s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)

    # partial derivatives of k and k' with respect to X2 and Z2
    k_x, k_z = -l1 * s2, -l1 * c2
    kp_x, kp_z = -l1 * c2, l1 * s2
    cor1 = 2.0 * v1 * v2 + v2**2
    cor2 = -(v1**2)

    Y = np.zeros((n, 2, len(BASE_NAMES)))
    col = {name: i for i, name in enumerate(BASE_NAMES)}
    # row 1 (shoulder)
    Y[:, 0, col["J1"]] = a1
    Y[:, 0, col["X1"]] = g * c1
    Y[:, 0, col["Z1"]] = -g * s1
    Y[:, 0, col["J2"]] = a1 + a2
    Y[:, 0, col["X2"]] = k_x * (2 * a1 + a2) + kp_x * cor1 + g * c12
    Y[:, 0, col["Z2"]] = k_z * (2 * a1 + a2) + kp_z * cor1 - g * s12
    Y[:, 0, col["b1"]] = v1
    Y[:, 0, col["fc1"]] = np.tanh(v1 / v_s)
    Y[:, 0, col["o1"]] = -1.0
    # row 2 (elbow)
    Y[:, 1, col["J2"]] = a1 + a2
    Y[:, 1, col["X2"]] = k_x * a1 + kp_x * cor2 + g * c12
    Y[:, 1, col["Z2"]] = k_z * a1 + kp_z * cor2 - g * s12
    Y[:, 1, col["a2"]] = a2
    Y[:, 1, col["b2"]] = v2
    Y[:, 1, col["fc2"]] = np.tanh(v2 / v_s)
    Y[:, 1, col["o2"]] = -1.0
    return Y


def predict(beta: np.ndarray, q, qd, qdd, **kw) -> np.ndarray:
    """Predicted measured motor torque, shape (N, 2)."""
    return regressor(q, qd, qdd, **kw) @ np.asarray(beta)

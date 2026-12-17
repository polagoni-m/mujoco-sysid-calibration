"""Physical and base (identifiable) parameter sets for the planar 2R pendulum.

Physical parameters are what the MJCF stores (masses, centre-of-mass offsets,
rotational inertia about the COM, armature, damping, friction loss, actuator
torque offset). Base parameters are the linear combinations of those that the
joint torques actually depend on; only these can be identified from
(q, qd, qdd, tau) data.

Frame convention (matches models/double_pendulum.xml): both hinges rotate
about +x, links hang along -z at q = 0, the elbow sits at (0, 0, -l1) in the
link1 frame. A COM offset is written as (cy, cz) in the y-z plane of its link.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import numpy as np

L1 = 0.2  # m, elbow position along link1 (design C.0 drawing value)
L2 = 0.3  # m, end-weight position along link2 (only used for visuals)
GRAVITY = 9.81  # m/s^2

BASE_NAMES = [
    "J1",  # I1c + m1|c1|^2 + m2*l1^2 + armature1   [kg m^2]
    "X1",  # m1*c1y                                   [kg m]
    "Z1",  # m1*c1z - m2*l1                           [kg m]
    "J2",  # I2c + m2|c2|^2  (link2 inertia about the elbow axis)
    "X2",  # m2*c2y
    "Z2",  # m2*c2z
    "a2",  # armature of the elbow joint
    "b1",  # viscous damping [N m s/rad]
    "b2",
    "fc1",  # Coulomb friction level [N m]
    "fc2",
    "o1",  # actuator torque offset [N m] (MuJoCo actuator biasprm[0])
    "o2",
]

INERTIAL_BASE = BASE_NAMES[:7]


@dataclass
class PhysParams:
    m1: float = 0.485
    c1y: float = 0.0
    c1z: float = -L1
    I1: float = 1e-6  # rotational inertia of link1 about its COM, x axis
    m2: float = 0.5
    c2y: float = 0.0
    c2z: float = -L2
    I2: float = 1e-6
    arm1: float = 0.0
    arm2: float = 0.0
    b1: float = 0.0
    b2: float = 0.0
    fc1: float = 0.0
    fc2: float = 0.0
    o1: float = 0.0
    o2: float = 0.0

    @classmethod
    def names(cls) -> list[str]:
        return [f.name for f in fields(cls)]

    def as_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}

    def to_base(self, l1: float = L1) -> np.ndarray:
        return np.array(
            [
                self.I1 + self.m1 * (self.c1y**2 + self.c1z**2) + self.m2 * l1**2 + self.arm1,
                self.m1 * self.c1y,
                self.m1 * self.c1z - self.m2 * l1,
                self.I2 + self.m2 * (self.c2y**2 + self.c2z**2),
                self.m2 * self.c2y,
                self.m2 * self.c2z,
                self.arm2,
                self.b1,
                self.b2,
                self.fc1,
                self.fc2,
                self.o1,
                self.o2,
            ]
        )

    def violations(self, tol: float = 0.0) -> list[str]:
        """Return the list of violated physical-consistency conditions."""
        out = []
        for k in ("m1", "m2"):
            if getattr(self, k) <= 0:
                out.append(f"{k} <= 0")
        for k in ("I1", "I2", "arm1", "arm2", "b1", "b2", "fc1", "fc2"):
            if getattr(self, k) < -tol:
                out.append(f"{k} < 0")
        return out


def nominal() -> PhysParams:
    """Bill-of-materials model: two point masses, no friction, no rotor inertia."""
    return PhysParams()


def realize(
    beta: np.ndarray,
    m1: float = 0.6,
    m2: float = 0.6,
    arm1: float | None = None,
    l1: float = L1,
    inertia_floor: float = 1e-7,
) -> tuple[PhysParams, dict]:
    """Map a base-parameter vector to one physical parameter set.

    m1, m2 and the split of J1 into link inertia and shoulder armature are not
    identifiable. They are chosen here: arm1 defaults to a2 (both joints use
    the same motor model), and m2 is raised if needed so that link2 has a
    non-negative COM inertia, m1 is raised if link1 would otherwise get a
    negative one. Returns the parameters and a dict describing the choices.
    """
    b = dict(zip(BASE_NAMES, np.asarray(beta, dtype=float), strict=True))
    if arm1 is None:
        arm1 = max(b["a2"], 0.0)
    notes = {"m1_requested": m1, "m2_requested": m2, "arm1": arm1}
    # link2: I2c = J2 - (X2^2 + Z2^2)/m2 >= 0  ->  m2 >= (X2^2+Z2^2)/J2
    h2 = b["X2"] ** 2 + b["Z2"] ** 2
    if b["J2"] <= 0:
        raise ValueError("J2 <= 0: base parameters are not physically realizable")
    m2_min = h2 / b["J2"]
    if m2 < m2_min * 1.001:
        m2 = m2_min * 1.001
    # link1: I1c = J1 - arm1 - m2 l1^2 - (X1^2 + (Z1 + m2 l1)^2)/m1 >= 0
    h1 = b["X1"] ** 2 + (b["Z1"] + m2 * l1) ** 2
    room = b["J1"] - arm1 - m2 * l1**2
    if room <= 0:
        raise ValueError("J1 too small for the chosen m2/armature: not realizable")
    if h1 / m1 > room:
        m1 = h1 / room * 1.001
    notes.update({"m1": m1, "m2": m2, "m2_min_for_feasibility": m2_min})
    p = PhysParams(
        m1=m1,
        c1y=b["X1"] / m1,
        c1z=(b["Z1"] + m2 * l1) / m1,
        I1=max(room - h1 / m1, inertia_floor),
        m2=m2,
        c2y=b["X2"] / m2,
        c2z=b["Z2"] / m2,
        I2=max(b["J2"] - h2 / m2, inertia_floor),
        arm1=arm1,
        arm2=max(b["a2"], 0.0),
        b1=max(b["b1"], 0.0),
        b2=max(b["b2"], 0.0),
        fc1=max(b["fc1"], 0.0),
        fc2=max(b["fc2"], 0.0),
        o1=b["o1"],
        o2=b["o2"],
    )
    return p, notes


def from_dfki_yaml(d: dict) -> np.ndarray:
    """Base parameters equivalent to a DFKI double_pendulum model_parameters.yml.

    Their manipulator equation (docs/dynamics.rst of the dataset repo) uses
    link inertias about the joint axes (I1, I2), COM distances r1, r2 along the
    links, rotor inertia Ir with gear ratio gr, viscous b and Coulomb cf with
    cf*atan(100*qd). Mapping:
      J1 = I1 + m2 l1^2 + (gr^2 + 1) Ir,  J2 = I2,  a2 = gr^2 Ir,
      Z1 = -(m1 r1 + m2 l1),  Z2 = -m2 r2,  X1 = X2 = 0,
      fc = cf * pi/2 (the saturation level of cf*atan(100 qd)).
    The off-diagonal -gr*Ir rotor coupling of their mass matrix has no
    counterpart in this model and is dropped (|gr*Ir| ~ 6e-4 kg m^2).
    """
    gr, ir, l1 = d["gr"], d["Ir"], d["l1"]
    return np.array(
        [
            d["I1"] + d["m2"] * l1**2 + (gr**2 + 1.0) * ir,
            0.0,
            -(d["m1"] * d["r1"] + d["m2"] * l1),
            d["I2"],
            0.0,
            -d["m2"] * d["r2"],
            gr**2 * ir,
            d["b1"],
            d["b2"],
            d["cf1"] * np.pi / 2,
            d["cf2"] * np.pi / 2,
            0.0,
            0.0,
        ]
    )

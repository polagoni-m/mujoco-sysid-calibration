"""Load the hand-written MJCF, push parameter sets into it, write calibrated XML."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from .params import BASE_NAMES, L1, PhysParams
from .regressor import COULOMB_VS

REPO = Path(__file__).resolve().parents[2]
MODEL_PATH = REPO / "models" / "double_pendulum.xml"
INERTIA_FLOOR = 1e-7  # MuJoCo needs strictly positive principal inertias


def load_model(path: Path | str = MODEL_PATH) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(path))


def _ids(model: mujoco.MjModel) -> dict[str, int]:
    return {
        "link1": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link1"),
        "link2": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link2"),
    }


def _inertia_vec(i_x: float) -> np.ndarray:
    # Only rotation about x matters for this planar robot. Iyy = Izz = Ixx
    # keeps the triangle inequalities satisfied.
    v = max(i_x, INERTIA_FLOOR)
    return np.array([v, v, v])


def apply_params(model: mujoco.MjModel, p: PhysParams) -> mujoco.MjModel:
    """Write a physical parameter set into a compiled MjModel in place."""
    ids = _ids(model)
    for link, m, cy, cz, i_x in (
        ("link1", p.m1, p.c1y, p.c1z, p.I1),
        ("link2", p.m2, p.c2y, p.c2z, p.I2),
    ):
        b = ids[link]
        model.body_mass[b] = m
        model.body_ipos[b] = [0.0, cy, cz]
        model.body_iquat[b] = [1.0, 0.0, 0.0, 0.0]
        model.body_inertia[b] = _inertia_vec(i_x)
    model.dof_armature[:] = [p.arm1, p.arm2]
    model.dof_damping[:] = [p.b1, p.b2]
    model.dof_frictionloss[:] = [p.fc1, p.fc2]
    model.actuator_biasprm[:, 0] = [p.o1, p.o2]
    model.actuator_gainprm[:, 0] = 1.0
    return model


def params_from_model(model: mujoco.MjModel) -> PhysParams:
    ids = _ids(model)
    b1, b2 = ids["link1"], ids["link2"]
    return PhysParams(
        m1=float(model.body_mass[b1]),
        c1y=float(model.body_ipos[b1][1]),
        c1z=float(model.body_ipos[b1][2]),
        I1=float(model.body_inertia[b1][0]),
        m2=float(model.body_mass[b2]),
        c2y=float(model.body_ipos[b2][1]),
        c2z=float(model.body_ipos[b2][2]),
        I2=float(model.body_inertia[b2][0]),
        arm1=float(model.dof_armature[0]),
        arm2=float(model.dof_armature[1]),
        b1=float(model.dof_damping[0]),
        b2=float(model.dof_damping[1]),
        fc1=float(model.dof_frictionloss[0]),
        fc2=float(model.dof_frictionloss[1]),
        o1=float(model.actuator_biasprm[0, 0]),
        o2=float(model.actuator_biasprm[1, 0]),
    )


def base_from_model(model: mujoco.MjModel) -> np.ndarray:
    """Base parameters implied by a compiled model (elbow offset read from the model)."""
    l1 = -float(model.body_pos[_ids(model)["link2"]][2])
    return params_from_model(model).to_base(l1=l1)


def inverse_dynamics(model: mujoco.MjModel, q, qd, qdd, v_s: float = COULOMB_VS) -> np.ndarray:
    """Motor torque that MuJoCo needs to realise (q, qd, qdd), shape (N, 2).

    Uses mj_inverse for the rigid body + armature + damping part. MuJoCo's
    frictionloss is a soft constraint whose force in inverse mode depends on
    solver settings, so it is switched off for this call and the Coulomb term
    fc*tanh(qd/v_s) is added explicitly, as in the regressor. The actuator
    offset o is subtracted because the actuator adds it on top of ctrl.
    """
    q, qd, qdd = (np.atleast_2d(x) for x in (q, qd, qdd))
    fl = model.dof_frictionloss.copy()
    model.dof_frictionloss[:] = 0.0
    data = mujoco.MjData(model)
    out = np.empty((q.shape[0], model.nv))
    try:
        for i in range(q.shape[0]):
            data.qpos[:] = q[i]
            data.qvel[:] = qd[i]
            data.qacc[:] = qdd[i]
            mujoco.mj_inverse(model, data)
            out[i] = data.qfrc_inverse
    finally:
        model.dof_frictionloss[:] = fl
    out += fl * np.tanh(qd / v_s)
    out -= model.actuator_biasprm[:, 0]
    return out


def _fmt(x: float) -> str:
    return f"{x:.6g}"


def write_xml(
    p: PhysParams,
    out_path: Path | str,
    header: str,
    template: Path | str = MODEL_PATH,
) -> Path:
    """Write a copy of the hand-written MJCF with parameters replaced."""
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    tree = ET.parse(str(template), parser=parser)
    root = tree.getroot()
    bodies = {b.get("name"): b for b in root.iter("body")}
    for link, m, cy, cz, i_x in (
        ("link1", p.m1, p.c1y, p.c1z, p.I1),
        ("link2", p.m2, p.c2y, p.c2z, p.I2),
    ):
        inert = bodies[link].find("inertial")
        inert.set("mass", _fmt(m))
        inert.set("pos", f"0 {_fmt(cy)} {_fmt(cz)}")
        v = _fmt(max(i_x, INERTIA_FLOOR))
        inert.set("diaginertia", f"{v} {v} {v}")
    joints = {j.get("name"): j for j in root.iter("joint")}
    for name, arm, damp, fl in (
        ("shoulder", p.arm1, p.b1, p.fc1),
        ("elbow", p.arm2, p.b2, p.fc2),
    ):
        joints[name].set("armature", _fmt(arm))
        joints[name].set("damping", _fmt(damp))
        joints[name].set("frictionloss", _fmt(fl))
    acts = {a.get("name"): a for a in root.iter("general")}
    acts["shoulder_tau"].set("biasprm", f"{_fmt(p.o1)} 0 0")
    acts["elbow_tau"].set("biasprm", f"{_fmt(p.o2)} 0 0")
    root.insert(0, ET.Comment(" " + header.strip() + " "))
    ET.indent(tree, space="  ")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(out_path), encoding="unicode", xml_declaration=False)
    return out_path


__all__ = [
    "BASE_NAMES",
    "L1",
    "MODEL_PATH",
    "apply_params",
    "base_from_model",
    "inverse_dynamics",
    "load_model",
    "params_from_model",
    "write_xml",
]

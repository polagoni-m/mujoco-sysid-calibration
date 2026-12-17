import mujoco
import numpy as np

from mjsysid.model import MODEL_PATH, apply_params, load_model, params_from_model, write_xml
from mjsysid.params import nominal


def test_mjcf_loads_and_has_expected_structure():
    m = load_model()
    assert (m.nq, m.nv, m.nu, m.nbody) == (2, 2, 2, 3)
    assert m.opt.timestep == 0.002
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]
    assert names == ["shoulder", "elbow"]
    np.testing.assert_allclose(m.jnt_axis, [[1, 0, 0], [1, 0, 0]])


def test_file_holds_the_nominal_parameters():
    p = params_from_model(load_model())
    for k, v in nominal().as_dict().items():
        assert abs(getattr(p, k) - v) < 1e-9, k


def test_hanging_rest_is_an_equilibrium():
    m = load_model()
    d = mujoco.MjData(m)
    mujoco.mj_step(m, d, nstep=500)
    assert np.abs(d.qpos).max() < 1e-9


def test_write_xml_roundtrip(tmp_path, true_params):
    out = write_xml(true_params, tmp_path / "cal.xml", header="test")
    p = params_from_model(load_model(out))
    for k, v in true_params.as_dict().items():
        assert abs(getattr(p, k) - v) <= 1e-5 * max(1.0, abs(v)), k
    assert "test" in out.read_text()
    assert MODEL_PATH.exists()


def test_apply_params_changes_the_simulation(true_params):
    m = load_model()
    d = mujoco.MjData(m)
    d.qpos[:] = [0.5, -0.3]
    mujoco.mj_forward(m, d)
    acc_nominal = d.qacc.copy()
    apply_params(m, true_params)
    mujoco.mj_forward(m, d)
    assert np.abs(d.qacc - acc_nominal).max() > 0.1

import numpy as np
import pytest

from mjsysid.params import PhysParams


@pytest.fixture
def true_params() -> PhysParams:
    """A physically valid parameter set that differs clearly from the nominal one."""
    return PhysParams(
        m1=0.65,
        c1y=0.004,
        c1z=-0.185,
        I1=0.004,
        m2=0.62,
        c2y=-0.006,
        c2z=-0.29,
        I2=0.002,
        arm1=0.0035,
        arm2=0.0035,
        b1=0.02,
        b2=0.01,
        fc1=0.15,
        fc2=0.12,
        o1=0.03,
        o2=-0.02,
    )


@pytest.fixture
def rng():
    return np.random.default_rng(1234)

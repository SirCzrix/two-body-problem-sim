import numpy as np
import pytest

import src.constants as const
from src.integrators import RK4
from src.models import AstralBody
from src.physics import CentralGravity, CompositeForceModel, ZonalHarmonicsPerturbation


@pytest.fixture
def iss_satellite() -> AstralBody:
    r = 6778137.0
    v1 = np.sqrt(const.EARTH_MU / r)
    state = np.array([r, 0.0, 0.0, 0.0, v1, 0.0])
    return AstralBody.from_state(state, CentralGravity(), RK4())


def test_radius(iss_satellite):
    r = 6778137.0
    t = 0.0
    T = 2 * np.pi * np.sqrt(r**3 / const.EARTH_MU)
    h = T / 5554
    for _ in range(5554):
        iss_satellite.step(t, h)
        t += h
    assert np.linalg.norm(iss_satellite.radius) == pytest.approx(r, rel=1e-7)


def test_low_orbit(iss_satellite):  # ISS
    r = 6778137.0
    t = 0.0
    T = 2 * np.pi * np.sqrt(r**3 / const.EARTH_MU)
    h = T / 5554
    v1 = np.sqrt(const.EARTH_MU / r)
    for _ in range(5554):
        iss_satellite.step(t, h)
        t += h
    assert iss_satellite.get_state() == pytest.approx(
        np.array([r, 0.0, 0.0, 0.0, v1, 0.0]), rel=1e-7, abs=1e-5
    )


def test_energy_conservation(iss_satellite):
    r = 6778137.0
    t = 0.0
    T = 2 * np.pi * np.sqrt(r**3 / const.EARTH_MU)
    h = T / 5554
    e_start = (iss_satellite.speed**2) / 2 - const.EARTH_MU / iss_satellite.radius
    for _ in range(5554):
        iss_satellite.step(t, h)
        t += h
    e_end = (iss_satellite.speed**2) / 2 - const.EARTH_MU / iss_satellite.radius
    assert e_start == pytest.approx(e_end, rel=1e-10)


@pytest.mark.parametrize("invalid_n", [1, 5, -1])
def test_zonal_harmonics_invalid_n(invalid_n):
    with pytest.raises(ValueError):
        ZonalHarmonicsPerturbation(invalid_n)


def test_zonal_harmonics_wrong_size():
    invalid = np.zeros((3,))
    with pytest.raises(ValueError):
        ZonalHarmonicsPerturbation(2, invalid)


def test_composite_force_model_empty():
    with pytest.raises(ValueError):
        CompositeForceModel([])


def test_zonal_harmonics_perturbation_equator():
    tmp = ZonalHarmonicsPerturbation(2)
    state = np.array([const.EARTH_RADIUS_E, 0, 0, 0, 0, 0])
    assert tmp.calc_acceleration(0, state) == pytest.approx(
        [-3 / 2 * const.EARTH_J2 * const.EARTH_MU / (const.EARTH_RADIUS_E**2), 0, 0]
    )


def test_zonal_harmonics_perturbation_pole():
    tmp = ZonalHarmonicsPerturbation(2)
    state = np.array([0, 0, const.EARTH_RADIUS_E, 0, 0, 0])
    assert tmp.calc_acceleration(0, state) == pytest.approx(
        [0, 0, 3 * const.EARTH_J2 * const.EARTH_MU / (const.EARTH_RADIUS_E**2)]
    )


def test_zonal_harmonics_perturbation_three():
    tmp2 = ZonalHarmonicsPerturbation(2)
    tmp3 = ZonalHarmonicsPerturbation(3)
    state = np.array(
        [const.EARTH_RADIUS_E, const.EARTH_RADIUS_E, const.EARTH_RADIUS_E, 0, 0, 0]
    )
    assert not np.array_equal(
        tmp2.calc_acceleration(0, state), tmp3.calc_acceleration(0, state)
    )
    assert tmp2.calc_acceleration(0, state) == pytest.approx(
        tmp3.calc_acceleration(0, state), 1e-2
    )


def test_zonal_harmonics_perturbation_four():
    tmp2 = ZonalHarmonicsPerturbation(3)
    tmp3 = ZonalHarmonicsPerturbation(4)
    state = np.array(
        [const.EARTH_RADIUS_E, const.EARTH_RADIUS_E, const.EARTH_RADIUS_E, 0, 0, 0]
    )
    assert not np.array_equal(
        tmp2.calc_acceleration(0, state), tmp3.calc_acceleration(0, state)
    )
    assert tmp2.calc_acceleration(0, state) == pytest.approx(
        tmp3.calc_acceleration(0, state), 1e-2
    )


def test_integration_composite_force_model():
    r = 6778137.0
    v1 = np.sqrt(const.EARTH_MU / r)
    i = np.deg2rad(51.6)
    state = np.array([r, 0.0, 0.0, 0.0, v1 * np.cos(i), v1 * np.sin(i)])
    satellite = AstralBody.from_state(
        state,
        CompositeForceModel([CentralGravity(), ZonalHarmonicsPerturbation(2)]),
        RK4(),
    )
    t = 0.0
    T = 2 * np.pi * np.sqrt(r**3 / const.EARTH_MU)
    h = T / 5554
    h_start = np.cross(satellite.pos, satellite.vel)
    e_start = (
        (satellite.speed**2) / 2
        - const.EARTH_MU / satellite.radius
        + 1
        / 2
        * const.EARTH_J2
        * const.EARTH_MU
        * (const.EARTH_RADIUS_E**2)
        / (satellite.radius**3)
        * (3 * (satellite.pos[2] / satellite.radius) ** 2 - 1)
    )
    for _ in range(5554 * 10):
        satellite.step(t, h)
        t += h
    e_end = (
        (satellite.speed**2) / 2
        - const.EARTH_MU / satellite.radius
        + 1
        / 2
        * const.EARTH_J2
        * const.EARTH_MU
        * (const.EARTH_RADIUS_E**2)
        / (satellite.radius**3)
        * (3 * (satellite.pos[2] / satellite.radius) ** 2 - 1)
    )
    h_end = np.cross(satellite.pos, satellite.vel)
    assert e_end == pytest.approx(e_start, rel=1e-12)
    assert not np.allclose(h_start[:2], h_end[:2], rtol=1e-4)
    assert h_end[2] == pytest.approx(h_start[2], rel=1e-12)

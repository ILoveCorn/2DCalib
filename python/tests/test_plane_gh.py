from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fixture_io import load_fixture, scalar
from handeye2d.calib import plane_alt_gh, plane_jnt_gh, plane_jnt_gh_decoupled
from handeye2d.metrics import calibration_error
from handeye2d.rotations import eul_to_rotm
from layout import rotations, vectors

_SOLVERS = (
    ("plane_jnt_gh.mat", plane_jnt_gh),
    ("plane_alt_gh.mat", plane_alt_gh),
    ("plane_jnt_gh_decoupled.mat", plane_jnt_gh_decoupled),
)


@pytest.mark.parametrize(
    ("solver", "minimum"),
    (
        (plane_jnt_gh, 5),
        (plane_jnt_gh_decoupled, 5),
        (plane_alt_gh, 4),
    ),
)
def test_too_few_scans_raise(solver, minimum: int) -> None:
    count = minimum - 1
    translation = np.zeros((count, 3))
    rotation = np.broadcast_to(np.eye(3), (count, 3, 3)).copy()
    point = np.zeros((count, 3))
    direction = np.tile(np.array([1.0, 0.0, 0.0]), (count, 1))
    with pytest.raises(ValueError, match=f"at least {minimum} scans"):
        solver(
            np.zeros(3),
            np.eye(3),
            np.array([0.0, 0.0, 1.0]),
            0.0,
            np.array([0.1, 0.01]),
            translation,
            rotation,
            point,
            direction,
            2,
            2,
            1e-5,
        )


@pytest.mark.parametrize(("name", "solver"), _SOLVERS)
def test_exact_full_rank_fit_reports_zero_variance(name: str, solver) -> None:
    rng = np.random.default_rng(17)
    count = 24
    # Signed permutation rotations give exactly representable plane constraints.
    hand_R = np.rint(eul_to_rotm(rng.integers(0, 4, (count, 3)) * (np.pi / 2), "ZYX"))
    point = rng.integers(-5, 6, (count, 3)).astype(float)
    world_direction = np.eye(3)[rng.integers(0, 2, count)]
    direction = np.einsum("mji,mj->mi", hand_R, world_direction)
    truth_t = np.array([1.0, 2.0, 3.0])
    normal = np.array([0.0, 0.0, 1.0])
    distance = 4.0
    hand_t = rng.integers(-5, 6, (count, 3)).astype(float)
    hand_t[:, 2] = distance - np.einsum("mi,mi->m", hand_R[:, 2], point + truth_t)

    result = solver(
        truth_t,
        np.eye(3),
        normal,
        distance,
        np.array([0.1, 0.01]),
        hand_t,
        hand_R,
        point,
        direction,
        3,
        3,
        1e-10,
    )

    np.testing.assert_allclose(result.tO2H, truth_t, atol=1e-14)
    np.testing.assert_allclose(result.RO2H, np.eye(3), atol=1e-14)
    np.testing.assert_allclose(result.n, normal, atol=1e-14)
    np.testing.assert_allclose(result.d, distance, atol=1e-14)
    np.testing.assert_allclose(result.tH2W, hand_t, atol=1e-14)
    np.testing.assert_allclose(result.RH2W, hand_R, atol=1e-14)
    np.testing.assert_array_equal(result.sigma, np.zeros(2))


@pytest.mark.parametrize(("name", "solver"), _SOLVERS)
def test_solver_matches_the_octave_fixture(fixtures_dir: Path, name: str, solver) -> None:
    data = load_fixture(fixtures_dir / name)
    result = solver(
        vectors(data["tO2H0"]),
        rotations(data["RO2H0"]),
        vectors(data["n0"]),
        scalar(data["d0"]),
        np.asarray(data["sigma0"], float).reshape(-1),
        vectors(data["tH2Wn"]),
        rotations(data["RH2Wn"]),
        vectors(data["pOn"]),
        vectors(data["vOn"]),
        int(scalar(data["iImax"])),
        int(scalar(data["iOmax"])),
        scalar(data["tol"]),
    )
    np.testing.assert_allclose(result.tO2H, vectors(data["tO2He"]), atol=1e-6)
    np.testing.assert_allclose(result.RO2H, rotations(data["RO2He"]), atol=1e-8)
    np.testing.assert_allclose(result.n, vectors(data["ne"]), atol=1e-6)
    np.testing.assert_allclose(result.d, scalar(data["de"]), atol=1e-6)
    np.testing.assert_allclose(
        result.sigma, np.asarray(data["sigmae"], float).reshape(-1), rtol=1e-5
    )
    np.testing.assert_allclose(result.tH2W, vectors(data["tH2We"]), atol=1e-6)
    np.testing.assert_allclose(result.RH2W, rotations(data["RH2We"]), atol=1e-8)
    position, angle = calibration_error(
        vectors(data["tO2H"]), rotations(data["RO2H"]), result.tO2H, result.RO2H
    )
    np.testing.assert_allclose(position, scalar(data["err_t"]), atol=1e-6)
    # A 1e-15 rotation-matrix gap sits on either side of trace 3. ``arccos``
    # then reports about 1e-6 degrees, and the Octave shim stores 0 below
    # 1e-12 rad. The pose comparisons above are the reference.
    np.testing.assert_allclose(angle, scalar(data["err_R_deg"]), atol=1e-5)

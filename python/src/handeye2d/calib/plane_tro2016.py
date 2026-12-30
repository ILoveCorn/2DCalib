"""Plane hand-eye calibration from Kang, TRO 2016.

Two unconstrained nonlinear least-squares problems: Euler angles of the
hand-eye rotation, then the translation. ``scipy.optimize.least_squares``
with ``method='trf'`` stands in for ``lsqnonlin``. Octave has no equivalent,
so this solver is checked against the saved real-calibration result and
against noiseless recovery, not against an Octave fixture.

``lsqnonlin`` uses the default trust-region-reflective tolerances. Its
function tolerance stops when the change in the sum of squares is smaller
than ``1e-6 * (1 + |f|)``, where ``f`` is the previous sum of squares. That
test is absolute once ``f`` is below 1, so a flat stretch of the rotation
cost can stop the solve before a minimum. The returned pose then depends on
the initial value. SciPy's own function tolerance is relative to the current
cost and would keep going. The rotation solve therefore applies the MATLAB
test after each accepted step. SciPy 1.16 and later report those steps
through ``least_squares(..., callback=)``. Older SciPy has no callback, so
the same test runs when the solver asks for the Jacobian at an accepted
point. Both paths use the same forward-difference Jacobian.

``rotm2eul`` / ``eul2rotm`` use the default ``ZYX`` sequence. ``scanO`` is
``(m, n_points, 3)``. ``vOn`` is ``(m, 3)``. At least three scans are
required: the rotation residual has one entry per scan and three unknowns.
"""

from __future__ import annotations

import inspect
import time

import numpy as np
from scipy.optimize import least_squares

from handeye2d.rotations import eul_to_rotm, rotm_to_eul

_TOL = 1e-6


def plane_tro2016(
    tO2H: np.ndarray,
    RO2H: np.ndarray,
    tH2Wn: np.ndarray,
    RH2Wn: np.ndarray,
    vOn: np.ndarray,
    scanO: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return ``(tO2He, RO2He, n, time)``."""
    translation = np.asarray(tO2H, dtype=float).reshape(3).copy()
    rotation = np.asarray(RO2H, dtype=float).reshape(3, 3).copy()
    measured_t = np.asarray(tH2Wn, dtype=float)
    measured_R = np.asarray(RH2Wn, dtype=float)
    direction = np.asarray(vOn, dtype=float)
    scan = np.asarray(scanO, dtype=float)
    _check(measured_t, measured_R, direction, scan)
    started = time.perf_counter()
    euler0 = np.asarray(rotm_to_eul(rotation, "ZYX"), dtype=float).reshape(3)
    anchor = _direction_normal(np.einsum("mij,mj->mi", measured_R, direction @ rotation.T))

    def cost_rotation(euler: np.ndarray) -> np.ndarray:
        hand = eul_to_rotm(np.asarray(euler, dtype=float), "ZYX")
        world = np.einsum("mij,mj->mi", measured_R, direction @ hand.T)
        normal = _direction_normal(world, anchor)
        return world @ normal

    euler = _least_squares(cost_rotation, euler0)
    rotation = eul_to_rotm(euler, "ZYX")
    normal = _direction_normal(np.einsum("mij,mj->mi", measured_R, direction @ rotation.T), anchor)

    def cost_translation(hand_t: np.ndarray) -> np.ndarray:
        sensor = np.einsum("ij,mnj->mni", rotation, scan) + hand_t
        world = np.einsum("mij,mnj->mni", measured_R, sensor) + measured_t[:, None, :]
        signed = world.reshape(-1, 3) @ normal
        return signed - signed.mean()

    translation_fit = least_squares(
        cost_translation,
        translation,
        method="trf",
        ftol=_TOL,
        xtol=_TOL,
        gtol=_TOL,
        max_nfev=100 * translation.size,
    )
    elapsed = time.perf_counter() - started
    return np.asarray(translation_fit.x, dtype=float).reshape(3), rotation, normal, elapsed


class _FunctionStop(Exception):
    """The accepted step met MATLAB's function tolerance."""


def _least_squares(fun, x0: np.ndarray, *, callback: bool | None = None) -> np.ndarray:
    """Trust-region least squares stopped by the MATLAB function tolerance.

    ``callback`` selects the observer. ``None`` uses ``least_squares``'s
    callback when that argument exists, and the Jacobian observer otherwise.
    """
    start = np.asarray(x0, dtype=float).reshape(-1).copy()
    state = {"x": start.copy(), "cost": _sum_squares(fun, start), "started": False}
    use_callback = (
        "callback" in inspect.signature(least_squares).parameters if callback is None else callback
    )

    def consider(point: np.ndarray) -> None:
        flat = np.asarray(point, dtype=float).reshape(-1)
        if state["started"] and np.array_equal(flat, state["x"]):
            return
        cost = _sum_squares(fun, flat)
        if state["started"] and abs(state["cost"] - cost) < _TOL * (1.0 + abs(state["cost"])):
            state["x"] = flat.copy()
            state["cost"] = cost
            raise _FunctionStop
        state["x"] = flat.copy()
        state["cost"] = cost
        state["started"] = True

    def jacobian(point: np.ndarray) -> np.ndarray:
        if not use_callback:
            consider(point)
        return _forward_jacobian(fun, point)

    options = dict(
        jac=jacobian,
        method="trf",
        ftol=_TOL,
        xtol=_TOL,
        gtol=_TOL,
        max_nfev=100 * start.size,
    )
    if use_callback:
        consider(start)

        def on_step(*, intermediate_result) -> None:
            try:
                consider(intermediate_result.x)
            except _FunctionStop:
                raise StopIteration from None

        least_squares(fun, start, callback=on_step, **options)
        return state["x"]

    try:
        least_squares(fun, start, **options)
    except _FunctionStop:
        return state["x"]
    return state["x"]


def _sum_squares(fun, point: np.ndarray) -> float:
    residual = np.asarray(fun(point), dtype=float).reshape(-1)
    return float(residual @ residual)


def _forward_jacobian(fun, point: np.ndarray) -> np.ndarray:
    """Forward differences with MATLAB's step ``sqrt(eps) * max(|x_j|, 1)``."""
    flat = np.asarray(point, dtype=float).reshape(-1)
    residual = np.asarray(fun(flat), dtype=float).reshape(-1)
    jacobian = np.empty((residual.size, flat.size))
    relative = np.sqrt(np.finfo(float).eps)
    for index in range(flat.size):
        step = relative * max(abs(float(flat[index])), 1.0)
        bumped = flat.copy()
        bumped[index] += step
        jacobian[:, index] = (np.asarray(fun(bumped), dtype=float).reshape(-1) - residual) / step
    return jacobian


def _direction_normal(world_direction: np.ndarray, anchor: np.ndarray | None = None) -> np.ndarray:
    """Last right singular vector of the directions, without centering.

    The singular-vector sign is chosen to stay on the same side as ``anchor``.
    An unanchored sign flip makes the residual jump and sends ``least_squares``
    into a different basin from ``lsqnonlin``.
    """
    _, _, vh = np.linalg.svd(world_direction, full_matrices=False)
    normal = vh[-1].copy()
    if anchor is not None and float(normal @ anchor) < 0.0:
        normal = -normal
    return normal


def _check(
    measured_t: np.ndarray,
    measured_R: np.ndarray,
    direction: np.ndarray,
    scan: np.ndarray,
) -> None:
    if measured_t.ndim != 2 or measured_t.shape[1] != 3:
        raise ValueError(f"tH2Wn expected (m, 3), got {measured_t.shape}")
    count = measured_t.shape[0]
    if count < 3:
        raise ValueError(f"plane_tro2016 needs at least 3 scans, got {count}")
    if measured_R.shape != (count, 3, 3):
        raise ValueError(f"RH2Wn expected {(count, 3, 3)}, got {measured_R.shape}")
    if direction.shape != (count, 3):
        raise ValueError(f"vOn expected {(count, 3)}, got {direction.shape}")
    if scan.ndim != 3 or scan.shape[0] != count or scan.shape[2] != 3:
        raise ValueError(f"scanO expected (m, n_points, 3), got {scan.shape}")

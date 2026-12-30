#!/usr/bin/env python3
"""Compare a regenerated fixture directory with the committed one.

Array values are compared with a tolerance so a different BLAS build does not
fail on roundoff. A few extra microdegrees are allowed only for near-zero
reported rotation errors. The default pytest suite checks MANIFEST.json hashes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fixture_io import EXPECTED_MATS, load_fixture

RTOL = 1e-8
ATOL = 1e-8
NEAR_ZERO_DEG = 1e-4
NEAR_ZERO_DEG_ATOL = 4e-6
BUG_IMPACT_ROTATION_ERRORS = frozenset(
    f"{method}_err_R_{variant}"
    for method in ("line", "meas")
    for variant in ("original", "patched")
)


def _assert_field_close(name: str, key: str, a: np.ndarray, b: np.ndarray) -> None:
    if key == "err_R_deg" or (name == "bug_impact.mat" and key in BUG_IMPACT_ROTATION_ERRORS):
        # Near zero, acos amplifies trace roundoff to microdegrees. Compare
        # entries individually so a noisy trial elsewhere keeps its usual bound.
        near_zero = (0 <= a) & (a <= NEAR_ZERO_DEG) & (0 <= b) & (b <= NEAR_ZERO_DEG)
        np.testing.assert_allclose(a[near_zero], b[near_zero], rtol=RTOL, atol=NEAR_ZERO_DEG_ATOL)
        a, b = a[~near_zero], b[~near_zero]
    np.testing.assert_allclose(a, b, rtol=RTOL, atol=ATOL)


def _compare_file(reference: Path, candidate: Path) -> list[str]:
    left = load_fixture(reference)
    right = load_fixture(candidate)
    problems = []
    if set(left) != set(right):
        problems.append(f"{reference.name}: keys differ {sorted(set(left) ^ set(right))}")
        return problems
    for key in sorted(left):
        a = left[key]
        b = right[key]
        if a.shape != b.shape:
            problems.append(f"{reference.name}:{key} shape {a.shape} != {b.shape}")
            continue
        try:
            _assert_field_close(reference.name, key, a, b)
        except AssertionError as exc:
            problems.append(f"{reference.name}:{key}\n{exc}")
    return problems


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args(argv)
    problems = []
    for name in EXPECTED_MATS:
        ref = args.reference / name
        cand = args.candidate / name
        if not ref.is_file() or not cand.is_file():
            raise SystemExit(f"missing {name}")
        problems.extend(_compare_file(ref, cand))
    if problems:
        raise SystemExit("\n".join(problems))
    print(
        f"matched {len(EXPECTED_MATS)} fixtures (rtol={RTOL}, atol={ATOL}; "
        f"rotation errors up to {NEAR_ZERO_DEG:g} deg use atol={NEAR_ZERO_DEG_ATOL:g} deg)"
    )


if __name__ == "__main__":
    main()

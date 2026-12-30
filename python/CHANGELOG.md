# Changelog

## 0.0.0

Geometry, the Gauss-Helmert plane solvers, the five baseline methods, and the
five simulation experiment scripts. This version is not published to PyPI.

### Added

- `handeye2d` package skeleton (`numpy`, `scipy`, `pyyaml`), pytest, and ruff.
- GitHub Actions for the Python tree, a wheel install check, and an Octave
  fixture check on demand, weekly, and on pull requests that touch the fixtures.
- Octave reference fixtures under `tests/fixtures/`, including `bug_impact.mat`.
- `so3`, `rotations`, `fitting`, `metrics`, and the OCT YAML readers.
  `load_plane_yaml` fits `pOn` and `vOn` on the original profile and resamples
  `scanO` with `round(linspace)` on the one-sided grid
  `1 + k * (length - 1) / (count - 1)`, rounded half away from zero.
- `calib.sphere_meas2023`, checked against the Octave sphere fixture and the
  ten saved real sphere sessions.
- `calib.plane_jnt_gh`, `calib.plane_alt_gh`, and `calib.plane_jnt_gh_decoupled`,
  one shared Gauss-Helmert loop. Checked against the Octave plane fixtures and,
  for the joint solver, the ten saved real plane sessions.
- `sim.sim_plane` and `sim.sim_plane_batch`. A seed of `sim_plane` reproduces
  that function. `sim_plane_batch` draws many sessions for plane-fit residuals
  and does not replay sequential `sim_plane` calls. `sim_plane_stream.mat`
  stores the Octave draws, and the test replays them.
- Gauss-Helmert solvers raise `ValueError` when there are too few scans:
  5 for the joint and decoupled models, 4 for the alternating model.
- Baseline solvers `plane_tro2016`, `plane_rcim2020`, `plane_iros2015`, and
  `line_rcim2022` (`sphere_meas2023` was already present), plus simulators
  `sim_iros2015`, `sim_rcim2020`, `sim_rcim2022`, and `sim_meas2023`.
- `docs/bug-impact.md`, from `tests/fixtures/bug_impact.mat`.
- `experiments/sim_accuracy_vs_{noise_level,number_of_measurements,initial_deviation,image_noise,VFE}.py`,
  with figures, median (IQR) tables, and `.npz` output. `--n-jobs` gives each
  trial its own seed. The noise-level plane-fit loop is vectorized.
- `docs/simulation-agreement.md`.
- `experiments/real_calibration.py` and `experiments/real_plane.py`.
  Calibration poses are compared with `result/real_calibration_260219_1146.mat`.
  Plane reconstruction means are in `docs/real-data.md`. `real_sphere` and
  `measure` are not included.
- Package README quick start, MATLAB-to-Python function map, and citation
  notes. `CITATION.cff` keywords include `Python`. No PyPI or Zenodo release.

### Fixed

- `load_plane_yaml` fits `pOn` and `vOn` on each original profile. Resampling
  to the shortest scan applies only to `scanO`, as in `loadPlaneYAML`.
- Pytest adds the `python/` directory to `sys.path`, so `import experiments`
  works when the `pytest` console script is used. `python -m pytest` already
  put that directory on the path.
- Rotation conversions handle half-turns without dividing by vanishing skew.
  The Octave fixture comparison tolerates BLAS roundoff near zero angle.
- The plotting drivers leave figures open until interactive display finishes.
  The real calibration driver rejects missing sphere data before writing poses.
- Single-sample simulation grids use MATLAB's final endpoint.

### Fixed in Python only

MATLAB sources are unchanged. See `docs/bug-impact.md`.

- `line_rcim2022` writes pose `i` into columns `(1:(mt-1))+(mt-1)*(i-1)`.
  `fun/calib/line_RCIM2022.m:58` writes every pose into
  `ub(:,(1:(mt-1))+(mt-1))`.
- `sim_meas2023` clips the sample arc with `xMax`.
  `fun/sim/simMEAS2023.m:90` uses `zMax`.
- `plane_tro2016` stops the rotation solve on MATLAB's function tolerance,
  `1e-6 * (1 + |f|)`, where `f` is the previous sum of squares. The returned
  pose can be an early stop and depends on the initial value. SciPy builds
  without a `least_squares` callback apply the same test from the Jacobian
  at each accepted point.
- `plane_rcim2020` requires at least 9 scans. `plane_tro2016` requires at
  least 3. Both plane iterators warn if they reach 500 iterations.
- `sim_meas2023` sets the middle sphere height to 0 when `mt` is odd and
  greater than one. For `mt = 1`, the height is the upper endpoint.
- `sphere_meas2023` and `line_rcim2022` reject unobservable translations
  instead of returning an arbitrary least-squares solution.
- The Gauss-Helmert solvers return zero variances for an exact fit without
  trying to run another round with zero covariance.
- The Gauss-Helmert variance update does not warn when a negative variance
  factor makes the reported sigma a square root of a negative number. The
  returned sigma stays NaN in that case. The pose does not use that square
  root.

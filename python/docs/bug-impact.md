# Effect of the two MATLAB bugs

Python implements the corrected behavior. The MATLAB sources in `fun/` are
unchanged. `tests/fixtures/bug_impact.mat` still stores the six-trial Octave
sample used by `tests/test_bug_impact.py`, including the column-count check.
The conclusions below come from a larger Python sample. NumPy's random stream
is not Octave's, so these draws are not the fixture bits.

Position error is millimeters and orientation error is degrees, both from
`calibrationError` against the pose that generated the cloud.

## `line_RCIM2022` column index

`fun/calib/line_RCIM2022.m:58` is

```matlab
ub(:,(1:(mt-1))+(mt-1)) = ...
```

Every pose overwrites one block of `mt - 1` columns. The probe in the fixture
counts nonzero columns: the original leaves `mt - 1` of them, and the patch
`(1:(mt-1))+(mt-1)*(i-1)` fills all `m*(mt-1)` columns. Here `m = 9` and
`mt = 3`, so that is 2 columns against 18. That column count is the direct
check, and it does not depend on the noise sample.

The bug is after `Rsa` is solved, so the orientation error is the same for
both versions. A sample of 2000 draws, seed `20261230`, with 9 orientations,
`mt = 3`, and `sigmaO = 0`, gives these median position errors:

| Pose noise | Original position | Patched position | Trials where the patch is smaller | Orientation (both) |
|---|---:|---:|---:|---:|
| 0 | 1.66e-7 | 1.49e-7 | 60.2% | 5.5e-6 |
| 0.1 mm / 0.1° | 0.817 | 0.767 | 61.3% | 25.9 |
| 0.5 mm / 0.5° | 2.44 | 2.26 | 60.2% | 73.5 |
| 1 mm / 1° | 3.13 | 2.93 | 61.6% | 91.3 |

At every noise level the patched median is smaller, by about 6–8% once pose
noise is present. The patch is not smaller on every trial: it wins about 61%
of the draws. The six-trial fixture reverses at 1 mm / 1° (patched median
3.44 mm, original 2.77 mm). That reversal is sampling noise. It is not the
result of the 2000-draw sample.

`line_rcim2022` uses the patched columns. The committed `line_rcim2022.mat`
fixture is that patched solver, and its noiseless draw does not show the bug.

## `simMEAS2023` field of view

`fun/sim/simMEAS2023.m:90` is

```matlab
xr = min(pcOx(it)+rO(it), zMax) - 1e-4;
```

The right edge of the sphere arc should use `xMax`. The defaults are
`xMax = 5` and `zMax = 2`. In the fixture every original right edge is
`1.9999`, and every patched right edge reaches `4.9999`. The left edge stays
`1e-4`.

The shipped experiment scripts call `simMEAS2023` with `sigmaO = 0`. On 400
draws, seed `20261231`, with 36 orientations, `mt = 3`, `rS = 7.5`, and pose
noise 0.1 mm / 0.1°, the original and patched median position errors at
`sigmaO = 0` are the same, 0.0829 mm, and the largest paired difference is
5.6e-14 mm. The Tang fix does not change those shipped experiments.

The same sample with image noise does change. Median position error:

| `sigmaO` (mm) | Original (mm) | Patched (mm) |
|---:|---:|---:|
| 0 | 0.0829 | 0.0829 |
| 0.001 | 0.0850 | 0.0825 |
| 0.005 | 0.236 | 0.0839 |
| 0.01 | 0.794 | 0.0924 |
| 0.05 | 8.26 | 0.443 |

`sim_meas2023` samples with `xMax`. The experiment scripts under
`python/experiments/` use both corrections. The Xu medians are not a
reproduction of the paper, because the column fix changes the noisy
line-direction estimate. The Tang medians at the shipped `sigmaO = 0` stay
with the unpatched arc, apart from round-off. See `simulation-agreement.md`.

# mujoco-sysid-calibration

[![ci](https://github.com/polagoni-m/mujoco-sysid-calibration/actions/workflows/ci.yml/badge.svg)](https://github.com/polagoni-m/mujoco-sysid-calibration/actions/workflows/ci.yml)

![Open-loop torque replay: nominal vs calibrated MuJoCo model](docs/media/demo.gif)

*MuJoCo simulation, open-loop torque replay: the recorded motor torques of held-out run trajectory_05 (public DFKI double-pendulum dataset) drive the nominal model (red) and the calibrated model (blue) for three consecutive 1 s windows (t0 = 2.5, 3.5, 4.5 s), each started from the recorded state; grey = recorded joint angles; 0.5x speed*

Calibrating a hand-written MuJoCo model of a two-link robot (a double pendulum
with two AK80-6 actuators) against a **public dataset of real-robot
measurements**, then checking the calibrated simulator against held-out recordings.

* MJCF written from scratch (`models/double_pendulum.xml`, choices in
  [`docs/MODEL.md`](docs/MODEL.md)).
* Parameters identified: link inertia / centre of mass (as identifiable base
  parameters), joint viscous damping and Coulomb friction (MuJoCo `damping` /
  `frictionloss`), armature (reflected rotor inertia) and actuator torque offsets.
* Two identification routes: (i) linear least squares on an inverse-dynamics
  regressor derived for this MJCF, then a bounded fit in physical parameters so the
  result is a valid MuJoCo model; (ii) trajectory matching through MuJoCo itself
  (batched `mujoco.rollout` + `scipy.optimize.least_squares`).
* Held-out validation by **whole trajectory**: torque prediction error and
  open-loop torque replay in MuJoCo, against the uncalibrated model.

**About the data.** The recordings were made by the dataset authors (DFKI Robotics
Innovation Center, Underactuated Robotics Lab) on their own hardware and published
under the BSD 3-Clause licence. This project did not collect data and did not run a
robot; it calibrates against their public recordings. Source, licence, pinned commit
and citation: [`data/SOURCE.md`](data/SOURCE.md). The raw CSVs are not
redistributed here; `scripts/download_data.py` fetches them and checks SHA-256 sums.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest -q                          # synthetic tests, no dataset needed
python scripts/download_data.py    # ~50 MB into data/raw/ (git-ignored)
python scripts/run_pipeline.py     # ~3 min on a laptop CPU; writes results/ and models/*_calibrated.xml
```

## Data and split

14 system-identification runs (design C.0, both joints actuated, 6 s to 75 s,
2 ms nominal sampling). The split was fixed by trajectory before any fitting
(`src/mjsysid/split.py`):

* train: 00, 01, 03, 04, 06, 07, 08, 10, 11, 12
* test (held out): 02, 05, 09, 13, covering each family of runs (10 s, 20 s and
  6 s aggressive runs; run 13 reaches the 8 N m torque clip, run 12 peaks at 7.72 N m)

Preprocessing: resample to a uniform 2 ms grid, zero-phase 4th-order Butterworth
low-pass on position and torque, finite-difference velocity and acceleration, drop
clipped-torque samples (+-0.1 s), sample gaps and filter edges. The cutoff (5 Hz)
was chosen by leave-one-trajectory-out cross-validation **on the training set
only**, scored against the unfiltered torque so that different cutoffs are
compared on the same target.

## Results

All numbers below are copied from [`results/summary.md`](results/summary.md),
which `scripts/run_pipeline.py` generates (full detail in `results/metrics.json`).
"Nominal" is the uncalibrated model built from the bill of materials.

### Held-out torque prediction (test trajectories)

RMSE in N m against the filtered measured torque; NRMSE = RMSE / std(measured).
The last column scores against the raw (unfiltered) logged torque, which includes
sensor noise no model can predict.

| model | RMSE j1 | RMSE j2 | NRMSE j1 | NRMSE j2 | raw RMSE j1 / j2 |
|---|---|---|---|---|---|
| nominal (uncalibrated) | 0.237 | 0.178 | 0.398 | 0.389 | 0.383 / 0.304 |
| LS calibrated, physically consistent | **0.111** | **0.106** | **0.186** | **0.232** | 0.321 / 0.269 |
| + MuJoCo rollout tuning, 0.2 s windows | 0.117 | 0.103 | 0.196 | 0.225 | 0.323 / 0.267 |
| + MuJoCo rollout tuning, 0.5 s windows | 0.145 | 0.117 | 0.244 | 0.255 | 0.334 / 0.273 |
| dataset authors' published fit (*) | 0.109 | 0.091 | 0.183 | 0.199 | 0.320 / 0.263 |

![held-out torque](results/figures/torque_heldout.png)

### Held-out open-loop replay in MuJoCo

78 windows of 1 s on the test trajectories, one every 0.5 s, so neighbours overlap by half. Each window starts from the measured
state, the measured motor torque is applied as actuator control, and the simulated
joint angles are compared with the encoder angles. Median |angle error| in rad
(joint 1 / joint 2):

| model | @ 0.1 s | @ 0.25 s | @ 0.5 s | @ 1 s |
|---|---|---|---|---|
| nominal (uncalibrated) | 0.052 / 0.080 | 0.138 / 0.233 | 0.159 / 0.313 | 0.302 / 0.432 |
| LS calibrated, physically consistent | 0.005 / 0.009 | 0.025 / 0.046 | 0.040 / 0.060 | 0.039 / 0.062 |
| + rollout tuning, 0.2 s windows | 0.007 / 0.013 | 0.024 / 0.048 | 0.038 / 0.049 | 0.045 / 0.068 |
| + rollout tuning, 0.5 s windows | 0.010 / 0.018 | 0.027 / 0.055 | 0.037 / 0.064 | 0.062 / 0.084 |
| dataset authors' published fit (*) | 0.004 / 0.005 | 0.017 / 0.019 | 0.023 / 0.020 | 0.023 / 0.030 |

RMS over windows is much larger than the median at long horizons (LS calibrated:
0.59 / 0.59 rad at 1 s, nominal 4.5 / 5.1 rad), because a double pendulum is
chaotic and a few windows diverge onto another branch of motion. Both statistics
are in the summary.

![replay vs horizon](results/figures/replay_vs_horizon.png)
![replay example](results/figures/replay_example.png)

(*) The dataset authors' identification script fits all 14 recordings, including
the four held out here, so their row is **not** a held-out result. On the training
trajectories, which both fits have seen, the replay errors are close (median at
0.5 s: 0.048 / 0.085 rad for this LS fit vs 0.045 / 0.074 rad for theirs); the
larger gap on the test set is at least partly explained by that.

### Identifiability

* Column-scaled condition number of the stacked regressor: 4.2 (13 base
  parameters, 37 200 rows); the excitation is rich enough for every base
  parameter to be determined in principle.
* The textbook OLS standard errors are far too optimistic because samples within a
  trajectory are correlated. A bootstrap over whole training trajectories gives the
  honest spread: J1, Z1, J2, Z2 within 2-5 %; elbow armature about 16 %; Coulomb
  levels about 20-25 %; viscous damping, the lateral COM offsets X1, X2 and the
  torque offsets are not determined (their bootstrap 95 % intervals contain zero).
* Unconstrained OLS gives a negative shoulder damping (b1 = -0.0096); the
  physically consistent fit puts it on its bound (0) at almost no cost in error.
* Masses m1, m2 and the overall torque scale are not identifiable from these data at
  all (see [`docs/MODEL.md`](docs/MODEL.md)); the data still imply m2 >= 0.596 kg for
  link 2 to have a non-negative COM inertia.

![bootstrap spread](results/figures/bootstrap_spread.png)
![friction](results/figures/friction.png)

## What did not work, and limitations

* **Trajectory matching did not beat least squares on held-out data at short
  horizons.** Tuning friction/armature/offsets on 0.2 s windows changed little; on
  0.5 s windows it lowered the training rollout cost by 33 % and the 1 s RMS replay
  error, but made 0.1 s replay and torque prediction worse (it moved shoulder friction
  into a large viscous term, see the friction figure). The objective's horizon
  decides what the model gets good at; there is no single best calibration here.
* **Friction is the dominant residual.** The friction figure shows hysteresis and a
  stick-slip spike near zero velocity that viscous + Coulomb cannot represent, and
  segments where the motors are switched off (logged torque exactly 0) while the
  model predicts friction torque. Held-out torque NRMSE stays around 0.19-0.23.
* **Friction model mismatch between fit and simulator.** The least-squares fit
  models Coulomb friction as fc * tanh(qd / 0.02 rad/s); the MJCF stores the same
  level as MuJoCo `frictionloss`, a soft constraint that also holds the joint when
  it is nearly at rest. The two agree for |qd| above about 0.1-0.2 rad/s and differ
  near zero velocity. The rollout-tuned files fit friction through MuJoCo itself,
  so they do not have this mismatch.
* **Elbow torque-sensing gain.** Estimating an elbow/shoulder gain ratio gives
  k2 = 1.079 with a trajectory-bootstrap 95 % interval [0.986, 1.095], which
  includes 1, so no gain correction is applied.
* The model drops the off-diagonal rotor-inertia coupling (about 1 % of the mass
  matrix coupling term) because MuJoCo armature is diagonal.
* m1, m2 and the split between shoulder armature and link-1 inertia in the written
  MJCF are choices, not measurements; any choice with the same base parameters gives
  identical joint dynamics.
* Only one robot and one dataset; the test set is 4 trajectories (46 s of
  recordings). Uncertainty on the reported test errors is not quantified.
* The replay test uses filtered measured torque as the input and filtered state as
  the initial condition; it validates the dynamics model, not a controller.

## Layout

```
models/double_pendulum.xml               hand-written MJCF (nominal parameters)
models/double_pendulum_calibrated.xml    generated: LS, physically consistent
models/double_pendulum_rollout_tuned.xml generated: + 0.5 s trajectory matching
src/mjsysid/regressor.py                 inverse-dynamics regressor for the MJCF
src/mjsysid/identify.py                  OLS, bounded physical fit, bootstrap, rollout fit
src/mjsysid/rollout.py                   batched MuJoCo replay windows
src/mjsysid/data.py                      loading, resampling, filtering, masking
scripts/                                 download, pipeline, report
tests/                                   synthetic-model tests (run in CI)
results/                                 metrics.json, params.json, summary.md, figures
```

## Docs

- [Design notes](docs/DESIGN_NOTES.md): pipeline, key equations, design choices and where each result comes from.
- Extension branch: [`simscape-multibody`](https://github.com/polagoni-m/mujoco-sysid-calibration/tree/simscape-multibody) (the same double pendulum rebuilt in MATLAB Simscape Multibody and cross-checked against MuJoCo).

## Licence

Code: MIT (see `LICENSE`). Dataset: BSD 3-Clause, DFKI RIC Underactuated Robotics
Lab, not included in this repository (see `data/SOURCE.md`). The figures and
`results/*.json` are derived from that dataset (and `results/metrics.json` quotes the
authors' published parameter values), so its licence notice is reproduced in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

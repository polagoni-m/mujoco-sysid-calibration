# mujoco-sysid-calibration

[![ci](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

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

## Simscape Multibody comparison

Branch `simscape-multibody` rebuilds the same double pendulum in MATLAB Simscape
Multibody, calibrates it against the same public dataset recorded by DFKI with the same
trajectory split (test runs 02, 05, 09, 13 are never used in either fit), and scores it
with the metrics used above. Every number in this section comes from
[`results/simscape/`](results/simscape/) (`metrics.json`, `crosscheck.json`,
`timing_mujoco.json`) or from `results/metrics.json`; the tables are copied from
[`results/simscape/summary.md`](results/simscape/summary.md), and
`tests/test_simscape_results.py` checks that they match the JSON.

**MATLAB products used** (from `ver`, each also licensed per `license('test', ...)`):
MATLAB 26.2 (R2026b), Simulink 26.2 (R2026b), Simscape 26.2 (R2026b),
Simscape Multibody 26.2 (R2026b), Optimization Toolbox
26.2 (R2026b) (`lsqnonlin`). Simulink Design Optimization was not
installed, so the simulation-based estimate uses `lsqnonlin` directly.

### Model

`matlab/build_dp_model.m` generates the model from script (the `.slx` is not
committed): two Revolute Joints, an Inertia block per link (mass, centre of mass,
inertia about the centre of mass) with the MJCF axes mapped onto Simscape's joint z
axis, and gravity 9.81 m/s^2 as in the MJCF. Parameters start from the same bill of
materials as `models/double_pendulum.xml`. Each joint drives a 1-D Simscape rotational
network through a Rotational Multibody Interface:

* **Friction:** the Simscape Rotational Friction block computes
  `b*w + Tc*tanh(w/w_c)` plus a Stribeck term proportional to (breakaway torque - Tc).
  Setting breakaway torque = Tc removes the Stribeck term, and breakaway velocity
  0.2 rad/s gives `w_c` = 0.02 rad/s. That is exactly the `fc*tanh(qd/0.02)` law of
  the least-squares fit. MuJoCo's `frictionloss` is different: a soft constraint that
  also holds the joint near rest. So the Simscape model matches the fit's friction
  law, and the MJCF does not.
* **Torque input:** an Ideal Torque Source driven by the measured motor torque plus
  the actuator offset (MuJoCo `biasprm[0]`), held constant over each 2 ms sample like
  MuJoCo's `ctrl`.
* **Armature** (reflected rotor inertia, diagonal only, like MuJoCo `armature`): a
  physical-signal feedback `-arm*qdd` from the joint's sensed acceleration. A 1-D
  Inertia block in the network would need the derivative of the joint rate. Simscape
  supplies that only through a first-order filter at the 1-D/3-D connection. With
  the default 1 ms time constant that lag was enough to fail the cross-check below,
  and a much shorter time constant stalled the solver.
* **Solver:** `daessc` (variable step, max step 2 ms) in fast restart, with all
  parameters and initial states set as run-time parameters.

### Forward cross-check

A fixed synthetic torque (no dataset) drives both simulators from the same state for
5 s with identical parameters. The MuJoCo reference here uses RK4 at 0.1 ms with the
same tanh friction, added through MuJoCo's passive-force callback. A third,
independent integration (`ode113` on the hand-derived equations behind the regressor)
arbitrates.

* **With friction** (the two calibrated parameter sets): Simscape and MuJoCo agree
  to 7.5e-08 rad over 1 s and 1.5e-07 rad over 5 s.
* **Frictionless BOM model:** 7.1e-08 rad over 1 s, growing to
  1.4e-04 rad over 5 s. With no friction the pendulum is chaotic, so tiny
  integration differences grow.
* **MuJoCo's own settings:** for the two calibrated parameter sets, with the MJCF's
  `implicitfast` integrator at 2 ms (same tanh friction) the gap is up to 7.8e-03 rad
  at 1 s, and with MuJoCo `frictionloss` as used in P23 it is up to 2.2e-02 rad. For
  the frictionless BOM model both reach 4.1e-02 rad at 1 s. These are integrator and
  friction-model differences, not implementation errors.

The matlab.unittest test requires < 1e-5 rad over 1 s.

| parameter set | MuJoCo variant | max abs angle difference over 1 s / 2 s / 5 s [rad] (worse joint) |
|---|---|---|
| nominal | rk4_tanh | 7.10e-08 / 5.13e-07 / 1.37e-04 |
| nominal | implicitfast_tanh | 4.11e-02 / 2.05e-01 / 3.08e+00 |
| nominal | p23_default | 4.11e-02 / 2.05e-01 / 3.08e+00 |
| nominal | (independent ODE, not MuJoCo) | 7.10e-08 / - / - |
| ls_physical | rk4_tanh | 7.46e-08 / 1.40e-07 / 1.46e-07 |
| ls_physical | implicitfast_tanh | 7.79e-03 / 1.00e-02 / 1.53e-02 |
| ls_physical | p23_default | 2.15e-02 / 3.17e-02 / 3.17e-02 |
| ls_physical | (independent ODE, not MuJoCo) | 7.49e-08 / - / - |
| rollout_0_5s | rk4_tanh | 4.58e-08 / 1.13e-07 / 1.46e-07 |
| rollout_0_5s | implicitfast_tanh | 4.71e-03 / 9.32e-03 / 1.28e-02 |
| rollout_0_5s | p23_default | 1.70e-02 / 1.88e-02 / 2.69e-02 |
| rollout_0_5s | (independent ODE, not MuJoCo) | 4.58e-08 / - / - |

### Calibration on the training runs

* **(a) Inverse-dynamics least squares in MATLAB** (`matlab/run_calibration.m`): the
  same 13-parameter regressor (ported in `matlab/dp_regressor.m`; the forward
  cross-check above confirms it describes the Simscape model). OLS reproduces P23's
  estimate to 1.3e-15. The bounded physical fit
  (`lsqnonlin`) matches P23's least-squares base parameters to
  5.1e-12. So "Simscape LS" has the same parameters
  as "P23 MuJoCo LS"; its replay differs only because of the simulator (tanh friction
  instead of `frictionloss`, and the integrator).
* **(b) Simulation-based estimation:** `lsqnonlin` on the joint-angle error of
  open-loop Simscape replays.
  * Same 7 parameters as P23's trajectory matching (armature, viscous and Coulomb
    friction, torque offsets), starting from (a).
  * Same 0.5 s windows, but only every 8th of the
    724 training windows (91), with a budget of 48 model evaluations
    (`MaxFunctionEvaluations`; 57 were run because the last finite-difference
    Jacobian is completed, 178 min). The full window set did not fit the time
    budget at Simscape's speed.
  * Training cost went from 0.004867 to 0.003603. `lsqnonlin` stopped at the
    evaluation limit (exit flag 0), so route (b) is not converged.

### Held-out results (test runs 02, 05, 09, 13; the same 78 one-second windows)

| model | replayed in | torque RMSE j1 / j2 [N m] | median angle error @ 0.5 s j1 / j2 [rad] | RMS angle error @ 1 s j1 / j2 [rad] |
|---|---|---|---|---|
| BOM model (uncalibrated) | MuJoCo | 0.237 / 0.178 | 0.159 / 0.313 | 4.535 / 5.085 |
| P23 MuJoCo LS | MuJoCo | 0.111 / 0.106 | 0.040 / 0.060 | 0.587 / 0.592 |
| P23 MuJoCo trajectory matching (0.5 s) | MuJoCo | 0.145 / 0.117 | 0.037 / 0.064 | 0.238 / 0.484 |
| BOM model (uncalibrated) | Simscape Multibody | 0.237 / 0.178 | 0.164 / 0.310 | 4.684 / 5.306 |
| P23 MuJoCo LS parameters | Simscape Multibody | 0.111 / 0.106 | 0.040 / 0.056 | 0.595 / 0.579 |
| P23 MuJoCo trajectory-matching parameters | Simscape Multibody | 0.145 / 0.117 | 0.039 / 0.063 | 0.244 / 0.485 |
| Simscape LS (route a) | Simscape Multibody | 0.111 / 0.106 | 0.040 / 0.056 | 0.595 / 0.579 |
| Simscape estimation (route b) | Simscape Multibody | 0.108 / 0.114 | 0.030 / 0.064 | 0.450 / 0.501 |

### Wall-clock cost

The same workload in both tools: the 78 held-out windows, 78 simulated seconds.

| simulator | how | wall-clock s per simulated s |
|---|---|---|
| MuJoCo 4.1.0 | single-thread `mj_step` loop, 2 ms step | 0.0015 |
| MuJoCo 4.1.0 | batched `mujoco.rollout`, 8 threads | 0.00028 |
| Simscape Multibody | daessc, RelTol 1e-06, fast restart, serial | 3.6 |

Simscape takes about 2,392 times as long as a single-thread MuJoCo
loop on this workload. The Simscape setup is not tuned for speed: variable-step
implicit DAE solver, tight tolerance, stiff tanh friction, one window per simulation.
An attempt to put 13 pendulum copies in one model so they share one simulation was
slower in a short test, so it was dropped. The time per training evaluation also
grew during the three-hour MATLAB session (same workload each time), and the figure
above was measured at the end of it; a fresh MATLAB session replays the same windows
roughly twice as fast, so the ratio is the upper end of what this setup gives. The
ratio describes this setup, not the tools in
general.

### Limitations

* Torque RMSE depends only on the parameters, not on the simulator, so the
  "Simscape LS" and "P23 MuJoCo LS" torque numbers are the same fit.
* Route (b) saw a subsample of the training windows with a small evaluation budget,
  so it is a weaker optimisation than P23's MuJoCo trajectory matching. A different
  Simscape-vs-MuJoCo outcome with a larger budget cannot be ruled out.
* MATLAB cannot run in CI. The matlab.unittest suite (`matlab/tests`: model build,
  torque sign, forward cross-check, split integrity) runs locally with
  `matlab -batch "addpath('matlab'); run_tests"`. CI keeps the pytest job
  (ubuntu-24.04), which now also checks the committed Simscape result files.
* One robot, one dataset, four test trajectories, as in the MuJoCo study.

Reproduce (MATLAB on the same machine as the dataset):
`python scripts/simscape_export.py`, `python scripts/simscape_mujoco_reference.py`,
then `matlab -batch "addpath('matlab'); run_crosscheck; run_calibration; run_tests"`,
then `python scripts/simscape_report.py`.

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
tests/                                   synthetic-model tests and result-file checks (run in CI)
results/                                 metrics.json, params.json, summary.md, figures
matlab/                                  Simscape Multibody model builder, calibration, matlab.unittest tests
results/simscape/                        Simscape results, cross-check, summary.md
```

## Licence

Code: MIT (see `LICENSE`). Dataset: BSD 3-Clause, DFKI RIC Underactuated Robotics
Lab, not included in this repository (see `data/SOURCE.md`). The figures and
`results/*.json` are derived from that dataset (and `results/metrics.json` quotes the
authors' published parameter values), so its licence notice is reproduced in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

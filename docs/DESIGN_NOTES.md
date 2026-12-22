# Design notes

## What it does

`mujoco-sysid-calibration` calibrates a hand-written MuJoCo model of a two-link double pendulum
(two AK80-6 actuators) against a public dataset of measurements that the DFKI Underactuated
Robotics Lab recorded on their own test bench, and validates the calibrated simulator on held-out
recordings. Link inertia and centre of mass (as identifiable base parameters), joint viscous and
Coulomb friction, elbow armature and actuator torque offsets are identified two ways: linear least
squares on an inverse-dynamics regressor followed by a bounded fit in physical parameters, and
trajectory matching through MuJoCo rollouts. This project did not record data or run a robot; the
measured data are third-party, and all model evaluation happens in MuJoCo.

## How it works

```mermaid
flowchart LR
  DL["scripts/download_data.py<br/>SHA-256 checked CSVs"] --> PRE["src/mjsysid/data.py<br/>resample, Butterworth, derivatives, masks"]
  PRE --> SPL["src/mjsysid/split.py<br/>train / held-out by trajectory"]
  SPL --> REGR["src/mjsysid/regressor.py<br/>Y(q, qd, qdd)"]
  REGR --> OLS["src/mjsysid/identify.py<br/>OLS + bootstrap"]
  OLS --> PHYS["fit_physical<br/>bounded, physically consistent"]
  PHYS --> REAL["src/mjsysid/params.py<br/>realize -> PhysParams"]
  REAL --> XML["src/mjsysid/model.py<br/>write_xml"]
  REAL --> RO["src/mjsysid/rollout.py<br/>batched MuJoCo windows"]
  RO --> FR["fit_rollout<br/>trajectory matching"]
  XML --> VAL["src/mjsysid/validate.py<br/>torque + replay metrics"]
  FR --> VAL
  VAL --> REP["scripts/make_report.py<br/>results/summary.md"]
```

1. **Model.** [models/double_pendulum.xml](../models/double_pendulum.xml) is written from the bill of
   materials (choices in [MODEL.md](MODEL.md)): explicit inertials, visual-only geoms,
   `damping`/`frictionloss` per joint, `general` torque actuators with an affine bias carrying a
   constant offset.
2. **Data.** [scripts/download_data.py](../scripts/download_data.py) fetches 14 recordings pinned in
   [data/manifest.json](../data/manifest.json); [src/mjsysid/data.py](../src/mjsysid/data.py)
   resamples to 2 ms, applies a zero-phase 4th-order Butterworth low-pass, differentiates, and masks
   clipped torque, gaps and filter edges. [src/mjsysid/split.py](../src/mjsysid/split.py) fixes the
   10/4 trajectory split before fitting.
3. **Regressor.** [src/mjsysid/regressor.py](../src/mjsysid/regressor.py) gives torque linear in 13
   base parameters; [tests/test_regressor.py](../tests/test_regressor.py) checks it against
   `mj_inverse`.
4. **Identification.** [src/mjsysid/identify.py](../src/mjsysid/identify.py) stacks the training
   data, runs OLS, bootstraps over whole trajectories, then `fit_physical` fits bounded physical
   parameters whose base parameters match. [src/mjsysid/params.py](../src/mjsysid/params.py) maps
   physical to base parameters and chooses masses (`realize`).
5. **Trajectory matching.** [src/mjsysid/rollout.py](../src/mjsysid/rollout.py) cuts training data
   into windows and replays them with batched `mujoco.rollout`; `fit_rollout` re-tunes parameters
   with `scipy.optimize.least_squares` on 0.2 s and 0.5 s windows.
6. **Outputs.** [src/mjsysid/model.py](../src/mjsysid/model.py) writes
   [double_pendulum_calibrated.xml](../models/double_pendulum_calibrated.xml) and
   [double_pendulum_rollout_tuned.xml](../models/double_pendulum_rollout_tuned.xml);
   [src/mjsysid/validate.py](../src/mjsysid/validate.py) scores torque prediction and open-loop
   replay; [scripts/run_pipeline.py](../scripts/run_pipeline.py) runs everything and
   [scripts/make_report.py](../scripts/make_report.py) writes [results/summary.md](../results/summary.md).

## Key equations

**Rigid-body dynamics of the planar 2R model** ([src/mjsysid/regressor.py](../src/mjsysid/regressor.py),
`regressor`). With $k(q_2) = -l_1(X_2 \sin q_2 + Z_2 \cos q_2)$ and $k' = -l_1(X_2\cos q_2 - Z_2 \sin q_2)$:

$$M = \begin{bmatrix} J_1 + J_2 + 2k & J_2 + k\\ J_2 + k & J_2 + a_2\end{bmatrix}$$

$$\tau_1 = M_{1,:}\ddot q + k'(2\dot q_1\dot q_2 + \dot q_2^2) + g(X_1 c_1 - Z_1 s_1 + X_2 c_{12} - Z_2 s_{12})$$

$$\tau_2 = M_{2,:}\ddot q - k'\dot q_1^2 + g(X_2 c_{12} - Z_2 s_{12})$$

plus, per joint, $b_i\dot q_i + f_{c,i}\tanh(\dot q_i/0.02) - o_i$. $c_1 = \cos q_1$,
$s_{12} = \sin(q_1+q_2)$, $l_1 = 0.2$ m.

**Linear-in-parameters form and OLS** ([src/mjsysid/identify.py](../src/mjsysid/identify.py), `ols`):

$$\tau = Y(q, \dot q, \ddot q)\,\beta, \qquad \hat\beta = \arg\min_\beta \lVert Y\beta - \tau\rVert^2$$

$\beta = (J_1, X_1, Z_1, J_2, X_2, Z_2, a_2, b_1, b_2, f_{c1}, f_{c2}, o_1, o_2)$.

**Base parameters from physical parameters** ([src/mjsysid/params.py](../src/mjsysid/params.py),
`PhysParams.to_base`):

$$J_1 = I_1 + m_1\lVert c_1\rVert^2 + m_2 l_1^2 + a_1,\quad X_1 = m_1 c_{1y},\quad Z_1 = m_1 c_{1z} - m_2 l_1,\quad J_2 = I_2 + m_2\lVert c_2\rVert^2,\quad X_2 = m_2 c_{2y},\quad Z_2 = m_2 c_{2z}$$

**Physically consistent fit** ([src/mjsysid/identify.py](../src/mjsysid/identify.py), `fit_physical`):

$$\min_{p \in [p_{lo}, p_{hi}]} \lVert Y\,\beta(p) - \tau\rVert^2$$

so inertias, damping and friction respect their bounds (e.g. $b_1 \ge 0$).

**Column-scaled condition number** ([src/mjsysid/identify.py](../src/mjsysid/identify.py),
`column_scaled_condition`): $\kappa = \mathrm{cond}(Y S^{-1})$ with $S = \mathrm{diag}(\lVert Y_{:,j}\rVert)$.

**Link-2 mass bound** (reported by the pipeline from the base parameters): a non-negative link-2 COM
inertia requires $m_2 \ge (X_2^2 + Z_2^2)/J_2$.

**Trajectory-matching objective** ([src/mjsysid/rollout.py](../src/mjsysid/rollout.py),
`WindowSim.residual`; [identify.py](../src/mjsysid/identify.py), `fit_rollout`):

$$\min_{p} \frac{1}{n}\sum_{w}\sum_{t}\lVert q^{sim}_{w,t}(p) - q^{meas}_{w,t}\rVert^2$$

over windows $w$ that start from the measured state and are driven by the measured torque.

## Design choices

- **Hand-written MJCF with explicit inertials and visual-only geoms** instead of a converted URDF, so
  geometry never changes the dynamics silently.
- **Regressor derived for this MJCF and checked against `mj_inverse`**, so identified base
  parameters mean exactly the same thing inside MuJoCo.
- **Base parameters instead of all physical parameters**, because $m_1$, $m_2$, the shoulder
  armature split and the overall torque scale are not identifiable from joint torques.
- **Bounded physical fit after OLS instead of OLS alone**, because OLS gives a negative shoulder
  damping (b1 = -0.0096) that is not a valid MuJoCo model; the bounded fit puts it on 0 at almost no
  cost.
- **Bootstrap by whole trajectory instead of textbook OLS standard errors**, because samples within
  a trajectory are correlated.
- **Split by trajectory, fixed before fitting, and the filter cutoff chosen by
  leave-one-trajectory-out CV on the training set only**, scored against unfiltered torque.
- **Two identification routes compared instead of one**, which showed that the rollout horizon
  decides what the model gets good at.

## Limits and assumptions

- One robot design and one dataset; the test set is 4 trajectories (46 s), and uncertainty on the
  test errors is not quantified.
- Friction is the dominant residual: hysteresis and stick-slip near zero velocity are not
  representable by viscous + Coulomb; held-out torque NRMSE stays around 0.19-0.23.
- The regression uses $f_c\tanh(\dot q/0.02)$ while MuJoCo `frictionloss` is a soft constraint; they
  differ near zero velocity.
- MuJoCo armature is diagonal, so the off-diagonal rotor coupling (about 1 % of the coupling term)
  is dropped.
- Masses and the armature/inertia split in the written MJCF are choices, not measurements.
- The dataset authors' fit used all 14 recordings, so its row is not a held-out comparison.
- Replay uses filtered measured torque and state; it validates the dynamics model, not a controller.
- A double pendulum is chaotic, so RMS replay error at long horizons is dominated by a few diverging
  windows; medians and RMS are both reported.

## Where the numbers come from

All values are produced by [scripts/run_pipeline.py](../scripts/run_pipeline.py) and written to
[results/summary.md](../results/summary.md), [results/metrics.json](../results/metrics.json) and
[results/params.json](../results/params.json).

| Result | Value | Producing script | Output file |
|---|---|---|---|
| Held-out torque RMSE, nominal | 0.237 / 0.178 N m | [scripts/run_pipeline.py](../scripts/run_pipeline.py) | [results/summary.md](../results/summary.md) |
| Held-out torque RMSE, LS physical | 0.111 / 0.106 N m (NRMSE 0.186 / 0.232) | [scripts/run_pipeline.py](../scripts/run_pipeline.py) | [results/summary.md](../results/summary.md) |
| Held-out torque RMSE, rollout 0.5 s | 0.145 / 0.117 N m | [scripts/run_pipeline.py](../scripts/run_pipeline.py) | [results/summary.md](../results/summary.md) |
| Replay median error @ 0.1 s, nominal / LS physical | 0.052 / 0.080 vs 0.005 / 0.009 rad | [scripts/run_pipeline.py](../scripts/run_pipeline.py) | [results/summary.md](../results/summary.md) |
| Replay median error @ 1 s, LS physical | 0.039 / 0.062 rad (78 windows) | [scripts/run_pipeline.py](../scripts/run_pipeline.py) | [results/summary.md](../results/summary.md) |
| Rollout fit cost, 0.5 s windows | 0.007731 to 0.005182 | [scripts/run_pipeline.py](../scripts/run_pipeline.py) | [results/summary.md](../results/summary.md) |
| Regressor condition number | 4.22 (37200 rows) | [scripts/run_pipeline.py](../scripts/run_pipeline.py) | [results/summary.md](../results/summary.md) |
| OLS shoulder damping | -0.00955, bound active after physical fit | [scripts/run_pipeline.py](../scripts/run_pipeline.py) | [results/summary.md](../results/summary.md) |
| Link-2 mass bound | m2 >= 0.596 kg | [scripts/run_pipeline.py](../scripts/run_pipeline.py) | [results/summary.md](../results/summary.md) |
| Elbow gain ratio | k2 = 1.0789, 95 % CI [0.9863, 1.0954] | [scripts/run_pipeline.py](../scripts/run_pipeline.py) | [results/summary.md](../results/summary.md) |
| Low-pass cutoff (LOTO CV) | 5 Hz | [scripts/run_pipeline.py](../scripts/run_pipeline.py) | [results/summary.md](../results/summary.md) |
| Physical parameters written to MJCF | per model | [scripts/run_pipeline.py](../scripts/run_pipeline.py) | [results/params.json](../results/params.json) |

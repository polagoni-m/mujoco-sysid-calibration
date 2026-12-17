# How the MJCF was written

`models/double_pendulum.xml` was written by hand for this project; nothing in it
was copied from MuJoCo Menagerie or from the dataset authors' URDF. This page
records where each number comes from and the modelling choices.

## The robot

The recordings come from the DFKI RIC Underactuated Lab double-pendulum test bench
("design C.0"): two links driven by two CubeMars/t-motor AK80-6 quasi-direct-drive
actuators (6:1 planetary gearing). The shoulder motor is fixed to a wall mount, the
elbow motor sits at the end of link 1, and link 2 carries an end weight.

| quantity | value | source |
|---|---|---|
| l1 (shoulder to elbow axis) | 0.2 m | design C.0 parameters in the dataset repo (`l1` in `model_parameters.yml`) |
| l2 (elbow to end weight) | 0.3 m | same (`l2`) |
| AK80-6 mass | 0.485 kg | CubeMars product page for the AK80-6 |
| end weight | 0.5 kg | bill of materials of the test bench (`docs/text/hardware.bom.rst` in the dataset repo) |
| gear ratio | 6 | AK80-6 datasheet; also `gr` in the dataset parameters |
| torque limit | +-12 N m (`ctrlrange`) | AK80-6 peak torque; the logs saturate at +-8 N m (software limit of the experiments) |

## Kinematics and frames

* Both hinges rotate about +x. At q = 0 both links hang straight down (-z); this is
  the zero used by the dataset ("joint angles measured from the free hanging
  position").
* Link 2's body frame is at (0, 0, -l1) in link 1's frame; q2 is relative to link 1.
* Offsets along the joint axis (the links are side by side in the real bench, see
  the visual geoms) do not change the planar dynamics and only appear in visuals.

## Inertial model

Each link has an explicit `<inertial>`; geoms have `density="0"` and are visual
only, so geometry never silently changes the dynamics.

* **Nominal file (uncalibrated):** link 1 = one AK80-6 (0.485 kg) as a point mass at
  the elbow; link 2 = the 0.5 kg end weight as a point mass at l2. Link structure,
  rotor inertia and friction are neglected. This is the "model you would write
  from the BOM", which the calibration is measured against.
* Only rotation about x matters for this planar robot, so each `diaginertia` is
  written as `I I I`: the x component is the identified value and the equal y/z
  components keep MuJoCo's triangle inequality satisfied. A floor of 1e-7 kg m^2
  keeps the principal inertias strictly positive (MuJoCo rejects zero).
* `armature` represents the reflected rotor inertia (gr^2 * I_rotor). MuJoCo armature
  is diagonal. The real elbow rotor also couples the two joints (an off-diagonal
  term of about gr * I_rotor, roughly 6e-4 kg m^2, about 1 % of the mass-matrix
  coupling term); that term is not representable with `armature` and is neglected.
* Joint friction: `damping` (viscous, N m s/rad) and `frictionloss` (Coulomb level,
  N m). MuJoCo implements frictionloss as a soft constraint; for regression the same
  level is modelled as fc * tanh(qd / 0.02 rad/s).
* Actuators are `general` torque actuators with `gainprm = 1` and
  `biastype="affine"`, so `biasprm[0]` carries a calibrated constant torque offset.
* `timestep = 0.002` s equals the median sample period of the logs;
  `integrator = implicitfast`; contacts are disabled (no collisions are possible).

## What can and cannot be identified

Writing the Lagrangian of this model gives joint torques that are linear in 13 base
parameters (see `src/mjsysid/regressor.py` for the full expressions):

| base parameter | physical meaning |
|---|---|
| J1 | I1c + m1 \|c1\|^2 + m2 l1^2 + armature1 |
| X1, Z1 | m1 c1y, m1 c1z - m2 l1 |
| J2 | I2c + m2 \|c2\|^2 (link 2 about the elbow axis) |
| X2, Z2 | m2 c2y, m2 c2z |
| a2 | elbow armature |
| b1, b2, fc1, fc2 | viscous and Coulomb friction |
| o1, o2 | actuator torque offsets |

Consequences, all used in the code and tests:

* **m1 and m2 are not identifiable** from joint torques: m2 only appears inside J1 and
  Z1 together with link 1 terms, and m1 only through m1 c1. They are set to chosen
  values when a physical model is written (`params.realize`). The data do bound
  them: link 2 has a non-negative COM inertia only if m2 >= (X2^2 + Z2^2) / J2.
* **Shoulder armature cannot be separated from link-1 inertia** (both only add to
  J1). The calibrated model sets armature1 = armature2 (same motor model on both
  joints).
* **The overall torque scale is not identifiable**: multiplying every base parameter
  and both torque-sensing gains by the same factor leaves the fit unchanged. Only the
  elbow-to-shoulder gain ratio is estimated (results/summary.md), and it is not
  applied to the model.

`tests/test_regressor.py` checks that the regressor reproduces `mj_inverse` to
1e-10 N m and that applying its torque in forward dynamics reproduces the requested
acceleration, so the identified base parameters mean exactly the same thing in
MuJoCo.

## Calibrated files

`scripts/run_pipeline.py` writes two copies of the hand-written file with only the
inertial, joint and actuator-bias attributes replaced:

* `models/double_pendulum_calibrated.xml`: physically consistent least-squares fit.
* `models/double_pendulum_rollout_tuned.xml`: the same inertial parameters, with
  friction, armature and offsets re-tuned by MuJoCo trajectory matching on 0.5 s
  windows.

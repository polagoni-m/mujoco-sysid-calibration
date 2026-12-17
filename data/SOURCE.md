# Data source

All measurements used here are **real hardware recordings made by the dataset
authors** (DFKI Robotics Innovation Center, Underactuated Robotics Lab, Bremen) on
their double-pendulum test bench. They were not recorded by the author of this
repository, and no data here is simulated.

* Repository: https://github.com/dfki-ric-underactuated-lab/double_pendulum
* Pinned commit: `1e8544e67f3da72a51ee52fbbb278e131ce2a43f`
* Files: `data/experiment_records/design_C.0/20220914/sys_id/trajectory_00.csv` ...
  `trajectory_13.csv` (14 system-identification runs, design C.0, recorded
  2022-09-14), plus the authors' identified parameter set
  `data/system_identification/identified_parameters/design_C.0/model_3.0/model_parameters.yml`
  used as a reference.
* Licence: BSD 3-Clause, Copyright (c) 2022, DFKI RIC Underactuated Robotics Lab.
  The licence text is downloaded next to the data as `data/raw/LICENSE_double_pendulum`.
  The CSVs are not redistributed in this repository (several exceed 5 MB);
  `scripts/download_data.py` fetches them from the pinned commit and checks the
  SHA-256 values in `data/manifest.json`.

## Columns used

`time`, `pos_meas1/2` (motor encoder angle, rad), `vel_meas1/2` (motor-reported
velocity, rad/s, used only for a sanity check), `tau_meas1/2` (torque reported by
the motor controllers, N m). The logged torque saturates at +-8 N m in
trajectories 12 and 13; those samples (plus 0.1 s around them) are excluded.

## Citation

F. Wiebe, S. Kumar, L. J. Shala, S. Vyas, M. Javadi, F. Kirchner, "Open Source
Dual-Purpose Acrobot and Pendubot Platform: Benchmarking Control Algorithms for
Underactuated Robotics", IEEE Robotics & Automation Magazine, vol. 31, no. 2,
pp. 113-124, June 2024, doi: 10.1109/MRA.2023.3341257.

```bibtex
@article{10375556,
  author  = {Wiebe, Felix and Kumar, Shivesh and Shala, Lasse J. and Vyas, Shubham and Javadi, Mahdi and Kirchner, Frank},
  journal = {IEEE Robotics \& Automation Magazine},
  title   = {Open Source Dual-Purpose Acrobot and Pendubot Platform: Benchmarking Control Algorithms for Underactuated Robotics},
  year    = {2024},
  volume  = {31},
  number  = {2},
  pages   = {113-124},
  doi     = {10.1109/MRA.2023.3341257}
}
```

## Note on the reference parameters

The dataset authors' own identification script
(`examples/paper/system_identification_M2.py` at the pinned commit) uses all 14
recordings, including the four this repository holds out for testing. Their
published parameters have therefore seen the test data; comparisons against them on
the test set are not held-out for them.

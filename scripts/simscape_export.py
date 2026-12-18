"""Export P23's preprocessed recordings and replay windows for the MATLAB side.

The Simscape Multibody comparison must see exactly the same samples as the
MuJoCo pipeline: same resampling, the 5 Hz low-pass that P23 chose by
cross-validation on the training runs only, the same validity mask and the same
held-out replay windows. Rather than re-implementing the preprocessing in
MATLAB (filtfilt edge padding differs from scipy's sosfiltfilt), this script
runs P23's own code once and writes .mat files to results/cache/simscape/
(git-ignored, because they are derived from the dataset).

Run scripts/download_data.py first.
"""

from __future__ import annotations

import json
from pathlib import Path

from scipy.io import savemat

from mjsysid import data as D
from mjsysid.rollout import make_windows
from mjsysid.split import TEST, TRAIN

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "cache" / "simscape"

REPLAY_WINDOW = 1.0  # s, as in scripts/run_pipeline.py
REPLAY_STRIDE = 0.5
FIT_WINDOW = 0.5  # s, P23's trajectory-matching objective written to rollout_tuned.xml
FIT_STRIDE = 0.25


def _windows(trajs, horizon: float, stride: float, names: list[str]) -> dict:
    w = make_windows(trajs, horizon, stride)
    return {
        "q0": w.q0,
        "qd0": w.qd0,
        "ctrl": w.ctrl,
        "q_meas": w.q_meas,
        "traj": w.traj.astype(float) + 1.0,  # 1-based for MATLAB
        "t0": w.t0,
        "names": names,
        "horizon": horizon,
        "stride": stride,
    }


def main() -> None:
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    cutoff = float(metrics["settings"]["cutoff_hz"])
    OUT.mkdir(parents=True, exist_ok=True)
    trs = {n: D.load_trajectory(RAW / f"{n}.csv", cutoff=cutoff) for n in TRAIN + TEST}
    for n, tr in trs.items():
        savemat(
            OUT / f"{n}.mat",
            {
                "name": n,
                "role": "test" if n in TEST else "train",
                "t": tr.t,
                "q": tr.q,
                "qd": tr.qd,
                "qdd": tr.qdd,
                "tau": tr.tau,
                "tau_raw": tr.tau_raw,
                "q_raw": tr.q_raw,
                "valid": tr.valid.astype(float),
            },
        )
    test = [trs[n] for n in TEST]
    train = [trs[n] for n in TRAIN]
    savemat(
        OUT / "windows_test_1s.mat", _windows(test, REPLAY_WINDOW, REPLAY_STRIDE, list(TEST))
    )
    savemat(OUT / "windows_train_fit.mat", _windows(train, FIT_WINDOW, FIT_STRIDE, list(TRAIN)))
    split = {"train": TRAIN, "test": TEST, "cutoff_hz": cutoff, "dt": D.DT}
    (OUT / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    print(f"wrote {len(trs)} trajectories and windows to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

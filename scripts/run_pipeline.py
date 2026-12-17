"""End-to-end calibration and held-out validation on the public recordings.

Run scripts/download_data.py first. Writes:
  results/metrics.json, results/params.json, results/summary.md
  results/figures/*.png
  models/double_pendulum_calibrated.xml   (least-squares, physically consistent)
  models/double_pendulum_rollout_tuned.xml (friction/armature/offset refined
                                            by MuJoCo trajectory matching)
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import mujoco
import numpy as np

from mjsysid import data as D
from mjsysid.identify import (
    bootstrap_by_trajectory,
    fit_physical,
    fit_rollout,
    ols,
    stack,
)
from mjsysid.model import base_from_model, load_model, write_xml
from mjsysid.params import BASE_NAMES, PhysParams, from_dfki_yaml, nominal, realize
from mjsysid.regressor import COULOMB_VS
from mjsysid.rollout import WindowSim, make_windows
from mjsysid.split import TEST, TRAIN
from mjsysid.validate import per_trajectory_torque_rmse, replay_metrics, torque_metrics

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RES = ROOT / "results"
FIG = RES / "figures"

CUTOFF_CANDIDATES = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
HORIZONS = [0.05, 0.1, 0.25, 0.5, 1.0]
REPLAY_WINDOW = 1.0  # s
REPLAY_STRIDE = 0.5  # s
ROLLOUT_FREE = ["arm2", "b1", "b2", "fc1", "fc2", "o1", "o2"]
ROLLOUT_FIT_HORIZONS = [0.2, 0.5]  # s, window length used as calibration objective
ROLLOUT_FIT_STRIDE_FRAC = 0.5
N_BOOT = 200


def load_all(cutoff: float) -> dict[str, D.Trajectory]:
    return {n: D.load_trajectory(RAW / f"{n}.csv", cutoff=cutoff) for n in TRAIN + TEST}


def read_dfki_yaml(path: Path) -> dict[str, float]:
    out = {}
    for line in path.read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = float(v)
    return out


def loto_cv(trajs: list[D.Trajectory]) -> dict:
    """Leave-one-trajectory-out OLS on the training set; raw-torque RMSE per fold."""
    folds = {}
    for i, tr in enumerate(trajs):
        rest = [t for j, t in enumerate(trajs) if j != i]
        Y, y, _, _ = stack(rest)
        beta = ols(Y, y)["beta"]
        folds[tr.name] = torque_metrics(beta, [tr])["raw"]["rmse"]
    arr = np.array(list(folds.values()))
    return {"per_fold": folds, "mean_rmse": arr.mean(axis=0).tolist()}


def _fit_gain(Y: np.ndarray, y: np.ndarray, j: np.ndarray, iters: int = 100) -> float:
    """Alternating LS for tau_meas_2 = k * (Y_2 beta), tau_meas_1 = Y_1 beta; returns k."""
    k = 1.0
    for _ in range(iters):
        w = np.where(j == 1, k, 1.0)
        beta = np.linalg.lstsq(Y * w[:, None], y, rcond=None)[0]
        p2 = (Y @ beta)[j == 1]
        k_new = float(p2 @ y[j == 1] / (p2 @ p2))
        if abs(k_new - k) < 1e-10:
            k = k_new
            break
        k = k_new
    return k


def gain_study(trajs: list[D.Trajectory], n_boot: int, seed: int = 1) -> dict:
    """Relative torque-sensing gain of the elbow w.r.t. the shoulder.

    Model: tau_meas_1 = Y_1 beta and tau_meas_2 = k2 * Y_2 beta. The overall
    torque scale is not identifiable (multiplying beta and both gains by the
    same factor leaves the residual unchanged), so the shoulder gain is the
    reference. k2 is identifiable only through J2, X2, Z2, which appear in
    both rows. Solved by alternating least squares (bilinear in beta and k2),
    so the noisy measured torque never enters the regressor.
    """
    Y, y, j, _ = stack(trajs)
    k_hat = _fit_gain(Y, y, j)
    rng = np.random.default_rng(seed)
    parts = [stack([t])[:3] for t in trajs]
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(trajs), len(trajs))
        boots.append(
            _fit_gain(
                np.vstack([parts[i][0] for i in pick]),
                np.concatenate([parts[i][1] for i in pick]),
                np.concatenate([parts[i][2] for i in pick]),
            )
        )
    boots = np.array(boots)
    return {
        "k2_over_k1": k_hat,
        "boot_ci95": np.percentile(boots, [2.5, 97.5]).tolist(),
        "boot_std": float(boots.std()),
    }


def summarise_boot(samples: np.ndarray) -> dict:
    lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
    return {
        n: {"std": float(s), "ci95": [float(a), float(b)]}
        for n, s, a, b in zip(BASE_NAMES, samples.std(axis=0), lo, hi, strict=True)
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--max-nfev", type=int, default=40)
    args = ap.parse_args()
    t_start = time.time()
    RES.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    metrics: dict = {
        "split": {"train": TRAIN, "test": TEST},
        "environment": {
            "python": platform.python_version(),
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
        },
        "settings": {
            "dt": D.DT,
            "filter_order": D.FILTER_ORDER,
            "clip_level": D.CLIP_LEVEL,
            "coulomb_tanh_vs": COULOMB_VS,
            "replay_window_s": REPLAY_WINDOW,
            "replay_stride_s": REPLAY_STRIDE,
        },
    }

    # 1. filter cutoff chosen by leave-one-trajectory-out CV on TRAIN only
    cv = {}
    for fc in CUTOFF_CANDIDATES:
        trs = load_all(fc)
        cv[f"{fc:g}"] = loto_cv([trs[n] for n in TRAIN])["mean_rmse"]
        print(f"cutoff {fc:4.1f} Hz  LOTO raw-torque RMSE {np.round(cv[f'{fc:g}'], 4)}")
    cutoff = float(min(cv, key=lambda k: float(np.mean(cv[k]))))
    metrics["cutoff_selection"] = {"loto_mean_raw_rmse": cv, "chosen_hz": cutoff}
    metrics["settings"]["cutoff_hz"] = cutoff

    trs = load_all(cutoff)
    train = [trs[n] for n in TRAIN]
    test = [trs[n] for n in TEST]
    metrics["data"] = {
        n: {
            "duration_s": round(t.duration, 3),
            "valid_fraction": round(float(t.valid.mean()), 4),
            "max_abs_tau_raw": np.abs(t.tau_raw).max(axis=0).round(3).tolist(),
        }
        for n, t in trs.items()
    }

    # 2. ordinary least squares on the base parameters
    Y, y, _, _ = stack(train)
    r = ols(Y, y)
    metrics["ols"] = {
        "beta": dict(zip(BASE_NAMES, r["beta"].tolist(), strict=True)),
        "std_textbook": dict(zip(BASE_NAMES, r["std"].tolist(), strict=True)),
        "residual_sigma": float(r["sigma"]),
        "cond_column_scaled": r["cond"],
        "singular_values_column_scaled": r["singular_values"].tolist(),
        "n_rows": int(len(y)),
    }
    print("OLS cond", r["cond"])
    boots = bootstrap_by_trajectory(train, n_boot=args.n_boot, seed=0)
    metrics["ols"]["bootstrap_by_trajectory"] = summarise_boot(boots)
    metrics["loto_cv_train"] = loto_cv(train)

    # 3. physically consistent fit (bounded physical parameters)
    p_ols, realize_notes = realize(r["beta"])
    ols_viol = [n for n in ("b1", "b2", "fc1", "fc2", "a2") if r["beta"][BASE_NAMES.index(n)] < 0]
    p_phys, phys_info = fit_physical(Y, y, p_ols)
    metrics["physical_fit"] = {
        "ols_sign_violations": ols_viol,
        "realize_notes": {k: float(v) for k, v in realize_notes.items()},
        **phys_info,
        "violations_after": p_phys.violations(),
    }

    # 4. reference: parameters published by the dataset authors
    dfki = read_dfki_yaml(RAW / "dfki_model_3.0_parameters.yml")
    beta_dfki = from_dfki_yaml(dfki)
    p_dfki, dfki_notes = realize(beta_dfki)
    metrics["dfki_reference"] = {
        "yaml": dfki,
        "beta": dict(zip(BASE_NAMES, beta_dfki.tolist(), strict=True)),
        "realize_notes": {k: float(v) for k, v in dfki_notes.items()},
        "I2_com_with_published_m2": dfki["I2"] - dfki["m2"] * dfki["r2"] ** 2,
    }

    # 5. MuJoCo trajectory matching (friction, armature, offsets)
    model = load_model()
    rollout_models = {}
    metrics["rollout_fit"] = {}
    for H in ROLLOUT_FIT_HORIZONS:
        t0 = time.time()
        sim_tr = WindowSim(model, make_windows(train, H, H * ROLLOUT_FIT_STRIDE_FRAC))
        p_r, info = fit_rollout(sim_tr, p_phys, free=ROLLOUT_FREE, max_nfev=args.max_nfev)
        info["n_windows"] = len(sim_tr.w.q0)
        info["seconds"] = round(time.time() - t0, 1)
        info["free"] = ROLLOUT_FREE
        metrics["rollout_fit"][f"{H:g}"] = info
        rollout_models[f"rollout_{H:g}s"] = p_r
        print(f"rollout fit H={H}: cost {info['cost_initial']:.3g} -> {info['cost_final']:.3g}")

    models: dict[str, PhysParams] = {
        "nominal": nominal(),
        "ls_physical": p_phys,
        **rollout_models,
        "dfki_published": p_dfki,
    }
    betas = {k: v.to_base() for k, v in models.items()}
    betas["ols_unconstrained"] = r["beta"]

    # 6. held-out torque prediction
    metrics["torque"] = {}
    for k, b in betas.items():
        metrics["torque"][k] = {
            "train": torque_metrics(b, train),
            "test": torque_metrics(b, test),
            "test_per_trajectory_filtered_rmse": per_trajectory_torque_rmse(b, test),
        }

    # 7. gain identifiability
    metrics["gain_study"] = gain_study(train, n_boot=args.n_boot)

    # 8. open-loop replay in MuJoCo on held-out trajectories
    sim_te = WindowSim(model, make_windows(test, REPLAY_WINDOW, REPLAY_STRIDE))
    sim_trn = WindowSim(model, make_windows(train, REPLAY_WINDOW, REPLAY_STRIDE))
    metrics["replay"] = {}
    replay_err = {}
    for k, p in models.items():
        e_te = sim_te.errors(p)
        replay_err[k] = e_te
        metrics["replay"][k] = {
            "test": replay_metrics(e_te, D.DT, HORIZONS),
            "train": replay_metrics(sim_trn.errors(p), D.DT, HORIZONS),
        }

    # 9. calibrated MJCF files
    write_xml(
        p_phys,
        ROOT / "models" / "double_pendulum_calibrated.xml",
        "GENERATED by scripts/run_pipeline.py from models/double_pendulum.xml: "
        "physically consistent least-squares calibration (see results/summary.md).",
    )
    write_xml(
        rollout_models["rollout_0.5s"],
        ROOT / "models" / "double_pendulum_rollout_tuned.xml",
        "GENERATED by scripts/run_pipeline.py from models/double_pendulum.xml: "
        "least-squares inertia + friction/armature/offset refined by 0.5 s MuJoCo "
        "trajectory matching (see results/summary.md).",
    )
    # the written calibrated file must reproduce the parameters exactly enough
    m_check = load_model(ROOT / "models" / "double_pendulum_calibrated.xml")
    metrics["xml_roundtrip_max_abs_beta_diff"] = float(
        np.abs(base_from_model(m_check) - p_phys.to_base()).max()
    )

    params_out = {k: v.as_dict() for k, v in models.items()}
    (RES / "params.json").write_text(json.dumps(params_out, indent=2) + "\n")
    metrics["runtime_s"] = round(time.time() - t_start, 1)
    (RES / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    from make_report import make_figures, write_summary

    make_figures(trs, test, betas, models, replay_err, sim_te, boots, metrics, FIG)
    write_summary(metrics, params_out, RES / "summary.md")
    print(f"done in {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()

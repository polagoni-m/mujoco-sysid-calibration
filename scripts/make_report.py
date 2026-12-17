"""Figures and the markdown summary for scripts/run_pipeline.py (numbers come from metrics.json)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from mjsysid.params import BASE_NAMES, INERTIAL_BASE  # noqa: E402
from mjsysid.regressor import predict, regressor  # noqa: E402

# fixed colour per model (entity), never per rank
COLORS = {
    "measured": "#191919",
    "nominal": "#f47230",
    "ls_physical": "#257de0",
    "rollout_0.2s": "#00b894",
    "rollout_0.5s": "#f2a600",
    "dfki_published": "#ee7fac",
    "ols_unconstrained": "#6a4ce2",
}
LABELS = {
    "nominal": "nominal (BOM, uncalibrated)",
    "ls_physical": "LS calibrated (physically consistent)",
    "rollout_0.2s": "LS + MuJoCo rollout tuning, 0.2 s windows",
    "rollout_0.5s": "LS + MuJoCo rollout tuning, 0.5 s windows",
    "dfki_published": "dataset authors' published fit (saw test data)",
    "ols_unconstrained": "OLS (unconstrained)",
}
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "axes.edgecolor": "#666666",
        "legend.frameon": False,
        "savefig.dpi": 130,
    }
)


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_torque(test, betas, out: Path, name="trajectory_09", t_range=(4.0, 9.0)):
    tr = next(t for t in test if t.name == name)
    m = (tr.t >= t_range[0]) & (tr.t <= t_range[1])
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 4.6), sharex=True)
    for j, ax in enumerate(axes):
        ax.plot(tr.t[m], tr.tau_raw[m, j], color="#b3b3b3", lw=0.8, label="measured (raw)")
        ax.plot(
            tr.t[m], tr.tau[m, j], color=COLORS["measured"], lw=1.2, label="measured (filtered)"
        )
        for k in ("nominal", "ls_physical"):
            p = predict(betas[k], tr.q[m], tr.qd[m], tr.qdd[m])
            ax.plot(tr.t[m], p[:, j], color=COLORS[k], lw=1.5, label=LABELS[k])
        ax.set_ylabel(f"joint {j + 1} torque [N m]")
    axes[0].set_title(f"Held-out {name}: inverse-dynamics torque prediction", loc="left")
    axes[0].legend(ncol=2, fontsize=8, loc="upper right")
    axes[1].set_xlabel("time [s]")
    _save(fig, out)


def fig_replay_horizon(metrics, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.0), sharey=True)
    for k, rep in metrics["replay"].items():
        hs = sorted(rep["test"], key=float)
        x = [float(h) for h in hs]
        for j, ax in enumerate(axes):
            yv = [rep["test"][h]["median_abs_rad"][j] for h in hs]
            ax.plot(x, yv, marker="o", ms=4, lw=2, color=COLORS[k], label=LABELS[k])
    for j, ax in enumerate(axes):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("open-loop horizon [s]")
        ax.set_title(f"joint {j + 1}", loc="left")
    axes[0].set_ylabel("median |angle error| [rad]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, loc="lower center", ncol=3)
    fig.suptitle("Held-out open-loop torque replay in MuJoCo", x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def fig_replay_example(sim, models, out: Path, traj_index=2, n_windows=8):
    w = sim.w
    idx = np.flatnonzero(w.traj == traj_index)[:n_windows]
    dt = 0.002
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 4.6), sharex=True)
    sims = {k: sim.simulate(models[k])[idx] for k in ("nominal", "ls_physical")}
    for n, b in enumerate(idx):
        t = w.t0[b] + dt * (1 + np.arange(w.q_meas.shape[1]))
        for j, ax in enumerate(axes):
            ax.plot(
                t,
                w.q_meas[b, :, j],
                color=COLORS["measured"],
                lw=1.4,
                label="measured" if n == 0 else None,
            )
            for k, q in sims.items():
                ax.plot(t, q[n, :, j], color=COLORS[k], lw=1.2, label=LABELS[k] if n == 0 else None)
            ax.axvline(w.t0[b], color="#cccccc", lw=0.6)
    for j, ax in enumerate(axes):
        ax.set_ylabel(f"q{j + 1} [rad]")
        lo = w.q_meas[idx, :, j].min() - 0.5
        hi = w.q_meas[idx, :, j].max() + 0.5
        ax.set_ylim(lo, hi)
    axes[0].set_title(
        "Held-out replay: each 1 s window restarts from the measured state", loc="left"
    )
    axes[0].legend(fontsize=8, loc="upper right")
    axes[1].set_xlabel("time [s]")
    _save(fig, out)


def fig_bootstrap(metrics, out: Path):
    b = metrics["ols"]["beta"]
    bs = metrics["ols"]["bootstrap_by_trajectory"]
    names = BASE_NAMES
    rel = [bs[n]["std"] / max(abs(b[n]), 1e-12) for n in names]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    colors = ["#257de0" if n in INERTIAL_BASE else "#00b894" for n in names]
    ax.bar(names, rel, color=colors, width=0.6)
    ax.set_yscale("log")
    ax.axhline(0.1, color="#666666", lw=0.8, ls="--")
    ax.set_ylabel("bootstrap std / |estimate|")
    ax.set_title(
        "Trajectory-bootstrap spread of each base parameter\n"
        "(blue: inertial, green: friction / offset; dashed line: 10 %)",
        loc="left",
        fontsize=9,
    )
    _save(fig, out)


def fig_friction(train, betas, models, out: Path):
    beta = betas["ls_physical"]
    rigid = beta.copy()
    for n in ("b1", "b2", "fc1", "fc2"):
        rigid[BASE_NAMES.index(n)] = 0.0
    qd_all, res_all = [], []
    for tr in train:
        m = np.flatnonzero(tr.valid)[::10]
        qd_all.append(tr.qd[m])
        res_all.append(tr.tau[m] - regressor(tr.q[m], tr.qd[m], tr.qdd[m]) @ rigid)
    qd_all, res_all = np.vstack(qd_all), np.vstack(res_all)
    v = np.linspace(-12, 12, 600)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True)
    for j, ax in enumerate(axes):
        ax.scatter(
            qd_all[:, j],
            res_all[:, j],
            s=2,
            color="#b3b3b3",
            alpha=0.4,
            linewidths=0,
            label="measured minus rigid-body torque",
        )
        for k in ("ls_physical", "rollout_0.5s"):
            p = models[k]
            b, fc = (p.b1, p.fc1) if j == 0 else (p.b2, p.fc2)
            ax.plot(v, b * v + fc * np.tanh(v / 0.02), color=COLORS[k], lw=2, label=LABELS[k])
        ax.set_xlabel(f"joint {j + 1} velocity [rad/s]")
        ax.set_xlim(-12, 12)
        ax.set_ylim(-1.0, 1.0)
        ax.set_title(f"joint {j + 1}", loc="left")
    axes[0].set_ylabel("friction torque [N m]")
    axes[0].legend(fontsize=7, loc="upper left", markerscale=4)
    _save(fig, out)


def make_figures(trs, test, betas, models, replay_err, sim_te, boots, metrics, fig_dir: Path):
    train = [t for n, t in trs.items() if n in metrics["split"]["train"]]
    fig_torque(test, betas, fig_dir / "torque_heldout.png")
    fig_replay_horizon(metrics, fig_dir / "replay_vs_horizon.png")
    fig_replay_example(sim_te, models, fig_dir / "replay_example.png")
    fig_bootstrap(metrics, fig_dir / "bootstrap_spread.png")
    fig_friction(train, betas, models, fig_dir / "friction.png")


# ---------------------------------------------------------------------------
# markdown summary
# ---------------------------------------------------------------------------


def _f(x, nd=3):
    return f"{x:.{nd}f}"


def write_summary(metrics, params, path: Path):
    L = []
    s = metrics["settings"]
    L.append("# Results summary (generated by scripts/run_pipeline.py)\n")
    L.append(
        f"Train trajectories: {', '.join(metrics['split']['train'])}  \n"
        f"Test trajectories (held out, never used for fitting or for choosing settings): "
        f"{', '.join(metrics['split']['test'])}  \n"
        f"Low-pass cutoff chosen by leave-one-trajectory-out CV on train: "
        f"{s['cutoff_hz']:g} Hz. MuJoCo {metrics['environment']['mujoco']}, "
        f"runtime {metrics['runtime_s']} s.\n"
    )
    L.append("## Cutoff selection (LOTO CV on train, raw-torque RMSE [N m], joint 1 / joint 2)\n")
    L.append("| cutoff [Hz] | joint 1 | joint 2 |\n|---|---|---|")
    for k, v in metrics["cutoff_selection"]["loto_mean_raw_rmse"].items():
        L.append(f"| {k} | {_f(v[0])} | {_f(v[1])} |")
    L.append("")
    L.append("## Held-out torque prediction (test set)\n")
    L.append(
        "RMSE in N m; NRMSE = RMSE / std(measured). 'raw' scores against the unfiltered "
        "logged torque, 'filt' against the same torque low-passed like the regressor inputs.\n"
    )
    L.append(
        "| model | RMSE filt j1 | RMSE filt j2 | NRMSE filt j1 | NRMSE filt j2 | "
        "RMSE raw j1 | RMSE raw j2 | NRMSE raw j1 | NRMSE raw j2 |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|")
    for k, v in metrics["torque"].items():
        r, fl = v["test"]["raw"], v["test"]["filtered"]
        cells = fl["rmse"] + fl["nrmse"] + r["rmse"] + r["nrmse"]
        L.append(f"| {k} | " + " | ".join(_f(c) for c in cells) + " |")
    L.append("")
    L.append("Per held-out trajectory, filtered-torque RMSE [N m] (j1 / j2):\n")
    names = metrics["split"]["test"]
    L.append("| model | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
    for k, v in metrics["torque"].items():
        cells = [
            f"{_f(v['test_per_trajectory_filtered_rmse'][n][0])} / "
            f"{_f(v['test_per_trajectory_filtered_rmse'][n][1])}"
            for n in names
        ]
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("## Held-out open-loop replay in MuJoCo\n")
    L.append(
        f"Windows of {s['replay_window_s']} s every {s['replay_stride_s']} s on the test set, "
        "each started from the measured state and driven by the measured torque. Median and "
        "RMS over windows of |angle error| at the given horizon, in rad (j1 / j2).\n"
    )
    hs = list(next(iter(metrics["replay"].values()))["test"].keys())
    L.append("| model | " + " | ".join(f"median @ {h} s" for h in hs) + " |")
    L.append("|---|" + "---|" * len(hs))
    for k, v in metrics["replay"].items():
        cells = [
            f"{_f(v['test'][h]['median_abs_rad'][0])} / {_f(v['test'][h]['median_abs_rad'][1])}"
            for h in hs
        ]
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("| model | " + " | ".join(f"RMS @ {h} s" for h in hs) + " |")
    L.append("|---|" + "---|" * len(hs))
    for k, v in metrics["replay"].items():
        cells = [f"{_f(v['test'][h]['rms_rad'][0])} / {_f(v['test'][h]['rms_rad'][1])}" for h in hs]
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    L.append(
        "\nSame replay on the TRAINING trajectories (median |error|, rad, j1 / j2). The "
        "dataset authors' published fit used all 14 recordings, so only this table compares "
        "it on data both fits have seen:\n"
    )
    L.append("| model | " + " | ".join(f"median @ {h} s" for h in hs) + " |")
    L.append("|---|" + "---|" * len(hs))
    for k, v in metrics["replay"].items():
        cells = [
            f"{_f(v['train'][h]['median_abs_rad'][0])} / {_f(v['train'][h]['median_abs_rad'][1])}"
            for h in hs
        ]
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    n_w = next(iter(metrics["replay"].values()))["test"][hs[0]]["n_windows"]
    n_div = {k: v["test"][hs[-1]]["n_diverged"] for k, v in metrics["replay"].items()}
    L.append(f"\n{n_w} test windows; diverged (NaN) windows at the longest horizon: {n_div}.\n")
    L.append("## Trajectory-matching fits (train windows)\n")
    L.append("| window [s] | windows | cost before | cost after | evaluations | status |")
    L.append("|---|---|---|---|---|---|")
    for h, v in metrics["rollout_fit"].items():
        L.append(
            f"| {h} | {v['n_windows']} | {v['cost_initial']:.4g} | {v['cost_final']:.4g} | "
            f"{v['nfev']} | {v['message']} |"
        )
    L.append("")
    L.append("## Identified base parameters (OLS on train)\n")
    o = metrics["ols"]
    L.append(
        f"Column-scaled condition number of the stacked regressor: {o['cond_column_scaled']:.2f}; "
        f"rows: {o['n_rows']}; residual std {o['residual_sigma']:.4f} N m.\n"
    )
    L.append(
        "| param | OLS | textbook std | bootstrap std (by trajectory) | bootstrap 95% CI |"
        " LS physical | dataset authors |"
    )
    L.append("|---|---|---|---|---|---|---|")
    from mjsysid.params import PhysParams

    phys_beta = PhysParams(**params["ls_physical"]).to_base()
    for i, n in enumerate(BASE_NAMES):
        bs = o["bootstrap_by_trajectory"][n]
        L.append(
            f"| {n} | {o['beta'][n]:+.5f} | {o['std_textbook'][n]:.5f} | {bs['std']:.5f} | "
            f"[{bs['ci95'][0]:+.5f}, {bs['ci95'][1]:+.5f}] | {phys_beta[i]:+.5f} | "
            f"{metrics['dfki_reference']['beta'][n]:+.5f} |"
        )
    L.append("")
    pf = metrics["physical_fit"]
    L.append(
        f"OLS sign violations: {pf['ols_sign_violations'] or 'none'}; bounds active after the "
        f"physically consistent fit: {pf['active_bounds'] or 'none'}; remaining violations: "
        f"{pf['violations_after'] or 'none'}.\n"
    )
    L.append(
        "Smallest link-2 mass for which the LS base parameters have a non-negative link-2 COM "
        f"inertia: m2 >= {pf['realize_notes']['m2_min_for_feasibility']:.3f} kg.\n"
    )
    g = metrics["gain_study"]
    L.append(
        "Relative torque-sensing gain, tau2_meas = k2 * tau2_model with the shoulder as "
        f"reference: k2 = {g['k2_over_k1']:.4f}, trajectory-bootstrap 95% CI "
        f"[{g['boot_ci95'][0]:.4f}, {g['boot_ci95'][1]:.4f}]. Not applied to the calibrated "
        "model (see README, limitations).\n"
    )
    d = metrics["dfki_reference"]
    L.append(
        "Dataset authors' published parameters (model_3.0): with their m2 the implied link-2 "
        f"COM inertia I2 - m2 r2^2 = {d['I2_com_with_published_m2']:+.5f} kg m^2; the same base "
        f"parameters are realisable with m2 >= {d['realize_notes']['m2_min_for_feasibility']:.3f}"
        " kg (used for the MuJoCo replay).\n"
    )
    L.append("## Physical parameters written to the MJCF files\n")
    keys = list(next(iter(params.values())).keys())
    L.append("| param | " + " | ".join(params.keys()) + " |")
    L.append("|---|" + "---|" * len(params))
    for kk in keys:
        L.append(f"| {kk} | " + " | ".join(f"{params[m][kk]:.5g}" for m in params) + " |")
    L.append("")
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    import json

    res = Path(__file__).resolve().parents[1] / "results"
    write_summary(
        json.loads((res / "metrics.json").read_text()),
        json.loads((res / "params.json").read_text()),
        res / "summary.md",
    )

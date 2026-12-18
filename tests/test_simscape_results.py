"""Consistency of the committed Simscape Multibody result files (no MATLAB, no dataset).

MATLAB cannot run in CI, so these tests only check that the committed outputs
of matlab/run_calibration.m and matlab/run_crosscheck.m agree with each other,
with the generated summary and with the README, and that the held-out runs
never entered a fit.
"""

import importlib.util
import json
import re
from pathlib import Path

import pytest

from mjsysid.split import TEST, TRAIN

ROOT = Path(__file__).resolve().parents[1]
SS = ROOT / "results" / "simscape"


def _report():
    spec = importlib.util.spec_from_file_location(
        "simscape_report", ROOT / "scripts" / "simscape_report.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def metrics() -> dict:
    return json.loads((SS / "metrics.json").read_text())


def _table_block(text: str, header_start: str) -> list[str]:
    lines = text.splitlines()
    i = next(k for k, line in enumerate(lines) if line.startswith(header_start))
    out = []
    for line in lines[i:]:
        if not line.startswith("|"):
            break
        out.append(line)
    return out


def test_split_matches_p23_and_test_runs_never_fitted(metrics):
    s = metrics["split"]
    assert s["test"] == TEST
    assert s["train"] == TRAIN
    for key in ("fit_trajectories_route_a", "fit_trajectories_route_b"):
        fitted = set(s[key])
        assert fitted, key
        assert fitted <= set(TRAIN), key
        assert fitted.isdisjoint(TEST), key


def test_held_out_scores_use_the_78_p23_windows(metrics):
    p23 = json.loads((ROOT / "results" / "metrics.json").read_text())
    n = p23["replay"]["ls_physical"]["test"]["1"]["n_windows"]
    assert metrics["n_test_windows"] == n == 78
    for m in metrics["models"].values():
        assert m["replay_test_simscape"]["h1"]["n_windows"] == n


def test_summary_is_regenerated_from_the_json_files():
    rep = _report()
    summary = (SS / "summary.md").read_text()
    for line in rep.table_lines() + rep.timing_lines() + rep.crosscheck_lines():
        assert line in summary, line


def test_readme_tables_match_the_result_files():
    rep = _report()
    readme = (ROOT / "README.md").read_text()
    sec = readme[readme.index("## Simscape Multibody comparison") :]
    assert _table_block(sec, "| model | replayed in") == rep.table_lines()
    assert _table_block(sec, "| simulator | how") == rep.timing_lines()
    assert _table_block(sec, "| parameter set | MuJoCo variant") == rep.crosscheck_lines()


def test_readme_prose_numbers_match_the_result_files(metrics):
    readme = " ".join((ROOT / "README.md").read_text().split())
    sec = readme[readme.index("## Simscape Multibody comparison") :]
    a, b = metrics["route_a"], metrics["route_b"]
    tm = json.loads((SS / "timing_mujoco.json").read_text())
    ratio = (
        metrics["simscape_timing"]["wall_s_per_simulated_s_median_over_models"]
        / tm["single_thread_mj_step"]["wall_s_per_simulated_s"]
    )
    expected = [
        f"to {a['beta_ols_max_abs_diff_vs_p23']:.1e}",
        f"to {a['base_max_abs_diff_vs_p23_ls']:.1e}",
        f"every {b['window_step']}th of the {b['n_windows_available']} training windows "
        f"({b['n_windows']})",
        f"{b['func_count']} were run",
        f"{b['seconds'] / 60:.0f} min",
        f"from {b['cost_initial']:.6f} to {b['cost_final']:.6f}",
        f"exit flag {b['exitflag']}",
        f"about {ratio:,.0f} times",
    ]
    for e in expected:
        assert e in sec, e


def test_simscape_rows_are_consistent_with_their_parameters(metrics):
    # torque RMSE of the P23 parameter sets must equal P23's own numbers: same
    # regressor, same samples, only re-implemented in MATLAB
    p23 = json.loads((ROOT / "results" / "metrics.json").read_text())
    for ss_key, p23_key in (("bom", "nominal"), ("p23_mujoco_ls", "ls_physical")):
        a = metrics["models"][ss_key]["torque_test"]["filtered"]["rmse"]
        b = p23["torque"][p23_key]["test"]["filtered"]["rmse"]
        assert a == pytest.approx(b, abs=1e-9)
    params = json.loads((SS / "params.json").read_text())
    for k in ("simscape_ls", "simscape_est"):
        assert metrics["models"][k]["params"] == pytest.approx(params[k])


def test_forward_crosscheck_within_tolerance():
    cc = json.loads((SS / "crosscheck.json").read_text())
    tol = cc["tolerance_rad_1s"]
    for name in cc["set_names"]:
        v = cc["sets"][name.replace(".", "_")]["rk4_tanh"]["max_abs_rad_1s"]
        assert max(v) < tol, name


def test_no_local_paths_in_result_files():
    pat = re.compile(r"[A-Za-z]:\\\\|/home/|/Users/|\\\\wsl")
    for f in SS.iterdir():
        if f.is_file():
            assert not pat.search(f.read_text(errors="ignore")), f.name

function M = run_calibration(root, opts)
%RUN_CALIBRATION Calibrate the Simscape Multibody model and score it on the held-out runs.
%
%   M = run_calibration()                     full run (about 1.5 to 2 hours)
%   M = run_calibration(root, struct('max_evals', 48, 'fit_window_step', 8))
%
% Route (b) is expensive in Simscape (about 2 s of wall-clock per simulated
% second here, one window per simulation), so by default it fits every 8th
% of P23's 0.5 s training windows with a budget of 48 model evaluations.
%
% Needs scripts/simscape_export.py to have been run (dataset-derived cache).
% Writes results/simscape/metrics.json and results/simscape/params.json.
%
%   Route (a)  inverse-dynamics least squares in MATLAB: the regressor of the
%              same rigid-body model (dp_regressor), OLS, then bounded
%              physical least squares with lsqnonlin (dp_fit_physical).
%   Route (b)  simulation-based estimation: lsqnonlin on the joint-angle error
%              of open-loop Simscape replays over 0.5 s training windows,
%              refining armature, viscous and Coulomb friction and torque
%              offsets from the route (a) result (the same 7 parameters and the
%              same 0.5 s objective as P23's MuJoCo trajectory matching).
%
% Only the training runs enter either fit; the four test runs are used only
% for the held-out scores at the end.

if nargin < 1 || isempty(root), root = dp_root(); end
if nargin < 2, opts = struct(); end
max_evals = getf(opts, 'max_evals', 48);
win_step = getf(opts, 'fit_window_step', 8);     % use every k-th training window (cost)
reltol = getf(opts, 'RelTol', 1e-6);
smoke = getf(opts, 'smoke', false);               % tiny run to check the plumbing
abstol = getf(opts, 'AbsTol', 1e-8);
simopts = struct('RelTol', reltol, 'AbsTol', abstol);
dt = 0.002;
cache = fullfile(root, 'results', 'cache', 'simscape');
t_all = tic;

[trs, split] = dp_load(root);
train_names = cellstr(split.train); test_names = cellstr(split.test);
assert(isempty(intersect(train_names, test_names)), 'train/test overlap');
train = trs(ismember({trs.name}, train_names));
test = trs(ismember({trs.name}, test_names));
p23 = jsondecode(fileread(fullfile(root, 'results', 'params.json')));
p23m = jsondecode(fileread(fullfile(root, 'results', 'metrics.json')));

M = struct();
M.split = struct('train', {train_names}, 'test', {test_names}, ...
    'fit_trajectories_route_a', {{train.name}}, 'cutoff_hz', split.cutoff_hz);

% ------------------------------------------------------------ route (a)
t0 = tic;
[Y, y] = dp_metrics.stack(train);
beta_ols = Y \ y;
p_ols = dp_realize(beta_ols);
[p_ls, info_ls] = dp_fit_physical(Y, y, p_ols);
info_ls.seconds = toc(t0);
info_ls.n_rows = numel(y);
info_ls.beta_ols = beta_ols';
info_ls.beta_ols_max_abs_diff_vs_p23 = max(abs(beta_ols' - ...
    cellfun(@(k) p23m.ols.beta.(k), dp_base_names())));
info_ls.base_max_abs_diff_vs_p23_ls = max(abs(dp_base(p_ls) - dp_base(p23.ls_physical)));
M.route_a = info_ls;
fprintf('route (a): %d rows, %.2f s, |beta - P23 OLS| max %.2e\n', numel(y), ...
    info_ls.seconds, info_ls.beta_ols_max_abs_diff_vs_p23);

% ------------------------------------------------------------ route (b)
mdl = 'dp_forward';
build_dp_model(mdl, 1);
W = load(fullfile(cache, 'windows_train_fit.mat'));
sel = 1:win_step:size(W.q0, 1);
assert(all(ismember(cellstr(W.names), train_names)), 'fit windows must come from TRAIN only');
M.split.fit_trajectories_route_b = unique(cellstr(W.names(unique(W.traj(sel)), :)))';
free = {'arm2', 'b1', 'b2', 'fc1', 'fc2', 'o1', 'o2'};
lo = [0 0 0 0 0 -0.5 -0.5]; hi = [0.02 1 1 1 1 0.5 0.5];
x0 = cellfun(@(k) p_ls.(k), free);
span = hi - lo; x0 = min(max(x0, lo + 1e-6 * span), hi - 1e-6 * span);
nres = numel(sel) * size(W.q_meas, 2) * 2;
neval = 0; sim_wall = 0;
    function r = resid_b(x)
        p = withx(p_ls, x, free);
        [Q, si] = dp_simulate(mdl, p, W.q0(sel, :), W.qd0(sel, :), W.ctrl(sel, :, :), simopts);
        neval = neval + 1; sim_wall = sim_wall + si.wall_s;
        e = Q - W.q_meas(sel, :, :);
        e(~isfinite(e)) = 10;
        r = e(:) / sqrt(nres);
        fprintf('  eval %3d  cost %.6g  (%.1f s)\n', neval, 0.5 * (r' * r), si.wall_s);
    end
t0 = tic;
r0 = resid_b(x0);
lsq = optimoptions('lsqnonlin', 'Algorithm', 'trust-region-reflective', ...
    'FiniteDifferenceType', 'forward', 'FiniteDifferenceStepSize', 1e-3, ...
    'TypicalX', max(abs(x0), 1e-2), 'MaxFunctionEvaluations', max_evals, ...
    'FunctionTolerance', 1e-6, 'StepTolerance', 1e-6, 'Display', 'iter');
[xb, resnorm, ~, flag, out] = lsqnonlin(@resid_b, x0, lo, hi, lsq);
p_est = withx(p_ls, xb, free);
M.route_b = struct('free', {free}, 'cost_initial', 0.5 * (r0' * r0), ...
    'cost_final', resnorm / 2, 'exitflag', flag, 'iterations', out.iterations, ...
    'func_count', neval, 'message', strtrim(regexprep(out.message, '\s+', ' ')), ...
    'n_windows', numel(sel), 'n_windows_available', size(W.q0, 1), 'window_step', win_step, ...
    'window_s', double(W.horizon), 'seconds', toc(t0), ...
    'sim_wall_s', sim_wall, 'reltol', reltol, 'abstol', abstol);
fprintf('route (b): cost %.4g -> %.4g in %d evaluations (%.0f s)\n', ...
    M.route_b.cost_initial, M.route_b.cost_final, neval, M.route_b.seconds);
save(fullfile(cache, 'calibration_state.mat'), 'p_ls', 'p_est', 'M');

% ------------------------------------------------------------ held-out scores
models = struct('bom', dp_params('nominal', root), 'p23_mujoco_ls', p23.ls_physical, ...
    'p23_mujoco_tm', p23.rollout_0_5s, 'simscape_ls', p_ls, 'simscape_est', p_est);
keys = fieldnames(models);
WT = load(fullfile(cache, 'windows_test_1s.mat'));
assert(all(ismember(cellstr(WT.names), test_names)), 'replay windows must be TEST only');
if smoke
    for f = {'q0', 'qd0', 'ctrl', 'q_meas'}
        WT.(f{1}) = WT.(f{1})(1:3, :, :);
    end
end
M.n_test_windows = size(WT.q0, 1);
horizons = [0.1 0.25 0.5 1.0];
for i = 1:numel(keys)
    p = models.(keys{i});
    beta = dp_base(p);
    tq = dp_metrics.torque(@(tr) predict(beta, tr), test);
    [Q, si] = dp_simulate(mdl, p, WT.q0, WT.qd0, WT.ctrl, simopts);
    err = Q - WT.q_meas;
    M.models.(keys{i}).params = p;
    M.models.(keys{i}).torque_test = tq;
    M.models.(keys{i}).replay_test_simscape = dp_metrics.replay(err, dt, horizons);
    M.models.(keys{i}).replay_wall_s = si.wall_s;
    M.models.(keys{i}).replay_wall_s_per_simulated_s = si.wall_s / si.sim_seconds;
    fprintf('%-14s torque %.3f/%.3f  med@0.5 %.3f/%.3f  rms@1 %.3f/%.3f  (%.1f s)\n', keys{i}, ...
        tq.filtered.rmse, M.models.(keys{i}).replay_test_simscape.h0_5.median_abs_rad, ...
        M.models.(keys{i}).replay_test_simscape.h1.rms_rad, si.wall_s);
end
M.simscape_timing = struct('workload', sprintf('%d held-out windows x 1 s', M.n_test_windows), ...
    'simulated_s', M.n_test_windows * 1.0, 'mode', 'Simulink fast restart, serial, one 1 s window per simulation', ...
    'solver', get_param(mdl, 'Solver'), 'reltol', reltol, 'abstol', abstol, ...
    'wall_s_per_simulated_s_median_over_models', median(cellfun(@(k) ...
    M.models.(k).replay_wall_s_per_simulated_s, keys)));
set_param(mdl, 'FastRestart', 'off'); close_system(mdl, 0);

v = ver;
pick = {'MATLAB', 'Simulink', 'Simscape', 'Simscape Multibody', 'Optimization Toolbox'};
for i = 1:numel(pick)
    j = find(strcmp({v.Name}, pick{i}), 1);
    M.environment.products.(matlab.lang.makeValidName(pick{i})) = [v(j).Version ' ' v(j).Release];
end
M.environment.matlab_version = version;
M.runtime_s = toc(t_all);

out = fullfile(root, 'results', 'simscape');
if smoke, out = cache; end
writejson(fullfile(out, 'metrics.json'), M);
writejson(fullfile(out, 'params.json'), struct('simscape_ls', p_ls, 'simscape_est', p_est));
fprintf('wrote results/simscape/metrics.json and params.json (%.0f s)\n', M.runtime_s);
end

function tau = predict(beta, tr)
v = tr.valid;
R = dp_regressor(tr.q(v, :), tr.qd(v, :), tr.qdd(v, :));
tau = [squeeze(R(:, 1, :)) * beta, squeeze(R(:, 2, :)) * beta];
end

function p = withx(p0, x, free)
p = p0;
for i = 1:numel(free), p.(free{i}) = x(i); end
p.arm1 = p.arm2;
end

function writejson(f, s)
fid = fopen(f, 'w'); fprintf(fid, '%s\n', jsonencode(s, 'PrettyPrint', true)); fclose(fid);
end

function x = getf(s, f, d)
if isfield(s, f), x = s.(f); else, x = d; end
end

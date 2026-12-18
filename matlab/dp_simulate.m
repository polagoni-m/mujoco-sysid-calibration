function [Q, info] = dp_simulate(mdl, p, q0, qd0, ctrl, opts)
%DP_SIMULATE Open-loop replay windows in the Simscape Multibody model.
%
%   Q = dp_simulate(mdl, p, q0, qd0, ctrl)
%
%   mdl   model from build_dp_model (built with one copy if not loaded)
%   p     parameter struct (dp_params)
%   q0    B x 2 initial joint angles [rad]       qd0  B x 2 initial rates [rad/s]
%   ctrl  B x H x 2 motor torque [N m], held constant over each 2 ms sample
%   Q     B x H x 2 simulated joint angles at t = dt, 2 dt, ..., H dt
%
% Same convention as P23's rollout.WindowSim: window b starts from the
% filtered measured state, ctrl(b,k,:) acts during step k, and Q(b,k,:) is
% the angle after that step. If the model holds N pendulum copies, N windows
% run in one simulation. The model runs in fast restart; parameters and
% initial states are run-time parameters, so nothing is recompiled.

if nargin < 6, opts = struct(); end
reltol = getf(opts, 'RelTol', 1e-6);
abstol = getf(opts, 'AbsTol', 1e-8);
B = size(q0, 1); H = size(ctrl, 2);
v = dp_vars(p);
if isfield(opts, 'overrides')          % e.g. struct('dp_g', 0) for a gravity-off check
    f = fieldnames(opts.overrides);
    for i = 1:numel(f), v.(f{i}) = opts.overrides.(f{i}); end
end
dt = v.dp_dt;
t = (0:H-1)' * dt;
names = fieldnames(v);

if ~bdIsLoaded(mdl), build_dp_model(mdl, 1); end
N = numel(find_system(mdl, 'SearchDepth', 1, 'RegExp', 'on', 'Name', '^J1_\d+$'));
% In fast restart the output-time grid of the first run is kept, so a new
% window length needs a fresh initialisation.
persistent lastH
if isempty(lastH), lastH = containers.Map(); end
if ~isKey(lastH, mdl) || lastH(mdl) ~= H || strcmp(get_param(mdl, 'FastRestart'), 'off')
    set_param(mdl, 'FastRestart', 'off');
    lastH(mdl) = H;
end
set_param(mdl, 'FastRestart', 'on');
nb = ceil(B / N);
in(1:nb) = Simulink.SimulationInput(mdl);
for j = 1:nb
    idx = (j - 1) * N + (1:N);
    idx(idx > B) = B;                  % pad the last batch by repeating a window
    u = permute(ctrl(idx, :, :), [2 3 1]);          % H x 2 x N
    s = in(j);
    for i = 1:numel(names), s = s.setVariable(names{i}, v.(names{i})); end
    s = s.setVariable('dp_q0', q0(idx, :));
    s = s.setVariable('dp_qd0', qd0(idx, :));
    s = s.setVariable('dp_tstop', H * dt);
    s = s.setVariable('dp_tout', (1:H)' * dt);
    s = s.setVariable('dp_reltol', reltol);
    s = s.setVariable('dp_abstol', abstol);
    s = s.setVariable('dp_u', [t reshape(u, H, 2 * N)]);
    in(j) = s;
end
tic;
out = sim(in, 'ShowProgress', 'off', 'UseFastRestart', 'on', 'StopOnError', 'off');
info.wall_s = toc;
Q = nan(B, H, 2);
info.n_failed = 0;
for j = 1:nb
    idx = (j - 1) * N + (1:N);
    keep = idx <= B;
    o = out(j);
    if ~isempty(o.ErrorMessage)
        info.n_failed = info.n_failed + nnz(keep);
        info.last_error = o.ErrorMessage;
        continue
    end
    y = o.yout{1}.Values;                % outport 1 = joint angles of every copy
    tt = y.Time; yy = y.Data;
    [ok, k] = ismembertol((1:H)' * dt, tt, 1e-9);
    if ~all(ok)
        error('dp_simulate:outputTimes', 'simulation output is missing requested times');
    end
    yy = yy(k, :);
    yy = permute(reshape(yy, H, 2, N), [3 1 2]);     % N x H x 2
    Q(idx(keep), :, :) = yy(keep, :, :);
end
info.sim_seconds = B * H * dt;
info.copies_per_run = N;
end

function x = getf(s, f, d)
if isfield(s, f), x = s.(f); else, x = d; end
end

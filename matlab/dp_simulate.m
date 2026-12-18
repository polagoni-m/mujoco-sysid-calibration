function [Q, info] = dp_simulate(mdl, p, q0, qd0, ctrl, opts)
%DP_SIMULATE Open-loop replay windows in the Simscape Multibody model.
%
%   Q = dp_simulate(mdl, p, q0, qd0, ctrl)
%
%   p     parameter struct (dp_params)
%   q0    B x 2 initial joint angles [rad]       qd0  B x 2 initial rates [rad/s]
%   ctrl  B x H x 2 motor torque [N m], held constant over each 2 ms sample
%   Q     B x H x 2 simulated joint angles at t = dt, 2 dt, ..., H dt
%
% Same convention as P23's rollout.WindowSim: window b starts from the
% filtered measured state, ctrl(b,k,:) acts during step k, and Q(b,k,:) is
% the angle after that step. The model runs in fast restart; parameters and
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

if ~bdIsLoaded(mdl), build_dp_model(mdl); end
set_param(mdl, 'FastRestart', 'on');
in(1:B) = Simulink.SimulationInput(mdl);
for b = 1:B
    s = in(b);
    for i = 1:numel(names), s = s.setVariable(names{i}, v.(names{i})); end
    s = s.setVariable('dp_q0', q0(b, :));
    s = s.setVariable('dp_qd0', qd0(b, :));
    s = s.setVariable('dp_tstop', H * dt);
    s = s.setVariable('dp_tout', (1:H)' * dt);
    s = s.setVariable('dp_reltol', reltol);
    s = s.setVariable('dp_abstol', abstol);
    s = s.setVariable('dp_u', [t squeeze(ctrl(b, :, :))]);
    in(b) = s;
end
tic;
out = sim(in, 'ShowProgress', 'off', 'UseFastRestart', 'on', 'StopOnError', 'off');
info.wall_s = toc;
Q = nan(B, H, 2);
info.n_failed = 0;
for b = 1:B
    o = out(b);
    if ~isempty(o.ErrorMessage)
        info.n_failed = info.n_failed + 1;
        continue
    end
    y = o.yout{1}.Values;                % outport 1 = joint angles
    tt = y.Time; yy = y.Data;
    [ok, idx] = ismembertol((1:H)' * dt, tt, 1e-9);
    if all(ok)
        Q(b, :, :) = reshape(yy(idx, :), [1 H 2]);
    else
        Q(b, :, :) = reshape(interp1(tt, yy, (1:H)' * dt), [1 H 2]);
    end
end
info.sim_seconds = B * H * dt;
end

function x = getf(s, f, d)
if isfield(s, f), x = s.(f); else, x = d; end
end

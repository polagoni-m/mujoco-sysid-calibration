function res = run_crosscheck(root)
%RUN_CROSSCHECK Forward-dynamics cross-check of the Simscape model against MuJoCo.
%
% Reads results/simscape/crosscheck_mujoco.json (written by
% scripts/simscape_mujoco_reference.py), drives the Simscape Multibody model
% with the same synthetic torque from the same initial state and parameter
% sets, and writes results/simscape/crosscheck.json with the largest joint
% angle difference over the first 1, 2 and 5 s against each MuJoCo variant.
% No dataset is needed.

if nargin < 1, root = dp_root(); end
ref = jsondecode(fileread(fullfile(root, 'results', 'simscape', 'crosscheck_mujoco.json')));
tau = ref.tau;                         % n x 2
n = size(tau, 1);
every = ref.save_every;
idx = every:every:n;
t = ref.t(:);
sets = fieldnames(ref.sets);
mdl = 'dp_forward';
build_dp_model(mdl);
opts = struct('RelTol', 1e-10, 'AbsTol', 1e-12);
res = struct('description', ['max |q_simscape - q_mujoco| [rad] over the first T seconds; ' ...
    'synthetic torque, 5 s, same initial state'], 'reltol', opts.RelTol, ...
    'abstol', opts.AbsTol, 'solver', get_param(mdl, 'Solver'), 'sets', struct());
for s = 1:numel(sets)
    key = sets{s};
    p = ref.sets.(key).params;
    ctrl = reshape(tau, [1 n 2]);
    [Q, info] = dp_simulate(mdl, p, ref.q0(:)', ref.qd0(:)', ctrl, opts);
    qs = squeeze(Q(1, idx, :));
    variants = fieldnames(ref.sets.(key).q);
    r = struct('wall_s', info.wall_s);
    for v = 1:numel(variants)
        qm = ref.sets.(key).q.(variants{v});
        e = abs(qs - qm);
        for T = [1 2 5]
            k = t <= T + 1e-9;
            r.(variants{v}).(sprintf('max_abs_rad_%gs', T)) = max(e(k, :), [], 1);
        end
    end
    r.q_simscape_at_5s = qs(end, :);
    res.sets.(matlab.lang.makeValidName(key)) = r;
    res.set_names{s} = key;
end
set_param(mdl, 'FastRestart', 'off');
close_system(mdl, 0);
out = fullfile(root, 'results', 'simscape', 'crosscheck.json');
fid = fopen(out, 'w'); fprintf(fid, '%s\n', jsonencode(res, 'PrettyPrint', true)); fclose(fid);
fprintf('wrote %s\n', 'results/simscape/crosscheck.json');
end

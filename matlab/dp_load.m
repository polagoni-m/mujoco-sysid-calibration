function [trs, split] = dp_load(root, names)
%DP_LOAD Preprocessed trajectories exported by scripts/simscape_export.py.
%
%   [trs, split] = dp_load(root)          all 14 runs, in split.train then split.test order
%   trs = dp_load(root, {'trajectory_02'})
%
% The .mat files hold P23's own preprocessing (resampled 2 ms grid, 5 Hz
% zero-phase low-pass, finite-difference rates, validity mask), so both
% simulators are fitted and scored on identical samples.
cache = fullfile(root, 'results', 'cache', 'simscape');
split = jsondecode(fileread(fullfile(cache, 'split.json')));
if nargin < 2, names = [split.train; split.test]; end
names = cellstr(names);
for i = numel(names):-1:1
    s = load(fullfile(cache, [names{i} '.mat']));
    trs(i) = struct('name', names{i}, 'role', strtrim(s.role), 't', s.t(:), 'q', s.q, ...
        'qd', s.qd, 'qdd', s.qdd, 'tau', s.tau, 'tau_raw', s.tau_raw, 'q_raw', s.q_raw, ...
        'valid', logical(s.valid(:)));
end
end

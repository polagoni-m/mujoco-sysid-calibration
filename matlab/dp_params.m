function p = dp_params(name, root)
%DP_PARAMS Physical parameter set in P23's convention (see src/mjsysid/params.py).
%
%   p = dp_params('nominal')       bill-of-materials model (models/double_pendulum.xml)
%   p = dp_params('ls_physical')   any key of results/params.json written by P23
%
% Fields: m1 c1y c1z I1 m2 c2y c2z I2 arm1 arm2 b1 b2 fc1 fc2 o1 o2 (SI units,
% MJCF frame: hinge about x, links along -z at q = 0).

if nargin < 2, root = dp_root(); end
if strcmp(name, 'nominal')
    p = struct('m1', 0.485, 'c1y', 0, 'c1z', -0.2, 'I1', 1e-6, ...
        'm2', 0.5, 'c2y', 0, 'c2z', -0.3, 'I2', 1e-6, ...
        'arm1', 0, 'arm2', 0, 'b1', 0, 'b2', 0, 'fc1', 0, 'fc2', 0, 'o1', 0, 'o2', 0);
    return
end
all = jsondecode(fileread(fullfile(root, 'results', 'params.json')));
key = matlab.lang.makeValidName(name);
if ~isfield(all, key)
    error('dp_params:unknown', 'no parameter set "%s" in results/params.json', name);
end
p = all.(key);
end

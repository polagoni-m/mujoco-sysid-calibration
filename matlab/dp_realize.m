function p = dp_realize(beta, m1, m2, l1)
%DP_REALIZE One physical parameter set with the given base parameters (port of params.realize).
%
% m1, m2 and the split of J1 into link inertia and shoulder armature are not
% identifiable; arm1 = a2 (same motor on both joints), m1 = m2 = 0.6 kg unless
% that would give a negative link inertia, in which case the mass is raised.
if nargin < 2, m1 = 0.6; end
if nargin < 3, m2 = 0.6; end
if nargin < 4, l1 = 0.2; end
b = num2cell(beta(:)');
[J1, X1, Z1, J2, X2, Z2, a2, b1, b2, fc1, fc2, o1, o2] = b{:};
arm1 = max(a2, 0);
h2 = X2^2 + Z2^2;
if J2 <= 0, error('dp_realize:J2', 'J2 <= 0: not realizable'); end
m2 = max(m2, h2 / J2 * 1.001);
h1 = X1^2 + (Z1 + m2 * l1)^2;
room = J1 - arm1 - m2 * l1^2;
if room <= 0, error('dp_realize:J1', 'J1 too small: not realizable'); end
if h1 / m1 > room, m1 = h1 / room * 1.001; end
p = struct('m1', m1, 'c1y', X1 / m1, 'c1z', (Z1 + m2 * l1) / m1, ...
    'I1', max(room - h1 / m1, 1e-7), 'm2', m2, 'c2y', X2 / m2, 'c2z', Z2 / m2, ...
    'I2', max(J2 - h2 / m2, 1e-7), 'arm1', arm1, 'arm2', max(a2, 0), ...
    'b1', max(b1, 0), 'b2', max(b2, 0), 'fc1', max(fc1, 0), 'fc2', max(fc2, 0), ...
    'o1', o1, 'o2', o2);
end

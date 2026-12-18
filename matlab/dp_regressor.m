function Y = dp_regressor(q, qd, qdd, l1, g, vs)
%DP_REGRESSOR Inverse-dynamics regressor, tau_meas = Y * beta (port of src/mjsysid/regressor.py).
%
%   Y = dp_regressor(q, qd, qdd)   q, qd, qdd are N x 2; Y is N x 2 x 13
%
% Base parameters (dp_base_names): J1 X1 Z1 J2 X2 Z2 a2 b1 b2 fc1 fc2 o1 o2.
% Rigid body part derived from the Lagrangian of the MJCF (docs/MODEL.md),
% friction b*qd + fc*tanh(qd/vs), actuator offset -o.

if nargin < 4, l1 = 0.2; end
if nargin < 5, g = 9.81; end
if nargin < 6, vs = 0.02; end
q1 = q(:, 1); q2 = q(:, 2);
v1 = qd(:, 1); v2 = qd(:, 2);
a1 = qdd(:, 1); a2 = qdd(:, 2);
s1 = sin(q1); c1 = cos(q1); s2 = sin(q2); c2 = cos(q2);
s12 = sin(q1 + q2); c12 = cos(q1 + q2);
k_x = -l1 * s2; k_z = -l1 * c2;
kp_x = -l1 * c2; kp_z = l1 * s2;
cor1 = 2 * v1 .* v2 + v2.^2;
cor2 = -(v1.^2);
N = size(q, 1);
Y = zeros(N, 2, 13);
% columns: 1 J1, 2 X1, 3 Z1, 4 J2, 5 X2, 6 Z2, 7 a2, 8 b1, 9 b2, 10 fc1, 11 fc2, 12 o1, 13 o2
Y(:, 1, 1) = a1;
Y(:, 1, 2) = g * c1;
Y(:, 1, 3) = -g * s1;
Y(:, 1, 4) = a1 + a2;
Y(:, 1, 5) = k_x .* (2 * a1 + a2) + kp_x .* cor1 + g * c12;
Y(:, 1, 6) = k_z .* (2 * a1 + a2) + kp_z .* cor1 - g * s12;
Y(:, 1, 8) = v1;
Y(:, 1, 10) = tanh(v1 / vs);
Y(:, 1, 12) = -1;
Y(:, 2, 4) = a1 + a2;
Y(:, 2, 5) = k_x .* a1 + kp_x .* cor2 + g * c12;
Y(:, 2, 6) = k_z .* a1 + kp_z .* cor2 - g * s12;
Y(:, 2, 7) = a2;
Y(:, 2, 9) = v2;
Y(:, 2, 11) = tanh(v2 / vs);
Y(:, 2, 13) = -1;
end

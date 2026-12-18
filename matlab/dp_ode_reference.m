function Q = dp_ode_reference(p, q0, qd0, tau, dt)
%DP_ODE_REFERENCE Third, independent forward simulation: ode113 on the regressor dynamics.
%
%   Q = dp_ode_reference(p, q0, qd0, tau)   tau is n x 2, held over each dt (2 ms)
%   Q is n x 2, the joint angles at t = dt, 2 dt, ..., n dt.
%
% tau_meas = M(q) qdd + h(q, qd) with M and h read off dp_regressor, so this
% uses the hand-derived equations of motion and the same tanh friction, and
% neither MuJoCo nor Simscape. Used to arbitrate the forward cross-check.
if nargin < 5, dt = 0.002; end
beta = dp_base(p);
n = size(tau, 1);
Q = zeros(n, 2);
x = [q0(:); qd0(:)];
o = odeset('RelTol', 1e-11, 'AbsTol', 1e-13);
for k = 1:n
    u = tau(k, :)';
    [~, X] = ode113(@(t, x) f(x, u), [0 dt / 2 dt], x, o);
    x = X(end, :)';
    Q(k, :) = x(1:2)';
end

    function dx = f(x, u)
        q = x(1:2)'; qd = x(3:4)';
        z = [0 0];
        h = squeeze(dp_regressor(q, qd, z)) * beta;          % 2 x 1
        g0 = squeeze(dp_regressor(q, z, z)) * beta;
        M = [squeeze(dp_regressor(q, z, [1 0])) * beta - g0, ...
             squeeze(dp_regressor(q, z, [0 1])) * beta - g0];
        dx = [x(3:4); M \ (u - h)];
    end
end

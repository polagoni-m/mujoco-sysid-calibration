function [p, info] = dp_fit_physical(Y, y, p0)
%DP_FIT_PHYSICAL Bounded least squares in physical parameters (port of identify.fit_physical).
%
% Same torque residual as OLS, Y * beta(p) - y, but parameterised by
% physically meaningful quantities with bounds, solved with lsqnonlin
% (trust-region-reflective). m1, m2 stay fixed; arm1 is tied to arm2.

free = {'c1y', 'c1z', 'I1', 'c2y', 'c2z', 'I2', 'arm2', 'b1', 'b2', 'fc1', 'fc2', 'o1', 'o2'};
lo = [-0.1 -0.4 1e-7 -0.1 -0.5 1e-7 0 0 0 0 0 -0.5 -0.5];
hi = [0.1 0 0.05 0.1 0 0.05 0.02 1 1 1 1 0.5 0.5];
x0 = cellfun(@(k) p0.(k), free);
span = hi - lo;
x0 = min(max(x0, lo + 1e-6 * span), hi - 1e-6 * span);
opts = optimoptions('lsqnonlin', 'Algorithm', 'trust-region-reflective', ...
    'SpecifyObjectiveGradient', true, 'FunctionTolerance', 1e-12, ...
    'StepTolerance', 1e-12, 'OptimalityTolerance', 1e-12, ...
    'MaxIterations', 2000, 'Display', 'off');
[x, resnorm, ~, flag, out] = lsqnonlin(@resid, x0, lo, hi, opts);
p = withx(p0, x, free);
tol = 1e-6 * span + 1e-9;
info = struct('cost', resnorm / 2, 'exitflag', flag, 'iterations', out.iterations, ...
    'active_bounds', {free(min(x - lo, hi - x) < tol)});

    function [r, J] = resid(x)
        q = withx(p0, x, free);
        r = Y * dp_base(q) - y;
        if nargout > 1
            % d beta / d x (analytic; base parameters are polynomial in x)
            D = zeros(13, numel(free));
            m1 = q.m1; m2 = q.m2;
            D(1, 1) = 2 * m1 * q.c1y; D(2, 1) = m1;              % c1y
            D(1, 2) = 2 * m1 * q.c1z; D(3, 2) = m1;              % c1z
            D(1, 3) = 1;                                         % I1
            D(4, 4) = 2 * m2 * q.c2y; D(5, 4) = m2;              % c2y
            D(4, 5) = 2 * m2 * q.c2z; D(6, 5) = m2;              % c2z
            D(4, 6) = 1;                                         % I2
            D(1, 7) = 1; D(7, 7) = 1;                            % arm2 (= arm1)
            for i = 8:13, D(i, i) = 1; end                       % b1 b2 fc1 fc2 o1 o2
            J = Y * D;
        end
    end
end

function p = withx(p0, x, free)
p = p0;
for i = 1:numel(free), p.(free{i}) = x(i); end
p.arm1 = p.arm2;
end

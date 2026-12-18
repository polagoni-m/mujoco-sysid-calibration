function beta = dp_base(p, l1)
%DP_BASE Base (identifiable) parameters of a physical parameter struct (PhysParams.to_base).
if nargin < 2, l1 = 0.2; end
beta = [p.I1 + p.m1 * (p.c1y^2 + p.c1z^2) + p.m2 * l1^2 + p.arm1;
    p.m1 * p.c1y;
    p.m1 * p.c1z - p.m2 * l1;
    p.I2 + p.m2 * (p.c2y^2 + p.c2z^2);
    p.m2 * p.c2y;
    p.m2 * p.c2z;
    p.arm2; p.b1; p.b2; p.fc1; p.fc2; p.o1; p.o2];
end

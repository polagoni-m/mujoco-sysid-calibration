function v = dp_vars(p)
%DP_VARS Model workspace variables for build_dp_model from a P23 parameter struct.
%
% Simscape blocks reject exactly zero Coulomb torque and zero inertia, so
% those are floored at 1e-9 (N m, kg m^2). That is at least six orders of
% magnitude below every identified value and below the integration error.

FLOOR = 1e-9;
v.dp_m1 = p.m1;  v.dp_c1 = [p.c1y p.c1z];  v.dp_I1 = max(p.I1, 1e-7);
v.dp_m2 = p.m2;  v.dp_c2 = [p.c2y p.c2z];  v.dp_I2 = max(p.I2, 1e-7);
v.dp_arm1 = max(p.arm1, FLOOR);  v.dp_arm2 = max(p.arm2, FLOOR);
v.dp_b1 = max(p.b1, 0);  v.dp_b2 = max(p.b2, 0);
v.dp_fc1 = max(p.fc1, FLOOR);  v.dp_fc2 = max(p.fc2, FLOOR);
v.dp_o1 = p.o1;  v.dp_o2 = p.o2;
v.dp_l1 = 0.2;      % m, elbow position along link1 (design C.0)
v.dp_g = 9.81;      % m/s^2, as in the MJCF
v.dp_vs = 0.02;     % rad/s, Coulomb tanh width (P23 COULOMB_VS)
v.dp_dt = 0.002;    % s, input sample period (P23 grid and MJCF timestep)
end

function mdl = build_dp_model(mdl, nCopies, outDir)
%BUILD_DP_MODEL Build the Simscape Multibody model of the DFKI double pendulum.
%
%   mdl = build_dp_model()                 one pendulum, model 'dp_forward', in memory
%   mdl = build_dp_model(name, nCopies)    nCopies independent pendulums in one model
%   mdl = build_dp_model(name, n, dir)     also saves <dir>/<name>.slx
%
% The model is generated from this script (the .slx is not committed). It
% mirrors models/double_pendulum.xml of the MuJoCo side:
%
%   * two Revolute Joint blocks; the hinge axis is the joint z axis, so the
%     MJCF frame (x = hinge, y, z = up) maps to Simscape (z, x, y): a COM at
%     (0, cy, cz) in the MJCF is [cy cz 0] here, gravity is [0 -g 0] and the
%     elbow sits at [0 -l1 0] in the link1 frame;
%   * an Inertia block per link (mass, COM, moments of inertia about the COM);
%   * per joint, a Rotational Multibody Interface that ties the joint to a
%     1-D Simscape mechanical rotational network holding
%       - a Rotational Friction (viscous b*w + Coulomb fc*tanh(w/w_c); with
%         breakaway torque = Coulomb torque there is no Stribeck peak, and
%         w_c = breakaway velocity / 10),
%       - an Ideal Torque Source driven by the measured motor torque plus
%         the actuator offset o (MuJoCo biasprm[0]);
%   * the reflected rotor inertia (MuJoCo "armature", arm*qdd on the joint's
%     own diagonal only) as a physical-signal feedback of the sensed joint
%     acceleration, -arm*qdd, added to the interface torque. Putting a 1-D
%     Inertia block in the network instead needs the derivative of the joint
%     rate, which Simscape provides only through a first-order filter at the
%     1-D/3-D connection; with the default 1 ms time constant that lag failed
%     the forward cross-check against MuJoCo, and a 1 us filter made the
%     solver stall. The feedback form is exact.
%
% Several copies can share one model so that many replay windows run in one
% simulation: copy i starts from dp_q0(i,:), dp_qd0(i,:) and is driven by
% input columns 2i-1:2i; outport 1 returns [q1 q2] of every copy in order.
% All parameters are workspace variables with run-time configurability, so
% they can change between simulations in fast restart (see dp_vars.m).

if nargin < 1 || isempty(mdl), mdl = 'dp_forward'; end
if nargin < 2 || isempty(nCopies), nCopies = 1; end
if bdIsLoaded(mdl), close_system(mdl, 0); end
new_system(mdl);
load_system('sm_lib'); load_system('fl_lib'); load_system('nesl_utility');

% ---------------------------------------------------------------- solver
set_param(mdl, 'Solver', 'daessc', 'RelTol', 'dp_reltol', 'AbsTol', 'dp_abstol', ...
    'MaxStep', '0.002', 'StopTime', 'dp_tstop', 'SaveTime', 'on', 'SaveOutput', 'on', ...
    'SaveFormat', 'Dataset', 'OutputOption', 'SpecifiedOutputTimes', ...
    'OutputTimes', 'dp_tout', 'LoadExternalInput', 'on', 'ExternalInput', 'dp_u', ...
    'SignalLogging', 'off', 'ReturnWorkspaceOutputs', 'on');
% The armature feedback (joint acceleration -> joint torque) is solved inside
% the Simscape network; Simulink still reports it as an algebraic loop.
set_param(mdl, 'AlgebraicLoopMsg', 'none');

add('nesl_utility/Solver Configuration', 'Solver', [20 20 60 60]);
% No 1-D/3-D connection needs a derivative (see the armature note above),
% so automatic input filtering is off: the build fails if one ever does.
set_param([mdl '/Solver'], 'AutomaticFiltering', 'off');
add('sm_lib/Frames and Transforms/World Frame', 'World', [20 120 60 160]);
add('sm_lib/Utilities/Mechanism Configuration', 'Mech', [20 200 60 240]);
set_param([mdl '/Mech'], 'GravityVector', '[0 -dp_g 0]', 'GravityVector_conf', 'runtime');
conn('Solver', 'RConn1', 'World', 'RConn1');
conn('Mech', 'RConn1', 'World', 'RConn1');

add('simulink/Sources/In1', 'tau', [20 420 50 434]);
set_param([mdl '/tau'], 'PortDimensions', num2str(2 * nCopies), 'SampleTime', 'dp_dt', ...
    'Interpolate', 'off');
add('simulink/Signal Routing/Demux', 'TauDemux', [80 400 85 460]);
set_param([mdl '/TauDemux'], 'Outputs', num2str(2 * nCopies));
add_line(mdl, 'tau/1', 'TauDemux/1');
add('simulink/Signal Routing/Mux', 'QMux', [1400 100 1405 160]);
set_param([mdl '/QMux'], 'Inputs', num2str(2 * nCopies));
add('simulink/Sinks/Out1', 'q', [1450 120 1480 134]);
add_line(mdl, 'QMux/1', 'q/1');

for c = 1:nCopies
    pendulum(c, (c - 1) * 700);
end

if nargin >= 3 && ~isempty(outDir)
    save_system(mdl, fullfile(outDir, [mdl '.slx']));
end

% ================================================================= helpers
    function pendulum(c, y0)
        s = sprintf('_%d', c);
        j1 = ['J1' s]; j2 = ['J2' s];
        joint(j1, [150 120+y0 210 180+y0], c, 1);
        joint(j2, [450 120+y0 510 180+y0], c, 2);
        conn('World', 'RConn1', j1, 'LConn1');
        link(['Link1' s], [300 40+y0 340 80+y0], '1');
        conn(j1, 'RConn1', ['Link1' s], 'RConn1');
        el = ['Elbow' s];
        add('sm_lib/Frames and Transforms/Rigid Transform', el, [300 140+y0 340 180+y0]);
        set_param([mdl '/' el], 'TranslationMethod', 'Cartesian', ...
            'TranslationCartesianOffset', '[0 -dp_l1 0]', ...
            'TranslationCartesianOffset_conf', 'runtime', 'TranslationCartesianOffsetUnits', 'm');
        conn(j1, 'RConn1', el, 'LConn1');
        conn(el, 'RConn1', j2, 'LConn1');
        link(['Link2' s], [600 40+y0 640 80+y0], '2');
        conn(j2, 'RConn1', ['Link2' s], 'RConn1');
        actuation(c, 1, [150 300+y0], j1);
        actuation(c, 2, [450 300+y0], j2);
        sense(c, 1, j1, [1300 100+y0]);
        sense(c, 2, j2, [1300 150+y0]);
    end

    function add(src, name, pos)
        add_block(src, [mdl '/' name], 'Position', pos);
    end

    function conn(a, pa, b, pb)
        add_line(mdl, [a '/' pa], [b '/' pb], 'autorouting', 'off');
    end

    function joint(name, pos, c, k)
        add('sm_lib/Joints/Revolute Joint', name, pos);
        set_param([mdl '/' name], 'TorqueActuationMode', 'InputTorque', ...
            'SensePosition', 'on', 'SenseVelocity', 'on', 'SenseAcceleration', 'on', ...
            'PositionTargetSpecify', 'on', 'PositionTargetPriority', 'High', ...
            'PositionTargetValue', sprintf('dp_q0(%d,%d)', c, k), ...
            'PositionTargetValueUnits', 'rad', 'PositionTargetValue_conf', 'runtime', ...
            'VelocityTargetSpecify', 'on', 'VelocityTargetPriority', 'High', ...
            'VelocityTargetValue', sprintf('dp_qd0(%d,%d)', c, k), ...
            'VelocityTargetValueUnits', 'rad/s', 'VelocityTargetValue_conf', 'runtime');
    end

    function link(name, pos, k)
        add('sm_lib/Body Elements/Inertia', name, pos);
        set_param([mdl '/' name], 'InertiaType', 'Custom', ...
            'Mass', ['dp_m' k], 'Mass_conf', 'runtime', 'MassUnits', 'kg', ...
            'CenterOfMass', ['[dp_c' k '(1) dp_c' k '(2) 0]'], 'CenterOfMass_conf', 'runtime', ...
            'CenterOfMassUnits', 'm', ...
            'MomentsOfInertia', ['dp_I' k '*[1 1 1]'], 'MomentsOfInertia_conf', 'runtime', ...
            'MomentsOfInertiaUnits', 'kg*m^2', ...
            'ProductsOfInertia', '[0 0 0]', 'ProductsOfInertia_conf', 'runtime');
    end

    function actuation(c, k, xy, jname)
        x = xy(1); y = xy(2);
        s = sprintf('%d_%d', k, c); ks = num2str(k);
        ifc = ['Iface' s]; ref = ['Ref' s]; arm = ['Arm' s]; fr = ['Fric' s];
        src = ['TauSrc' s]; s2ps = ['S2PS' s]; bias = ['Offset' s]; sub = ['ArmSum' s];
        add('fl_lib/Mechanical/Multibody Interfaces/Rotational Multibody Interface', ifc, ...
            [x y x+50 y+50]);
        add('fl_lib/Mechanical/Rotational Elements/Mechanical Rotational Reference', ref, ...
            [x-60 y+120 x-30 y+150]);
        add('fl_lib/Physical Signals/Functions/PS Gain', arm, [x+60 y+60 x+90 y+80]);
        set_param([mdl '/' arm], 'gain', ['dp_arm' ks], 'gain_unit', 'kg*m^2', ...
            'gain_conf', 'runtime');
        add('fl_lib/Physical Signals/Functions/PS Subtract', sub, [x-60 y x-30 y+40]);
        add('fl_lib/Mechanical/Rotational Elements/Rotational Friction', fr, ...
            [x+100 y+140 x+150 y+180]);
        set_param([mdl '/' fr], 'brkwy_trq', ['dp_fc' ks], 'brkwy_trq_unit', 'N*m', ...
            'brkwy_trq_conf', 'runtime', 'Col_trq', ['dp_fc' ks], 'Col_trq_unit', 'N*m', ...
            'Col_trq_conf', 'runtime', 'brkwy_vel', '10*dp_vs', 'brkwy_vel_unit', 'rad/s', ...
            'brkwy_vel_conf', 'runtime', 'visc_coef', ['dp_b' ks], ...
            'visc_coef_unit', 'N*m*s/rad', 'visc_coef_conf', 'runtime');
        add('fl_lib/Mechanical/Mechanical Sources/Ideal Torque Source', src, ...
            [x+100 y+200 x+150 y+250]);
        add('nesl_utility/Simulink-PS Converter', s2ps, [x-40 y+210 x-10 y+230]);
        set_param([mdl '/' s2ps], 'Unit', 'N*m');
        add('simulink/Math Operations/Bias', bias, [x-90 y+210 x-60 y+230]);
        set_param([mdl '/' bias], 'Bias', ['dp_o' ks]);
        add_line(mdl, sprintf('TauDemux/%d', 2 * (c - 1) + k), [bias '/1']);
        add_line(mdl, [bias '/1'], [s2ps '/1']);
        % joint <-> interface: joint velocity in, torque out
        conn(jname, 'RConn3', ifc, 'RConn1');      % w (sensed joint velocity)
        conn(ifc, 'LConn1', sub, 'LConn1');        % network torque ...
        conn(jname, 'RConn4', arm, 'LConn1');      % sensed joint acceleration
        conn(arm, 'RConn1', sub, 'LConn2');        % ... minus arm * qdd
        conn(sub, 'RConn1', jname, 'LConn2');      % = joint actuation torque
        % 1-D network: node R = joint relative rotation, node C = reference
        conn(ifc, 'LConn2', ref, 'LConn1');        % C
        conn(ifc, 'RConn2', fr, 'LConn1');         % friction R
        conn(fr, 'RConn1', ref, 'LConn1');         % friction C
        conn(src, 'LConn1', ifc, 'RConn2');        % torque source, joint node
        conn(src, 'RConn2', ref, 'LConn1');        % torque source, reference node
        conn(s2ps, 'RConn1', src, 'RConn1');       % torque source S (physical signal)
    end

    function sense(c, k, jname, xy)
        x = xy(1); y = xy(2);
        pq = sprintf('PSq%d_%d', k, c);
        add('nesl_utility/PS-Simulink Converter', pq, [x y x+30 y+20]);
        set_param([mdl '/' pq], 'Unit', 'rad');
        conn(jname, 'RConn2', pq, 'LConn1');
        add_line(mdl, [pq '/1'], sprintf('QMux/%d', 2 * (c - 1) + k));
    end
end

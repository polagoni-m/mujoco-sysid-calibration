function mdl = build_dp_model(mdl, outDir)
%BUILD_DP_MODEL Build the Simscape Multibody model of the DFKI double pendulum.
%
%   mdl = build_dp_model()            builds 'dp_forward' in memory
%   mdl = build_dp_model(name, dir)   also saves <dir>/<name>.slx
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
%     1-D/3-D connection; with the default 1 ms time constant that lag moved
%     the trajectories by about 3e-3 rad after 1 s against MuJoCo, and a 1 us
%     filter made the solver stall. The feedback form is exact.
%
% All parameters are workspace variables with run-time configurability, so
% they can be changed between simulations in fast restart. See dp_vars.m.

if nargin < 1 || isempty(mdl), mdl = 'dp_forward'; end
if bdIsLoaded(mdl), close_system(mdl, 0); end
new_system(mdl);
load_system('sm_lib'); load_system('fl_lib'); load_system('nesl_utility');

% ---------------------------------------------------------------- solver
set_param(mdl, 'Solver', 'daessc', 'RelTol', 'dp_reltol', 'AbsTol', 'dp_abstol', ...
    'MaxStep', '0.002', 'StopTime', 'dp_tstop', 'SaveTime', 'on', 'SaveOutput', 'on', ...
    'SaveFormat', 'Dataset', 'OutputOption', 'SpecifiedOutputTimes', ...
    'OutputTimes', 'dp_tout', 'LoadExternalInput', 'on', 'ExternalInput', 'dp_u', ...
    'SignalLogging', 'off', 'ReturnWorkspaceOutputs', 'on');

add('nesl_utility/Solver Configuration', 'Solver', [20 20 60 60]);
% No 1-D/3-D connection needs a derivative (see the armature note above),
% so automatic input filtering is off: the build fails if one ever does.
set_param([mdl '/Solver'], 'AutomaticFiltering', 'off');
add('sm_lib/Frames and Transforms/World Frame', 'World', [20 120 60 160]);
add('sm_lib/Utilities/Mechanism Configuration', 'Mech', [20 200 60 240]);
set_param([mdl '/Mech'], 'GravityVector', '[0 -dp_g 0]', 'GravityVector_conf', 'runtime');
conn('Solver', 'RConn1', 'World', 'RConn1');
conn('Mech', 'RConn1', 'World', 'RConn1');

% ---------------------------------------------------------------- joints and links
joint('J1', [150 120 210 180], '1');
joint('J2', [450 120 510 180], '2');
conn('World', 'RConn1', 'J1', 'LConn1');

link('Link1', [300 40 340 80], '1');
conn('J1', 'RConn1', 'Link1', 'RConn1');
add('sm_lib/Frames and Transforms/Rigid Transform', 'Elbow', [300 140 340 180]);
set_param([mdl '/Elbow'], 'TranslationMethod', 'Cartesian', ...
    'TranslationCartesianOffset', '[0 -dp_l1 0]', 'TranslationCartesianOffset_conf', 'runtime', ...
    'TranslationCartesianOffsetUnits', 'm');
conn('J1', 'RConn1', 'Elbow', 'LConn1');
conn('Elbow', 'RConn1', 'J2', 'LConn1');
link('Link2', [600 40 640 80], '2');
conn('J2', 'RConn1', 'Link2', 'RConn1');

% ---------------------------------------------------------------- inputs / outputs
add('simulink/Sources/In1', 'tau', [20 420 50 434]);
set_param([mdl '/tau'], 'PortDimensions', '2', 'SampleTime', 'dp_dt', 'Interpolate', 'off');
add('simulink/Signal Routing/Demux', 'TauDemux', [80 400 85 460]);
set_param([mdl '/TauDemux'], 'Outputs', '2');
add_line(mdl, 'tau/1', 'TauDemux/1');
actuation('1', [150 300], 'J1');
actuation('2', [450 300], 'J2');

add('simulink/Signal Routing/Mux', 'QMux', [800 100 805 160]);
set_param([mdl '/QMux'], 'Inputs', '2');
add('simulink/Signal Routing/Mux', 'QdMux', [800 200 805 260]);
set_param([mdl '/QdMux'], 'Inputs', '2');
add('simulink/Sinks/Out1', 'q', [850 120 880 134]);
add('simulink/Sinks/Out1', 'qd', [850 220 880 234]);
set_param([mdl '/qd'], 'Port', '2');
add_line(mdl, 'QMux/1', 'q/1');
add_line(mdl, 'QdMux/1', 'qd/1');
sense('1', 'J1', [700 100]);
sense('2', 'J2', [700 200]);

if nargin >= 2 && ~isempty(outDir)
    save_system(mdl, fullfile(outDir, [mdl '.slx']));
end

% ================================================================= helpers
    function add(src, name, pos)
        add_block(src, [mdl '/' name], 'Position', pos);
    end

    function conn(a, pa, b, pb)
        add_line(mdl, [a '/' pa], [b '/' pb], 'autorouting', 'on');
    end

    function joint(name, pos, k)
        add('sm_lib/Joints/Revolute Joint', name, pos);
        set_param([mdl '/' name], 'TorqueActuationMode', 'InputTorque', ...
            'SensePosition', 'on', 'SenseVelocity', 'on', 'SenseAcceleration', 'on', ...
            'PositionTargetSpecify', 'on', 'PositionTargetPriority', 'High', ...
            'PositionTargetValue', ['dp_q0(' k ')'], 'PositionTargetValueUnits', 'rad', ...
            'PositionTargetValue_conf', 'runtime', ...
            'VelocityTargetSpecify', 'on', 'VelocityTargetPriority', 'High', ...
            'VelocityTargetValue', ['dp_qd0(' k ')'], 'VelocityTargetValueUnits', 'rad/s', ...
            'VelocityTargetValue_conf', 'runtime');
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

    function actuation(k, xy, jname)
        x = xy(1); y = xy(2);
        ifc = ['Iface' k]; ref = ['Ref' k]; arm = ['Arm' k]; fr = ['Fric' k];
        src = ['TauSrc' k]; s2ps = ['S2PS' k]; bias = ['Offset' k];
        add('fl_lib/Mechanical/Multibody Interfaces/Rotational Multibody Interface', ifc, ...
            [x y x+50 y+50]);
        add('fl_lib/Mechanical/Rotational Elements/Mechanical Rotational Reference', ref, ...
            [x-60 y+120 x-30 y+150]);
        sub = ['ArmSum' k];
        add('fl_lib/Physical Signals/Functions/PS Gain', arm, [x+60 y+60 x+90 y+80]);
        set_param([mdl '/' arm], 'gain', ['dp_arm' k], 'gain_unit', 'kg*m^2', ...
            'gain_conf', 'runtime');
        add('fl_lib/Physical Signals/Functions/PS Subtract', sub, [x-60 y x-30 y+40]);
        add('fl_lib/Mechanical/Rotational Elements/Rotational Friction', fr, ...
            [x+100 y+140 x+150 y+180]);
        set_param([mdl '/' fr], 'brkwy_trq', ['dp_fc' k], 'brkwy_trq_unit', 'N*m', ...
            'brkwy_trq_conf', 'runtime', 'Col_trq', ['dp_fc' k], 'Col_trq_unit', 'N*m', ...
            'Col_trq_conf', 'runtime', 'brkwy_vel', '10*dp_vs', 'brkwy_vel_unit', 'rad/s', ...
            'brkwy_vel_conf', 'runtime', 'visc_coef', ['dp_b' k], ...
            'visc_coef_unit', 'N*m*s/rad', 'visc_coef_conf', 'runtime');
        add('fl_lib/Mechanical/Mechanical Sources/Ideal Torque Source', src, ...
            [x+100 y+200 x+150 y+250]);
        add('nesl_utility/Simulink-PS Converter', s2ps, [x-40 y+210 x-10 y+230]);
        set_param([mdl '/' s2ps], 'Unit', 'N*m');
        add('simulink/Math Operations/Bias', bias, [x-90 y+210 x-60 y+230]);
        set_param([mdl '/' bias], 'Bias', ['dp_o' k]);
        add_line(mdl, ['TauDemux/' k], [bias '/1'], 'autorouting', 'on');
        add_line(mdl, [bias '/1'], [s2ps '/1'], 'autorouting', 'on');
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

    function sense(k, jname, xy)
        x = xy(1); y = xy(2);
        pq = ['PSq' k]; pw = ['PSw' k];
        add('nesl_utility/PS-Simulink Converter', pq, [x y x+30 y+20]);
        set_param([mdl '/' pq], 'Unit', 'rad');
        add('nesl_utility/PS-Simulink Converter', pw, [x y+30 x+30 y+50]);
        set_param([mdl '/' pw], 'Unit', 'rad/s');
        conn(jname, 'RConn2', pq, 'LConn1');
        conn(jname, 'RConn3', pw, 'LConn1');
        add_line(mdl, [pq '/1'], ['QMux/' k], 'autorouting', 'on');
        add_line(mdl, [pw '/1'], ['QdMux/' k], 'autorouting', 'on');
    end
end

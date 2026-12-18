classdef TestModelBuild < matlab.unittest.TestCase
    % The Simscape Multibody model builds, compiles and has the right structure and signs.

    methods (TestClassSetup)
        function addPaths(tc)
            tc.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(fileparts(mfilename('fullpath')), '..')));
        end
    end

    methods (TestMethodTeardown)
        function closeModel(~)
            if bdIsLoaded('dp_test')
                set_param('dp_test', 'FastRestart', 'off');
                close_system('dp_test', 0);
            end
        end
    end

    methods (Test)
        function buildsWithExpectedBlocks(tc)
            build_dp_model('dp_test');
            joints = find_system('dp_test', 'ReferenceBlock', 'sm_lib/Joints/Revolute Joint');
            tc.verifyNumElements(joints, 2);
            ifc = find_system('dp_test', 'ReferenceBlock', ...
                sprintf('fl_lib/Mechanical/Multibody Interfaces/Rotational Multibody Interface'));
            tc.verifyNumElements(ifc, 2);
            fr = find_system('dp_test', 'ReferenceBlock', ...
                sprintf('fl_lib/Mechanical/Rotational Elements/Rotational Friction'));
            tc.verifyNumElements(fr, 2);
            % breakaway torque = Coulomb torque: no Stribeck peak, pure tanh Coulomb law
            for i = 1:2
                tc.verifyEqual(get_param(fr{i}, 'brkwy_trq'), get_param(fr{i}, 'Col_trq'));
            end
        end

        function compilesWithNominalParameters(tc)
            build_dp_model('dp_test');
            [Q, info] = dp_simulate('dp_test', dp_params('nominal'), [0.2 0], [0 0], zeros(1, 25, 2));
            tc.verifyEqual(info.n_failed, 0);
            tc.verifyTrue(all(isfinite(Q(:))));
        end

        function positiveTorqueGivesPositiveMotion(tc)
            % gravity off, from rest: +tau1 accelerates q1 positively, the elbow lags
            % (negative q2), and Coulomb friction slows the motion.
            build_dp_model('dp_test');
            p = dp_params('nominal');
            u = zeros(1, 50, 2); u(1, :, 1) = 0.5;
            o = struct('overrides', struct('dp_g', 0));
            Q = dp_simulate('dp_test', p, [0 0], [0 0], u, o);
            tc.verifyGreaterThan(Q(1, end, 1), 0);
            tc.verifyLessThan(Q(1, end, 2), 0);
            p.fc1 = 0.3;
            Qf = dp_simulate('dp_test', p, [0 0], [0 0], u, o);
            tc.verifyLessThan(Qf(1, end, 1), Q(1, end, 1));
            % rigid-body check from rest: q(0.1 s) ~ 0.5 * M^-1 tau * t^2 (MJCF at q = 0)
            M = [0.1444 0.075; 0.075 0.045];
            a = M \ [0.5; 0];
            tc.verifyEqual(squeeze(Q(1, end, :)), 0.5 * a * 0.1^2, 'RelTol', 0.05);
        end
    end
end

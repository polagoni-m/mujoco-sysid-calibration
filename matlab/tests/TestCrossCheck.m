classdef TestCrossCheck < matlab.unittest.TestCase
    % Forward cross-check: with identical parameters and the same friction law,
    % Simscape Multibody reproduces MuJoCo (RK4, 0.1 ms) over the first second.

    properties (Constant)
        TolRad = 1e-5      % max |q_simscape - q_mujoco| over 1 s, rad
    end

    properties (TestParameter)
        ParamSet = {'nominal', 'ls_physical', 'rollout_0.5s'}
    end

    properties
        Ref
    end

    methods (TestClassSetup)
        function setup(tc)
            here = fileparts(mfilename('fullpath'));
            tc.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(here, '..')));
            f = fullfile(dp_root(), 'results', 'simscape', 'crosscheck_mujoco.json');
            tc.Ref = jsondecode(fileread(f));
            build_dp_model('dp_cc');
        end
    end

    methods (TestClassTeardown)
        function teardown(~)
            if bdIsLoaded('dp_cc')
                set_param('dp_cc', 'FastRestart', 'off');
                close_system('dp_cc', 0);
            end
        end
    end

    methods (Test)
        function simscapeMatchesMujocoRk4(tc, ParamSet)
            r = tc.Ref;
            key = matlab.lang.makeValidName(ParamSet);
            n = round(1 / r.dt_input);
            every = r.save_every;
            p = r.sets.(key).params;
            Q = dp_simulate('dp_cc', p, r.q0(:)', r.qd0(:)', reshape(r.tau(1:n, :), [1 n 2]), ...
                struct('RelTol', 1e-10, 'AbsTol', 1e-12));
            qs = squeeze(Q(1, every:every:n, :));
            qm = r.sets.(key).q.rk4_tanh(1:size(qs, 1), :);
            tc.verifyLessThan(max(abs(qs(:) - qm(:))), tc.TolRad);
        end

        function regressorDynamicsMatchMujoco(tc)
            % the hand-derived equations used for route (a) agree with MuJoCo too
            r = tc.Ref;
            n = 100;
            p = r.sets.ls_physical.params;
            Qo = dp_ode_reference(p, r.q0(:)', r.qd0(:)', r.tau(1:n, :), r.dt_input);
            qm = r.sets.ls_physical.q.rk4_tanh(1:n / r.save_every, :);
            tc.verifyLessThan(max(max(abs(Qo(r.save_every:r.save_every:n, :) - qm))), 1e-8);
        end
    end
end

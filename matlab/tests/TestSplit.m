classdef TestSplit < matlab.unittest.TestCase
    % Split integrity: test runs 02, 05, 09, 13 are never used in either fit.

    properties
        Root
    end

    methods (TestClassSetup)
        function setup(tc)
            here = fileparts(mfilename('fullpath'));
            tc.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(here, '..')));
            tc.Root = dp_root();
        end
    end

    methods (Test)
        function committedMetricsExcludeTestRuns(tc)
            M = jsondecode(fileread(fullfile(tc.Root, 'results', 'simscape', 'metrics.json')));
            test = {'trajectory_02', 'trajectory_05', 'trajectory_09', 'trajectory_13'};
            tc.verifyEqual(sort(cellstr(M.split.test))', test);
            tc.verifyEmpty(intersect(cellstr(M.split.train), test));
            tc.verifyEmpty(intersect(cellstr(M.split.fit_trajectories_route_a), test));
            tc.verifyEmpty(intersect(cellstr(M.split.fit_trajectories_route_b), test));
            tc.verifyEqual(numel(M.split.train) + numel(M.split.test), 14);
        end

        function exportedWindowsComeFromTheRightRuns(tc)
            cache = fullfile(tc.Root, 'results', 'cache', 'simscape');
            tc.assumeTrue(isfile(fullfile(cache, 'split.json')), ...
                'dataset export not present (run scripts/simscape_export.py)');
            S = jsondecode(fileread(fullfile(cache, 'split.json')));
            WT = load(fullfile(cache, 'windows_test_1s.mat'), 'names', 'traj');
            WF = load(fullfile(cache, 'windows_train_fit.mat'), 'names', 'traj');
            tc.verifyEqual(sort(cellstr(WT.names)), sort(cellstr(S.test)));
            tc.verifyEqual(sort(cellstr(WF.names)), sort(cellstr(S.train)));
            tc.verifyEmpty(intersect(cellstr(WF.names), cellstr(S.test)));
            tc.verifyNumElements(WT.traj, 78);
        end
    end
end

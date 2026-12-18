function results = run_tests()
%RUN_TESTS Run the matlab.unittest suite in matlab/tests (local only; MATLAB is not in CI).
%
%   matlab -batch "addpath('matlab'); r = run_tests; exit(any([r.Failed]))"
import matlab.unittest.TestRunner
import matlab.unittest.TestSuite
here = fileparts(mfilename('fullpath'));
addpath(here);
suite = TestSuite.fromFolder(fullfile(here, 'tests'));
runner = TestRunner.withTextOutput('OutputDetail', matlab.unittest.Verbosity.Concise);
results = runner.run(suite);
t = table(results);
disp(t(:, {'Name', 'Passed', 'Failed', 'Incomplete', 'Duration'}));
fprintf('%d passed, %d failed, %d incomplete\n', nnz([results.Passed]), ...
    nnz([results.Failed]), nnz([results.Incomplete]));
end

classdef dp_metrics
%DP_METRICS Held-out metrics with P23's definitions (src/mjsysid/validate.py).

methods (Static)
    function [Y, y] = stack(trs, decimate)
        % Regressor rows of every valid sample (every 5th, as in identify.stack).
        if nargin < 2, decimate = 5; end
        Ys = {}; ys = {};
        for i = 1:numel(trs)
            idx = find(trs(i).valid); idx = idx(1:decimate:end);
            R = dp_regressor(trs(i).q(idx, :), trs(i).qd(idx, :), trs(i).qdd(idx, :));
            R = permute(R, [2 1 3]);                 % 2 x N x 13 -> rows j1,j2,j1,j2...
            Ys{end+1} = reshape(R, [], 13); %#ok<AGROW>
            ys{end+1} = reshape(trs(i).tau(idx, :)', [], 1); %#ok<AGROW>
        end
        Y = vertcat(Ys{:}); y = vertcat(ys{:});
    end

    function m = torque(pred_fn, trs)
        % pred_fn(tr) returns the predicted motor torque on the valid samples of tr.
        P = {}; F = {}; Rw = {};
        for i = 1:numel(trs)
            v = trs(i).valid;
            P{end+1} = pred_fn(trs(i)); %#ok<AGROW>
            F{end+1} = trs(i).tau(v, :); %#ok<AGROW>
            Rw{end+1} = trs(i).tau_raw(v, :); %#ok<AGROW>
        end
        P = vertcat(P{:}); F = vertcat(F{:}); Rw = vertcat(Rw{:});
        m.filtered.rmse = sqrt(mean((P - F).^2, 1));
        m.filtered.nrmse = m.filtered.rmse ./ std(F, 1, 1);
        m.raw.rmse = sqrt(mean((P - Rw).^2, 1));
        m.raw.nrmse = m.raw.rmse ./ std(Rw, 1, 1);
        m.n_samples = size(P, 1);
    end

    function out = replay(err, dt, horizons)
        % err is B x H x 2 (simulated - measured angle); NaN rows = failed windows.
        out = struct();
        for T = horizons
            k = round(T / dt);
            e = squeeze(err(:, k, :));
            ok = all(isfinite(e), 2);
            ef = e(ok, :);
            key = matlab.lang.makeValidName(sprintf('h%g', T));
            out.(key) = struct('horizon_s', T, 'rms_rad', sqrt(mean(ef.^2, 1)), ...
                'median_abs_rad', median(abs(ef), 1), 'n_windows', size(e, 1), ...
                'n_failed', sum(~ok));
        end
    end
end
end

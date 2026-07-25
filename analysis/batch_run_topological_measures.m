function batch_run_topological_measures(mat_dir, measure_funcs_dir, out_dir)
% Batch-run run_topological_measures over every topology .mat in a folder.
%
% For each *.mat produced by analysis/batch_topology.py (named
% "<run>__processX-best-acc.mat"), this:
%   1) writes one per-layer CSV  -> <out_dir>/<matbase>_layers.csv
%   2) collects that checkpoint's WHOLE-NETWORK (global, A_global) measures
% and finally aggregates every checkpoint's global measures into a single
% table -> <out_dir>/summary_global.csv (one row per checkpoint).
%
% INPUT
%   mat_dir           : folder with the .mat files (e.g. './analysis/topology')
%   measure_funcs_dir : folder holding compute_topological_measures_v3.m and
%                       lcp_corr_and_LCDP_bipartite.m (e.g. '~/Desktop')
%   out_dir           : (optional) output folder for the CSVs
%                       (default: <mat_dir>/measures)
%
% Example:
%   batch_run_topological_measures('./analysis/topology', '~/Desktop')

    if nargin < 2 || isempty(measure_funcs_dir)
        measure_funcs_dir = pwd;
    end
    if nargin < 3 || isempty(out_dir)
        out_dir = fullfile(mat_dir, 'measures');
    end
    if ~exist(out_dir, 'dir'); mkdir(out_dir); end
    addpath(measure_funcs_dir);

    files = dir(fullfile(mat_dir, '*.mat'));
    % Drop the *_global.mat outputs (written by run_topological_measures) so we
    % never treat a previous run's output as an input.
    files = files(~endsWith({files.name}, '_global.mat'));
    if isempty(files)
        error('No input .mat files found in %s', mat_dir);
    end

    % Fixed whole-network columns (aligned across checkpoints; missing -> NaN).
    fields = {'N','E','avgdeg','density','clustering','char_path', ...
              'efficiency_glob','assortativity','powerlaw_gamma','LCPcorr'};
    svarnames = [{'checkpoint'}, fields];
    srows = {};

    for k = 1:numel(files)
        matpath = fullfile(files(k).folder, files(k).name);
        [~, base, ~] = fileparts(files(k).name);
        fprintf('\n===== [%d/%d] %s =====\n', k, numel(files), base);

        layer_csv = fullfile(out_dir, [base '_layers.csv']);
        try
            [~, gm] = run_topological_measures(matpath, measure_funcs_dir, layer_csv);
        catch err
            warning('Failed on %s: %s', base, err.message);
            continue;
        end

        % Collect whole-network measures (present only if the .mat has A_global).
        if ~isempty(fieldnames(gm))
            row = cell(1, numel(fields));
            for i = 1:numel(fields)
                if isfield(gm, fields{i}) && isscalar(gm.(fields{i})) && isnumeric(gm.(fields{i}))
                    row{i} = double(gm.(fields{i}));
                else
                    row{i} = NaN;
                end
            end
            srows(end+1, :) = [{base}, row]; %#ok<AGROW>
        end
    end

    if ~isempty(srows)
        Tsum = cell2table(srows, 'VariableNames', svarnames);
        summary_csv = fullfile(out_dir, 'summary_global.csv');
        writetable(Tsum, summary_csv);
        fprintf('\n[OK] Whole-network summary (%d checkpoints) -> %s\n', ...
                size(srows, 1), summary_csv);
        disp(Tsum);
    else
        fprintf(['\n[note] No global (A_global) measures found in any .mat; ' ...
                 'only per-layer CSVs were written to %s\n'], out_dir);
    end

    % Also expose the last per-layer table if the caller wants it.
    T = Tsum;
end

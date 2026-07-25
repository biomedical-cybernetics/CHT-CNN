function [T, gm] = run_topological_measures(mat_path, measure_funcs_dir, out_csv)
% Run the network topological measures on each layer's bipartite topology
% exported by analysis/export_topology_mats.py.
%
% INPUT
%   mat_path          : path to topology.mat produced by the Python exporter
%                       (contains cell arrays: names{i}, bip{i} = [c_out x c_in],
%                        and vectors cout, cin, sparsity)
%   measure_funcs_dir : folder that contains compute_topological_measures_v3.m
%                       and lcp_corr_and_LCDP_bipartite.m (e.g. '~/Desktop')
%   out_csv           : (optional) path to write a results table as CSV
%
% For every Conv2d_CHT layer we compute:
%   * LCP-correlation (Pearson/Spearman) on the BIPARTITE adjacency B
%     -> lcp_corr_and_LCDP_bipartite(B, 0)   [this is the CH-theory signature]
%   * A set of general topological measures on the symmetric block adjacency
%     A = [0 B; B' 0] (undirected, zero-diagonal)
%     -> compute_topological_measures_v3(A, request)
%
% NB: bipartite graphs have no triangles, so 'clustering' on A will be ~0 by
%     construction; the meaningful local-community signal is LCPcorr on B.
%
% Example:
%   run_topological_measures('topology.mat', '~/Desktop', 'measures.csv')

    if nargin < 2 || isempty(measure_funcs_dir)
        measure_funcs_dir = pwd;
    end
    if nargin < 3
        out_csv = '';
    end
    addpath(measure_funcs_dir);

    S = load(mat_path);
    gm = struct();          % whole-network measures (empty unless A_global exists)
    n = numel(S.bip);

    % General measures to request from compute_topological_measures_v3.
    request = {'N','E','avgdeg','density','clustering','char_path', ...
               'efficiency_glob','assortativity','powerlaw_gamma','LCPcorr'};

    rows = {};
    for i = 1:n
        name = char(S.names{i});
        B = double(S.bip{i});          % c_out x c_in bipartite adjacency
        [co, ci] = size(B);

        % --- Bipartite LCP correlation (CH theory) ---
        try
            [lcp_p, lcp_s] = lcp_corr_and_LCDP_bipartite(B, 0);
        catch err
            warning('LCP bipartite failed on %s: %s', name, err.message);
            lcp_p = NaN; lcp_s = NaN;
        end

        % --- General measures on the symmetric block adjacency ---
        A = [zeros(co, co), B; B', zeros(ci, ci)];
        try
            tm = compute_topological_measures_v3(A, request);
        catch err
            warning('v3 measures failed on %s: %s', name, err.message);
            tm = struct();
        end

        fprintf('[%2d/%d] %-40s c_out=%4d c_in=%4d  LCPcorr(bip) P=%.3f S=%.3f\n', ...
                i, n, name, co, ci, lcp_p, lcp_s);

        rows(end+1, :) = { name, co, ci, S.sparsity(i), lcp_p, lcp_s, ...
            getf(tm,'N'), getf(tm,'E'), getf(tm,'avgdeg'), getf(tm,'density'), ...
            getf(tm,'clustering'), getf(tm,'char_path'), getf(tm,'efficiency_glob'), ...
            getf(tm,'assortativity'), getf(tm,'powerlaw_gamma'), getf(tm,'LCPcorr') }; %#ok<AGROW>
    end

    varnames = {'layer','c_out','c_in','sparsity','lcp_p_bip','lcp_s_bip', ...
                'N','E','avgdeg','density','clustering','char_path', ...
                'efficiency_glob','assortativity','powerlaw_gamma','LCPcorr_block'};
    T = cell2table(rows, 'VariableNames', varnames);
    disp(T);

    % Persist the per-layer CSV IMMEDIATELY, BEFORE touching the (heavier and
    % more failure-prone) whole-network graph. This guarantees that a crash in
    % the global-graph measures can never lose the per-layer results we have
    % already computed.
    if ~isempty(out_csv)
        writetable(T, out_csv);
        fprintf('\n[OK] Wrote per-layer results to %s\n', out_csv);
    end

    % --- Whole-network measures on the connected layered graph (construction A) ---
    % Wrapped in try/catch so a global-graph failure degrades gracefully (gm
    % stays empty -> NaN row in the batch summary) instead of aborting and
    % discarding the per-layer CSV written above.
    if isfield(S, 'A_global')
        try
            A = full(S.A_global);
            fprintf('\n[GLOBAL] connected layered graph: %d nodes, %d edges\n', ...
                    size(A,1), nnz(A)/2);
            gm = compute_topological_measures_v3(A, request);

            % compute_topological_measures_v3 may return some measures as 1x1
            % SPARSE scalars (e.g. char_path / efficiency computed via sparse
            % graph algorithms). Densify every field so that neither the
            % fprintf('%g',...) below, save(), nor the batch summary's
            % double(gm.field) ever hit "Function is not defined for sparse
            % inputs." (disp() tolerates sparse, which is why a bare debug
            % script that only disp()'d gm never surfaced this.)
            gf = fieldnames(gm);
            for j = 1:numel(gf)
                if issparse(gm.(gf{j}))
                    gm.(gf{j}) = full(gm.(gf{j}));
                end
            end

            % Persist the global measures BEFORE printing, so even a printing
            % issue can never discard the results we already computed.
            if ~isempty(out_csv)
                [p, base, ~] = fileparts(out_csv);
                gout = fullfile(p, [base '_global.mat']);
                save(gout, 'gm');
                fprintf('[OK] Wrote global measures to %s\n', gout);
            end
            Gnames = fieldnames(gm);
            for i = 1:numel(Gnames)
                v = gm.(Gnames{i});
                if isscalar(v)
                    fprintf('  %-18s = %g\n', Gnames{i}, full(v));
                end
            end
        catch err
            warning(['Global measures failed on %s: %s. ' ...
                     'Per-layer CSV was still saved.'], mat_path, err.message);
            gm = struct();
        end
    end
end

function v = getf(s, f)
    if isstruct(s) && isfield(s, f)
        v = s.(f);
        if ~isscalar(v); v = NaN; end
    else
        v = NaN;
    end
end

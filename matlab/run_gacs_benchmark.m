function results = run_gacs_benchmark(data_dir, band_counts, n_splits)
%RUN_GACS_BENCHMARK Leak-free Noise-Adjusted GA-CS benchmark in MATLAB.
%   results = RUN_GACS_BENCHMARK(data_dir, band_counts, n_splits) evaluates
%   unsupervised (GA-CS-U) and train-only supervised (GA-CS-S) against OPBS,
%   ISSC, E-FDPC, MVPCA, and Random on IndianPines.mat, Pavia.mat, Salinas.mat
%   found in data_dir. If no .mat files are found, a synthetic HSI smoke test
%   runs automatically so the repository can be verified out of the box.

    script_dir = fileparts(mfilename('fullpath'));
    addpath(script_dir);

    if nargin < 1 || isempty(data_dir)
        data_dir = fullfile(fileparts(script_dir), 'data');
    end
    if nargin < 2 || isempty(band_counts)
        band_counts = [10, 15, 20, 30];
    end
    if nargin < 3 || isempty(n_splits)
        n_splits = 3;
    end

    candidates = { ...
        'Indian Pines',     fullfile(data_dir, 'IndianPines.mat'), 0.10; ...
        'Pavia University', fullfile(data_dir, 'Pavia.mat'),       0.05; ...
        'Salinas',          fullfile(data_dir, 'Salinas.mat'),     0.05  ...
    };

    available = {};
    for k = 1:size(candidates, 1)
        if isfile(candidates{k, 2})
            available(end + 1, :) = candidates(k, :); %#ok<AGROW>
        end
    end

    is_synthetic = isempty(available);
    if is_synthetic
        fprintf('No dataset .mat files found in %s.\n', data_dir);
        fprintf('Running built-in synthetic HSI benchmark (60 bands, 5 classes, simulated noisy bands)...\n\n');
        [X_all, X_lbl, y_lbl] = make_synthetic_hsi(42);
        datasets = {'Synthetic HSI', X_all, X_lbl, y_lbl, 0.20};
        band_counts = [6, 10];
        n_splits = 1;
    else
        datasets = cell(size(available, 1), 5);
        for k = 1:size(available, 1)
            S = load(available{k, 2});
            hsi = double(S.HSI);
            gt = double(S.GT);
            [~, ~, B] = size(hsi);
            X_all = reshape(hsi, [], B);
            y_all = reshape(gt, [], 1);
            mask = (y_all ~= 0);
            datasets(k, :) = {available{k, 1}, X_all, X_all(mask, :), y_all(mask), available{k, 3}};
        end
    end

    methods = {'GA-CS-U', 'GA-CS-S', 'OPBS', 'ISSC', 'E-FDPC', 'MVPCA', 'Random'};
    results = struct();

    for d = 1:size(datasets, 1)
        ds_name = datasets{d, 1};
        X_all = datasets{d, 2};
        X = datasets{d, 3};
        y = datasets{d, 4};
        tr_frac = datasets{d, 5};
        n_bands = size(X_all, 2);

        fprintf('=== %s (B=%d, labeled=%d, train_frac=%.2f, splits=%d) ===\n', ...
            ds_name, n_bands, size(X, 1), tr_frac, n_splits);

        field_name = matlab.lang.makeValidName(ds_name);
        results.(field_name) = struct('B', n_bands, 'train_frac', tr_frac);

        % Precompute disjoint stratified splits and K-SVD inputs (zero test leakage)
        split_data = cell(n_splits, 1);
        all_svm_oa = zeros(n_splits, 1);
        all_rf_oa = zeros(n_splits, 1);

        for sp = 1:n_splits
            seed = 41 + sp;
            [tr_idx, te_idx] = stratified_split(y, tr_frac, seed);
            X_tr = X(tr_idx, :); y_tr = y(tr_idx);
            X_te = X(te_idx, :); y_te = y(te_idx);

            [Xu_raw, Xu_na, Psi_u, X_u_val] = prepare_unsupervised_inputs( ...
                X_all, 2500, 64, 45, 'noise_adjusted', seed);
            [Psi_s, X_s_val] = prepare_supervised_inputs( ...
                X_tr, y_tr, 64, 15, 30, 3, 'noise_adjusted', seed);

            m_all = evaluate_downstream(X_tr, y_tr, X_te, y_te, 1:n_bands, seed);
            all_svm_oa(sp) = m_all.svm_oa;
            all_rf_oa(sp) = m_all.rf_oa;

            sp_entry = struct('seed', seed, 'X_tr', X_tr, 'y_tr', y_tr, ...
                'X_te', X_te, 'y_te', y_te, 'Xu_raw', Xu_raw, 'Xu_na', Xu_na, ...
                'Psi_u', Psi_u, 'X_u_val', X_u_val, 'Psi_s', Psi_s, 'X_s_val', X_s_val);
            split_data{sp} = sp_entry;
        end

        fprintf('All Bands (%d): SVM OA = %.2f%%, RF OA = %.2f%%\n', ...
            n_bands, mean(all_svm_oa) * 100, mean(all_rf_oa) * 100);

        for pi = 1:numel(band_counts)
            p = band_counts(pi);
            L_ev = min(6, max(3, floor(p / 3)));

            svm_oa_mat = zeros(n_splits, numel(methods));
            rf_oa_mat = zeros(n_splits, numel(methods));
            rmse_mat = zeros(n_splits, numel(methods));
            time_mat = zeros(n_splits, numel(methods));

            for sp = 1:n_splits
                s = split_data{sp};
                rng(s.seed, 'twister');

                sel_cell = cell(1, numel(methods));
                t0 = tic; sel_cell{1} = gacs_band_select(s.Psi_u, s.X_u_val, p, L_ev, 'omp', 40, 55, 4, 0.25, s.seed); time_mat(sp, 1) = toc(t0);
                t0 = tic; sel_cell{2} = gacs_band_select(s.Psi_s, s.X_s_val, p, L_ev, 'omp', 40, 55, 4, 0.25, s.seed); time_mat(sp, 2) = toc(t0);
                t0 = tic; sel_cell{3} = opbs_select(s.Xu_na, p); time_mat(sp, 3) = toc(t0);
                t0 = tic; sel_cell{4} = issc_select(s.Xu_na, p, 10.0, s.seed); time_mat(sp, 4) = toc(t0);
                t0 = tic; sel_cell{5} = efdpc_select(s.Xu_raw, p); time_mat(sp, 5) = toc(t0);
                t0 = tic; sel_cell{6} = mvpca_select(s.Xu_raw, p); time_mat(sp, 6) = toc(t0);
                rng(s.seed, 'twister');
                sel_cell{7} = sort(randperm(n_bands, p)); time_mat(sp, 7) = 0.0;

                for mi = 1:numel(methods)
                    sel = sel_cell{mi};
                    rmse_mat(sp, mi) = evaluate_cs_rmse(s.Psi_u, s.X_u_val, sel, L_ev, 'omp');
                    met = evaluate_downstream(s.X_tr, s.y_tr, s.X_te, s.y_te, sel, s.seed);
                    svm_oa_mat(sp, mi) = met.svm_oa;
                    rf_oa_mat(sp, mi) = met.rf_oa;
                end
            end

            fprintf('  p=%2d | ', p);
            for mi = 1:numel(methods)
                fprintf('%s: OA=%.2f%% (RMSE=%.3f)  ', ...
                    methods{mi}, mean(svm_oa_mat(:, mi)) * 100, mean(rmse_mat(:, mi)));
            end
            fprintf('\n');

            p_key = sprintf('p_%d', p);
            results.(field_name).(p_key) = struct( ...
                'methods', {methods}, 'svm_oa', svm_oa_mat, ...
                'rf_oa', rf_oa_mat, 'rmse', rmse_mat, 'time_s', time_mat);
        end
        fprintf('\n');
    end
end

function [tr_idx, te_idx] = stratified_split(y, train_frac, seed)
    rng(seed, 'twister');
    classes = unique(y);
    tr_list = cell(numel(classes), 1);
    te_list = cell(numel(classes), 1);
    for ci = 1:numel(classes)
        c_idx = find(y == classes(ci));
        perm = c_idx(randperm(numel(c_idx)));
        n_tr = max(1, round(train_frac * numel(c_idx)));
        tr_list{ci} = perm(1:n_tr);
        te_list{ci} = perm((n_tr + 1):end);
    end
    tr_idx = vertcat(tr_list{:});
    te_idx = vertcat(te_list{:});
end

function metrics = evaluate_downstream(X_tr, y_tr, X_te, y_te, sel, seed)
    Xtr_s = X_tr(:, sel);
    Xte_s = X_te(:, sel);
    mu = mean(Xtr_s, 1);
    sd = std(Xtr_s, 1, 1);
    sd(sd < 1e-12) = 1.0;
    Xtr_s = bsxfun(@rdivide, bsxfun(@minus, Xtr_s, mu), sd);
    Xte_s = bsxfun(@rdivide, bsxfun(@minus, Xte_s, mu), sd);

    rng(seed, 'twister');
    t_svm = templateSVM('KernelFunction', 'rbf', 'BoxConstraint', 10, 'KernelScale', 'auto');
    svm_mdl = fitcecoc(Xtr_s, y_tr, 'Learners', t_svm, 'Coding', 'onevsone');
    pred_svm = predict(svm_mdl, Xte_s);

    rf_mdl = TreeBagger(120, Xtr_s, y_tr, 'Method', 'classification');
    pred_rf_cell = predict(rf_mdl, Xte_s);
    pred_rf = str2double(pred_rf_cell);

    metrics = struct( ...
        'svm_oa', mean(pred_svm == y_te), ...
        'rf_oa',  mean(pred_rf == y_te));
end

function [X_all, X_lbl, y_lbl] = make_synthetic_hsi(seed)
    rng(seed, 'twister');
    H = 60; W = 60; B = 60; N = H * W;
    t = linspace(0.4, 2.4, B);
    templates = [ ...
        0.3 + 0.5 * exp(-((t - 0.85) / 0.25) .^ 2); ...
        0.2 + 0.4 * sin(2.5 * t) .^ 2 + 0.1 * t; ...
        0.5 - 0.3 * exp(-((t - 1.3) / 0.35) .^ 2); ...
        0.15 + 0.6 * (t - 0.4) / 2.0; ...
        0.4 + 0.25 * cos(3.0 * t) ...
    ];
    gt = zeros(H, W);
    for c = 1:5
        r0 = (c - 1) * 10 + 4;
        gt(r0:(r0 + 8), 8:52) = c;
    end
    y_all = reshape(gt, [], 1);
    X_all = zeros(N, B);
    for i = 1:N
        c = y_all(i);
        if c == 0
            c = randi([1, 5]);
        end
        X_all(i, :) = (0.85 + 0.3 * rand()) * templates(c, :) + 0.01 * randn(1, B);
    end
    % Inject 4 noisy water-absorption-like bands so noise adjustment is exercised
    noisy_bands = [1, 25, 42, 60];
    X_all(:, noisy_bands) = 0.35 * randn(N, numel(noisy_bands));
    mask = (y_all ~= 0);
    X_lbl = X_all(mask, :);
    y_lbl = y_all(mask);
end

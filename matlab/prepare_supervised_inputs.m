function [Psi, X_val] = prepare_supervised_inputs( ...
    X_train, y_train, n_atoms, min_per_class, max_per_class, val_per_class, scaling, seed)
%PREPARE_SUPERVISED_INPUTS Build class-balanced K-SVD dictionary and validation pixels from training split only.

    if nargin < 3 || isempty(n_atoms), n_atoms = 64; end
    if nargin < 4 || isempty(min_per_class), min_per_class = 15; end
    if nargin < 5 || isempty(max_per_class), max_per_class = 30; end
    if nargin < 6 || isempty(val_per_class), val_per_class = 3; end
    if nargin < 7 || isempty(scaling), scaling = 'noise_adjusted'; end
    if nargin < 8 || isempty(seed), seed = 42; end

    rng(seed, 'twister');

    switch lower(scaling)
        case 'noise_adjusted'
            [Xs_scaled, ~, ~] = noise_adjust_fit_transform(X_train);
        case 'centered'
            Xs_scaled = bsxfun(@minus, X_train, mean(X_train, 1));
        case 'zscore'
            mu = mean(X_train, 1);
            sd = std(X_train, 1, 1);
            sd(sd < 1e-12) = 1.0;
            Xs_scaled = bsxfun(@rdivide, bsxfun(@minus, X_train, mu), sd);
        case 'global_norm'
            px_norms = sqrt(sum(X_train .^ 2, 2));
            Xs_scaled = X_train / (mean(px_norms) + 1e-12);
        otherwise
            error('Unknown scaling mode: %s', scaling);
    end

    classes = unique(y_train);
    dict_parts = cell(numel(classes), 1);
    val_parts = cell(numel(classes), 1);

    for ci = 1:numel(classes)
        Xc = Xs_scaled(y_train == classes(ci), :);
        nc = size(Xc, 1);

        if nc < min_per_class
            reps = ceil(min_per_class / nc);
            rep_mat = repmat(Xc, reps, 1);
            dict_parts{ci} = rep_mat(1:min_per_class, :);
        else
            pick_d = randperm(nc, min(max_per_class, nc));
            dict_parts{ci} = Xc(pick_d, :);
        end

        if nc > val_per_class
            [~, C] = kmeans(Xc, val_per_class, 'Replicates', 5, 'EmptyAction', 'singleton', 'MaxIter', 200);
            d2 = bsxfun(@minus, bsxfun(@plus, sum(Xc .^ 2, 2), sum(C .^ 2, 2)'), 2 * (Xc * C'));
            [~, nn_idx] = min(d2, [], 1);
            val_parts{ci} = Xc(nn_idx, :);
        else
            val_parts{ci} = Xc;
        end
    end

    Z_dict = vertcat(dict_parts{:})';
    Psi = learn_ksvd(Z_dict, n_atoms, 6, 12, seed);
    X_val = vertcat(val_parts{:})';
end

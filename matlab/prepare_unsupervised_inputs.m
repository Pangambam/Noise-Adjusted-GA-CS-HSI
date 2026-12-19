function [Xu_raw, Xu_scaled, Psi, X_val, idx, mu_na, noise_std] = prepare_unsupervised_inputs( ...
    X_all, n_sample, n_atoms, n_val_clusters, scaling, seed)
%PREPARE_UNSUPERVISED_INPUTS Build unsupervised K-SVD dictionary and held-out validation pixels.

    if nargin < 2 || isempty(n_sample), n_sample = 2500; end
    if nargin < 3 || isempty(n_atoms), n_atoms = 64; end
    if nargin < 4 || isempty(n_val_clusters), n_val_clusters = 45; end
    if nargin < 5 || isempty(scaling), scaling = 'noise_adjusted'; end
    if nargin < 6 || isempty(seed), seed = 42; end

    rng(seed, 'twister');
    n_total = size(X_all, 1);
    idx = randperm(n_total, min(n_sample, n_total));
    Xu_raw = X_all(idx, :);

    switch lower(scaling)
        case 'noise_adjusted'
            [Xu_scaled, ~, ~] = noise_adjust_fit_transform(Xu_raw);
        case 'centered'
            Xu_scaled = bsxfun(@minus, Xu_raw, mean(Xu_raw, 1));
        case 'zscore'
            mu = mean(Xu_raw, 1);
            sd = std(Xu_raw, 1, 1);
            sd(sd < 1e-12) = 1.0;
            Xu_scaled = bsxfun(@rdivide, bsxfun(@minus, Xu_raw, mu), sd);
        case 'global_norm'
            px_norms = sqrt(sum(Xu_raw .^ 2, 2));
            Xu_scaled = Xu_raw / (mean(px_norms) + 1e-12);
        otherwise
            error('Unknown scaling mode: %s', scaling);
    end

    n_dict = floor(0.6 * size(Xu_scaled, 1));
    Psi = learn_ksvd(Xu_scaled(1:n_dict, :)', n_atoms, 6, 12, seed);

    X_rest = Xu_scaled((n_dict + 1):end, :);
    k_use = min(n_val_clusters, size(X_rest, 1));
    [~, C] = kmeans(X_rest, k_use, 'Replicates', 5, 'EmptyAction', 'singleton', 'MaxIter', 200);

    d2 = bsxfun(@minus, bsxfun(@plus, sum(X_rest .^ 2, 2), sum(C .^ 2, 2)'), 2 * (X_rest * C'));
    [~, nn_idx] = min(d2, [], 1);
    X_val = X_rest(nn_idx, :)';

    [~, mu_na, noise_std] = noise_adjust_fit_transform(Xu_raw);
end

function D = learn_ksvd(X_cols, n_atoms, L, n_iter, seed)
%LEARN_KSVD Learn an adaptive unit-norm K-SVD dictionary (X_cols: B x N).

    if nargin < 2 || isempty(n_atoms), n_atoms = 64; end
    if nargin < 3 || isempty(L), L = 6; end
    if nargin < 4 || isempty(n_iter), n_iter = 12; end
    if nargin < 5 || isempty(seed), seed = 42; end

    rng(seed, 'twister');
    [n_bands, n_samples] = size(X_cols);

    if n_samples <= n_atoms
        reps = ceil(n_atoms / n_samples);
        D = repmat(X_cols, 1, reps);
        D = D(:, 1:n_atoms);
        if n_samples < n_atoms
            D(:, (n_samples + 1):end) = D(:, (n_samples + 1):end) + 1e-4 * randn(n_bands, n_atoms - n_samples);
        end
    else
        perm = randperm(n_samples, n_atoms);
        D = X_cols(:, perm);
    end

    norms = sqrt(sum(D .^ 2, 1));
    norms(norms < 1e-12) = 1.0;
    D = bsxfun(@rdivide, D, norms);

    for it = 1:n_iter
        A = fast_omp(D, X_cols, L);
        for k = 1:n_atoms
            rel = find(A(k, :) ~= 0);
            if isempty(rel)
                err = sum((X_cols - D * A) .^ 2, 1);
                [~, worst_idx] = max(err);
                atom = X_cols(:, worst_idx);
                nm = norm(atom);
                if nm > 1e-12
                    D(:, k) = atom / nm;
                else
                    D(:, k) = atom;
                end
                A(k, :) = 0.0;
            else
                A_tmp = A(:, rel);
                A_tmp(k, :) = 0.0;
                E = X_cols(:, rel) - D * A_tmp;
                [U, S, V] = svd(E, 'econ');
                D(:, k) = U(:, 1);
                A(k, rel) = S(1, 1) * V(:, 1)';
            end
        end
    end
end

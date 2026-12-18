function A = fast_omp(D, X, sparsity)
%FAST_OMP Column-normalized Gram-accelerated Orthogonal Matching Pursuit.
%   A = FAST_OMP(D, X, sparsity) recovers sparse matrix A (K x N) solving
%   X ~= D * A with column-wise normalization of D prior to support selection.

    [m, K] = size(D);
    n_signals = size(X, 2);
    col_norms = sqrt(sum(D .^ 2, 1));
    col_norms(col_norms < 1e-12) = 1.0;
    Dn = bsxfun(@rdivide, D, col_norms);
    G = Dn' * Dn;
    DtX = Dn' * X;

    A = zeros(K, n_signals);
    L_eff = min([sparsity, m, K]);
    reg_eye = eye(L_eff) * 1e-8;

    for i = 1:n_signals
        dtx = DtX(:, i);
        r_proj = dtx;
        idx = zeros(1, 0);
        coef = [];

        for step = 1:L_eff
            ap = abs(r_proj);
            if ~isempty(idx)
                ap(idx) = -1.0;
            end
            [max_val, best] = max(ap);
            if max_val < 1e-10
                break;
            end
            idx(end + 1) = best; %#ok<AGROW>
            k_cur = numel(idx);
            coef = (G(idx, idx) + reg_eye(1:k_cur, 1:k_cur)) \ dtx(idx);
            r_proj = dtx - G(:, idx) * coef;
        end

        if ~isempty(idx) && ~isempty(coef)
            A(idx, i) = coef ./ col_norms(idx)';
        end
    end
end

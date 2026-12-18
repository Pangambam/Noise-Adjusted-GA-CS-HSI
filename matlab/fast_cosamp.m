function A = fast_cosamp(D, X, sparsity, max_iter, tol)
%FAST_COSAMP Column-normalized Gram-accelerated CoSaMP sparse recovery.

    if nargin < 4 || isempty(max_iter)
        max_iter = 8;
    end
    if nargin < 5 || isempty(tol)
        tol = 1e-4;
    end

    [m, n_atoms] = size(D);
    n_signals = size(X, 2);
    col_norms = sqrt(sum(D .^ 2, 1));
    col_norms(col_norms < 1e-12) = 1.0;
    Dn = bsxfun(@rdivide, D, col_norms);
    G = Dn' * Dn;
    DtX = Dn' * X;

    A = zeros(n_atoms, n_signals);
    K_eff = min(sparsity, max(1, floor(m / 2)));
    two_K = min([2 * K_eff, n_atoms, max(2, m - 1)]);
    x_norm2 = sum(X .^ 2, 1);

    for i = 1:n_signals
        if x_norm2(i) < 1e-12
            continue;
        end
        dtx = DtX(:, i);
        r_proj = dtx;
        support = zeros(1, 0);
        b = [];

        for it = 1:max_iter
            corr = abs(r_proj);
            [~, ord] = sort(corr, 'descend');
            top_idx = ord(1:two_K);
            omega = reshape(top_idx(corr(top_idx) > 1e-10), 1, []);
            support = reshape(union(support, omega), 1, []);
            if isempty(support)
                break;
            end
            b_full = (G(support, support) + 1e-8 * eye(numel(support))) \ dtx(support);
            if numel(b_full) > K_eff
                [~, b_ord] = sort(abs(b_full), 'descend');
                support = reshape(support(b_ord(1:K_eff)), 1, []);
                b = (G(support, support) + 1e-8 * eye(numel(support))) \ dtx(support);
            else
                b = b_full;
            end
            r_proj = dtx - G(:, support) * b;
            err2 = max(0.0, x_norm2(i) - sum(b .* dtx(support)));
            if err2 / x_norm2(i) <= tol * tol
                break;
            end
        end

        if ~isempty(support) && ~isempty(b)
            A(support, i) = b ./ col_norms(support)';
        end
    end
end

function sel = issc_select(X_na, p, reg, seed)
%ISSC_SELECT Improved Sparse Subspace Clustering (ISSC) band selection baseline.

    if nargin < 3 || isempty(reg), reg = 10.0; end
    if nargin < 4 || isempty(seed), seed = 42; end

    rng(seed, 'twister');
    n_bands = size(X_na, 2);
    col_norms = sqrt(sum(X_na .^ 2, 1)) + 1e-12;
    Xn = bsxfun(@rdivide, X_na, col_norms);

    G = Xn' * Xn;
    P = inv(G + reg * eye(n_bands));
    W = -bsxfun(@rdivide, P, diag(P)');
    W(1:(n_bands + 1):end) = 0.0;
    aff = 0.5 * (abs(W) + abs(W'));
    aff(1:(n_bands + 1):end) = 0.0;

    % Symmetric normalized spectral clustering into p clusters
    deg = sum(aff, 2);
    d_inv_sqrt = 1.0 ./ sqrt(max(deg, 1e-12));
    L_sym = bsxfun(@times, bsxfun(@times, aff, d_inv_sqrt), d_inv_sqrt');
    L_sym = 0.5 * (L_sym + L_sym');
    [V, D] = eig(L_sym);
    [~, ord] = sort(diag(D), 'descend');
    U = V(:, ord(1:p));
    u_norms = sqrt(sum(U .^ 2, 2));
    u_norms(u_norms < 1e-12) = 1.0;
    U = bsxfun(@rdivide, U, u_norms);

    lbls = kmeans(U, p, 'Replicates', 10, 'EmptyAction', 'singleton', 'MaxIter', 200);
    sel = zeros(1, p);
    for k = 1:p
        members = find(lbls == k);
        sub_aff = sum(aff(members, members), 2);
        [~, best_pos] = max(sub_aff);
        sel(k) = members(best_pos);
    end
    sel = sort(sel);
end

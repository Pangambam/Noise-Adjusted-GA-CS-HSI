function sel = efdpc_select(X_raw, p)
%EFDPC_SELECT Enhanced Fast Density-Peak-Based Clustering (E-FDPC) baseline.

    b_min = min(X_raw, [], 1);
    b_max = max(X_raw, [], 1);
    span = b_max - b_min;
    span(span < 1e-12) = 1.0;
    Xn = bsxfun(@rdivide, bsxfun(@minus, X_raw, b_min), span);

    col_norms = sqrt(sum(Xn .^ 2, 1)) + 1e-12;
    Bn = bsxfun(@rdivide, Xn, col_norms);
    Dmat = sqrt(max(0.0, 2.0 - 2.0 * (Bn' * Bn)));

    n_bands = size(X_raw, 2);
    tri_mask = triu(true(n_bands), 1);
    upper_vals = sort(Dmat(tri_mask));
    pos_dc = max(1.0, 1.0 + 0.02 * (numel(upper_vals) - 1));
    lo = floor(pos_dc);
    hi = ceil(pos_dc);
    dc = upper_vals(lo) + (pos_dc - lo) * (upper_vals(hi) - upper_vals(lo));
    rho = sum(exp(-(Dmat ./ (dc + 1e-12)) .^ 2), 2) - 1.0;

    delta = zeros(n_bands, 1);
    [~, r_ord] = sort(rho, 'descend');
    for rank_idx = 1:n_bands
        i = r_ord(rank_idx);
        if rank_idx == 1
            delta(i) = max(Dmat(i, :));
        else
            delta(i) = min(Dmat(i, r_ord(1:(rank_idx - 1))));
        end
    end

    score = (rho / (max(rho) + 1e-12)) .* (delta / (max(delta) + 1e-12));
    [~, ord] = sort(score, 'descend');
    sel = sort(ord(1:p))';
end

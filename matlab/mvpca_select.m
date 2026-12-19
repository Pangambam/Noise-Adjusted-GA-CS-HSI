function sel = mvpca_select(X_raw, p, var_thresh)
%MVPCA_SELECT Top-k PC Maximum-Variance PCA (Chang et al., 1999) band prioritization.
%   sel = MVPCA_SELECT(X_raw, p, var_thresh) accumulates band loading energy
%   over the dominant top-k principal components capturing var_thresh (default 0.999)
%   cumulative variance, avoiding all-eigenvector covariance diagonal collapse.

    if nargin < 3 || isempty(var_thresh)
        var_thresh = 0.999;
    end

    Xc = bsxfun(@minus, X_raw, mean(X_raw, 1));
    [evecs, D] = eig(cov(Xc));
    [evals, ord_eig] = sort(max(real(diag(D)), 0.0), 'descend');
    evecs = evecs(:, ord_eig);

    cum = cumsum(evals) / (sum(evals) + 1e-12);
    k = find(cum >= var_thresh, 1, 'first');
    if isempty(k)
        k = max(1, size(X_raw, 2) - 1);
    else
        k = max(1, min(size(X_raw, 2) - 1, k));
    end

    scores = (evecs(:, 1:k) .^ 2) * evals(1:k);
    [~, ord] = sort(scores, 'descend');
    sel = sort(ord(1:p))';
end

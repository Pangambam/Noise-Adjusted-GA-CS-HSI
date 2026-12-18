function sel = mvpca_select(X_raw, p)
%MVPCA_SELECT Maximum-Variance Principal Component Analysis (MVPCA) baseline.

    b_min = min(X_raw, [], 1);
    b_max = max(X_raw, [], 1);
    span = b_max - b_min;
    span(span < 1e-12) = 1.0;
    Xn = bsxfun(@rdivide, bsxfun(@minus, X_raw, b_min), span);

    Xc = bsxfun(@minus, Xn, mean(Xn, 1));
    [evecs, D] = eig(cov(Xc));
    evals = max(real(diag(D)), 0.0);
    scores = (evecs .^ 2) * evals;
    [~, ord] = sort(scores, 'descend');
    sel = sort(ord(1:p))';
end

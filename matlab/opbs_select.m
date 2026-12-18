function sel = opbs_select(X_na, p)
%OPBS_SELECT Orthogonal-Projection-Based Band Selection (OPBS) baseline.

    Xc = bsxfun(@minus, X_na, mean(X_na, 1));
    norms = sqrt(sum(Xc .^ 2, 1));
    [~, first_band] = max(norms);
    sel = zeros(1, p);
    sel(1) = first_band;
    Z = Xc;

    for step = 2:p
        q = Z(:, sel(step - 1));
        qn = norm(q);
        if qn > 1e-12
            q = q / qn;
            Z = Z - q * (q' * Z);
        end
        rn = sqrt(sum(Z .^ 2, 1));
        rn(sel(1:(step - 1))) = -1.0;
        [~, next_band] = max(rn);
        sel(step) = next_band;
    end

    sel = sort(sel);
end

function noise_std = estimate_band_noise_std(X)
%ESTIMATE_BAND_NOISE_STD Unsupervised per-band noise estimation via spectral neighbor regression.
%   noise_std = ESTIMATE_BAND_NOISE_STD(X) linearly regresses each spectral band
%   column X(:, j) onto its immediate adjacent bands {j-1, j+1} plus an intercept
%   and returns the residual standard deviation per band (+ 1e-12 floor).

    [n_samples, n_bands] = size(X);
    noise_std = zeros(1, n_bands);
    ones_col = ones(n_samples, 1);

    for j = 1:n_bands
        neighbors = [];
        if j > 1
            neighbors = [neighbors, X(:, j - 1)]; %#ok<AGROW>
        end
        if j < n_bands
            neighbors = [neighbors, X(:, j + 1)]; %#ok<AGROW>
        end
        design = [neighbors, ones_col];
        weights = design \ X(:, j);
        residual = X(:, j) - design * weights;
        noise_std(j) = std(residual, 1) + 1e-12;
    end
end

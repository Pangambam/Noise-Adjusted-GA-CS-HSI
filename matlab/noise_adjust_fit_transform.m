function [X_na, mu, noise_std] = noise_adjust_fit_transform(X)
%NOISE_ADJUST_FIT_TRANSFORM Center and scale each band by its estimated noise std.
%   [X_na, mu, noise_std] = NOISE_ADJUST_FIT_TRANSFORM(X) transforms pixel matrix
%   X (N x B) into noise-adjusted space where low-SNR noisy bands stay near unit
%   variance and high-SNR informative bands retain energy SNR_j + 1.

    noise_std = estimate_band_noise_std(X);
    mu = mean(X, 1);
    X_na = bsxfun(@rdivide, bsxfun(@minus, X, mu), noise_std);
end

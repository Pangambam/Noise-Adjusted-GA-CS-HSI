function rmse_val = evaluate_cs_rmse(Psi, X_val, selected_idx, sparsity, solver)
%EVALUATE_CS_RMSE Reconstruct X_val from selected_idx using Psi and return RMSE.

    if nargin < 5 || isempty(solver)
        solver = 'omp';
    end

    Theta = Psi(selected_idx, :);
    Y = X_val(selected_idx, :);

    if strcmpi(solver, 'cosamp')
        S = fast_cosamp(Theta, Y, sparsity);
    else
        S = fast_omp(Theta, Y, sparsity);
    end

    diff_mat = X_val - Psi * S;
    rmse_val = sqrt(mean(diff_mat(:) .^ 2));
end

function [best_sel, best_fit] = random_search_select(Psi, X_val, num_bands, n_evals, sparsity, solver, seed)
%RANDOM_SEARCH_SELECT Equal-budget unguided random search minimizing CS RMSE.

    n_total = size(Psi, 1);
    if nargin < 5 || isempty(sparsity)
        sparsity = min(6, max(3, floor(num_bands / 3)));
    end
    if nargin < 6 || isempty(solver), solver = 'omp'; end
    if nargin < 7 || isempty(seed), seed = 42; end

    rng(seed, 'twister');
    seen = containers.Map('KeyType', 'char', 'ValueType', 'logical');
    best_fit = inf;
    best_sel = [];
    n_unique = 0;

    while n_unique < n_evals
        cand = sort(randperm(n_total, num_bands));
        chrom = false(1, n_total);
        chrom(cand) = true;
        key = char(chrom + '0');
        if isKey(seen, key)
            continue;
        end
        seen(key) = true;
        n_unique = n_unique + 1;
        val = evaluate_cs_rmse(Psi, X_val, cand, sparsity, solver);
        if val < best_fit
            best_fit = val;
            best_sel = cand;
        end
    end
end

function [selected_idx, best_fit, history, n_evals] = gacs_band_select( ...
    Psi, X_val, num_bands, sparsity, solver, pop_size, n_gen, elite_k, mut_rate, seed)
%GACS_BAND_SELECT Elitist fixed-cardinality Genetic Algorithm minimizing CS RMSE.
%   [selected_idx, best_fit, history] = GACS_BAND_SELECT(Psi, X_val, num_bands, ...)
%   returns 1-based selected band indices, minimum CS reconstruction RMSE, and
%   per-generation convergence history.

    n_total = size(Psi, 1);
    if nargin < 4 || isempty(sparsity)
        sparsity = min(6, max(3, floor(num_bands / 3)));
    end
    if nargin < 5 || isempty(solver), solver = 'omp'; end
    if nargin < 6 || isempty(pop_size), pop_size = 40; end
    if nargin < 7 || isempty(n_gen), n_gen = 55; end
    if nargin < 8 || isempty(elite_k), elite_k = 4; end
    if nargin < 9 || isempty(mut_rate), mut_rate = 0.25; end
    if nargin < 10 || isempty(seed), seed = 42; end

    rng(seed, 'twister');

    pop = false(pop_size, n_total);
    for i = 1:pop_size
        pop(i, randperm(n_total, num_bands)) = true;
    end

    cache = containers.Map('KeyType', 'char', 'ValueType', 'double');
    best_fit = inf;
    best_chrom = false(1, n_total);
    history = zeros(1, n_gen);
    half_pop = max(3, floor(pop_size / 2));

    for gen = 1:n_gen
        fits = zeros(1, pop_size);
        for i = 1:pop_size
            chrom = pop(i, :);
            key = char(chrom + '0');
            if isKey(cache, key)
                fits(i) = cache(key);
            else
                sel = find(chrom);
                val = evaluate_cs_rmse(Psi, X_val, sel, sparsity, solver);
                cache(key) = val;
                fits(i) = val;
            end
        end

        [fits, order] = sort(fits, 'ascend');
        pop = pop(order, :);

        if fits(1) < best_fit
            best_fit = fits(1);
            best_chrom = pop(1, :);
        end
        history(gen) = best_fit;

        new_pop = false(size(pop));
        new_pop(1:elite_k, :) = pop(1:elite_k, :);

        for slot = (elite_k + 1):pop_size
            t1 = randperm(half_pop, 3);
            [~, b1] = min(fits(t1));
            p1 = pop(t1(b1), :);

            t2 = randperm(half_pop, 3);
            [~, b2] = min(fits(t2));
            p2 = pop(t2(b2), :);

            % Intersection-preserving crossover
            child = p1 & p2;
            either = xor(p1, p2);
            need = num_bands - sum(child);
            if need > 0
                diff_idx = find(either);
                if numel(diff_idx) >= need
                    pick = diff_idx(randperm(numel(diff_idx), need));
                    child(pick) = true;
                else
                    child(diff_idx) = true;
                    rem_slots = num_bands - sum(child);
                    off_idx = find(~child);
                    pick = off_idx(randperm(numel(off_idx), rem_slots));
                    child(pick) = true;
                end
            end

            % Swap mutation preserving ||b||_0 = num_bands exactly
            if rand() < mut_rate
                max_swaps = min([2, num_bands, n_total - num_bands]);
                if max_swaps >= 1
                    n_swaps = randi([1, max_swaps]);
                    active = find(child);
                    inactive = find(~child);
                    drop_idx = active(randperm(numel(active), n_swaps));
                    add_idx = inactive(randperm(numel(inactive), n_swaps));
                    child(drop_idx) = false;
                    child(add_idx) = true;
                end
            end

            new_pop(slot, :) = child;
        end
        pop = new_pop;
    end

    selected_idx = sort(find(best_chrom));
    n_evals = double(cache.Count);
end

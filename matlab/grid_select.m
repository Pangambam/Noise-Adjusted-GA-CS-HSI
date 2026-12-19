function sel = grid_select(n_bands, p)
%GRID_SELECT Deterministic uniformly spaced band indices across [1, n_bands].

    sel = round(linspace(1, n_bands, p));
end

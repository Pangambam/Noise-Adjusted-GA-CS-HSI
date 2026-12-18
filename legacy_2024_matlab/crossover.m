function [child1, child2] = crossover(parent1, parent2, p)
    % Perform single-point crossover
    nBands = length(parent1);
    point = randi([1, nBands - 1]); % Random crossover point

    % Create offspring by combining parts of both parents
    child1 = [parent1(1:point), parent2(point + 1:end)];
    child2 = [parent2(1:point), parent1(point + 1:end)];

    % Ensure exactly p bands are selected in each child
    child1 = adjustToP(child1, p);
    child2 = adjustToP(child2, p);
end

function child = adjustToP(child, p)
    % Ensure exactly p bands are selected in child
    indices = find(child);
    if length(indices) > p
        toRemove = length(indices) - p;
        indicesToRemove = randsample(indices, toRemove);
        child(indicesToRemove) = 0;
    elseif length(indices) < p
        toAdd = p - length(indices);
        candidates = find(child == 0);
        indicesToAdd = randsample(candidates, toAdd);
        child(indicesToAdd) = 1;
    end
end

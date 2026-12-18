function population = createPopulation(nBands, numBS, popSize)
    % Create initial population with exactly p bands selected
    population = zeros(popSize, nBands);
    for i = 1:popSize
        indices = randperm(nBands, numBS); % Randomly select p indices
        population(i, indices) = 1; % Set these indices to 1
    end
end

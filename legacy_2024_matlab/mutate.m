function mutatedPopulation = mutate(population, mutationRate, numBS)
    % Perform mutation on the population
    [popSize, nBands] = size(population);
    mutatedPopulation = population;

    for i = 1:popSize
        if rand < mutationRate
            % Perform mutation on individual
            chromosome = population(i, :);
            numToFlip = randi([1, nBands]);
            flipIndices = randperm(nBands, numToFlip);
            chromosome(flipIndices) = ~chromosome(flipIndices);
            % Ensure exactly numBS bands are selected in mutated chromosome
            chromosome = adjustToP(chromosome, numBS);
            mutatedPopulation(i, :) = chromosome;
        end
    end
end

function chromosome = adjustToP(chromosome, numBS)
    % Adjust chromosome to have exactly numBS bands selected
    selectedIndices = find(chromosome);

    % If more than p bands are selected, randomly remove some
    if length(selectedIndices) > numBS
        toRemove = length(selectedIndices) - numBS;
        indicesToRemove = randsample(selectedIndices, toRemove);
        chromosome(indicesToRemove) = 0;
    % If fewer than numBS bands are selected, randomly add more
    elseif length(selectedIndices) < numBS
        toAdd = numBS - length(selectedIndices);
        candidates = find(chromosome == 0);
        indicesToAdd = randsample(candidates, toAdd);
        chromosome(indicesToAdd) = 1;
    end
end

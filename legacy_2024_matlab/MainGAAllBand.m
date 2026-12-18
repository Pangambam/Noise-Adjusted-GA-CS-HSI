% Load and prepare data
%load('dataset.mat');
NumBandsPre = size(HSI,3);
NumBandsCurr = 0;
while(NumBandsPre-NumBandsCurr > 0)
    HSI = zscore(HSI); % Standardize HSI data
    NumBandsPre = size(HSI,3);
    % Classwise data separation
    classwiseHSI = classwise(HSI, GT);
    classes = unique(GT);

    BestBandCombinations = [];

    % Set GA parameters
    nBands = size(HSI, 3); % Total number of bands
    numBS = 5; % Fixed number of bands to select
    popSize = 100; % Population size
    maxGenerations = 100; % Maximum number of generations
    mutationRate = 0.1; % Mutation rate

    parfor classIDX = 2:length(classes)
        clas = classes(classIDX); % Select a specific class
        fprintf('Class %d started\n',clas);
        % Define subset of samples
        num_samples = 50;
        if(size(classwiseHSI{classIDX, 3},1) >= num_samples)
            rng default;
            [~, samples] = kmeans(classwiseHSI{classIDX, 3}, num_samples); % Cluster centroids
            samples = classwiseHSI{classIDX, 3}(knnsearch(classwiseHSI{classIDX, 3}, samples), :); % Nearest points to the centroids
        else % for classes having very small number of elements, no need for clustering
            samples = oversample_by_duplication(classwiseHSI{classIDX, 3},num_samples);
        end

        % Dictionary learning
        %For scarce samples (nSamples<nBands)
        if(size(classwiseHSI{classIDX, 3},1) < size(classwiseHSI{classIDX, 3},2))
            DLData = oversample_by_duplication(classwiseHSI{classIDX, 3},size(classwiseHSI{classIDX, 3},2));
        else
            DLData = classwiseHSI{classIDX, 3};
        end
        [Psi, ~] = KSVD(DLData'); % Learn dictionary

        % Initialize population
        population = createPopulation(nBands, numBS, popSize); % Generate initial population

        % Initialize variables to track the best solution
        bestFitnessOverall = Inf; % Initialize to a large number
        bestIndividualOverall = [];
        bestGenerationOverall = 0;

        % Run GA
        for gen = 1:maxGenerations
            fprintf('Generation %d started. \n', gen);

            % Evaluate fitness of each individual
            fitnessValues = arrayfun(@(i) fitnessFunction(population(i, :), samples, Psi, numBS), 1:popSize);

            % Selection: sort individuals by fitness and keep the best ones
            [sortedFitnessValues, sortedIndices] = sort(fitnessValues);
            population = population(sortedIndices, :);

            % Update the best solution if current best is better
            currentBestFitness = sortedFitnessValues(1);
            if currentBestFitness < bestFitnessOverall
                bestFitnessOverall = currentBestFitness;
                bestIndividualOverall = population(1, :);
                bestGenerationOverall = gen; % Track the generation with the best fitness
            end

            % Crossover: generate new population by combining parents
            newPopulation = population;
            for i = 1:2:popSize
                parent1 = population(i, :);
                parent2 = population(i + 1, :);
                [child1, child2] = crossover(parent1, parent2, numBS);
                newPopulation(i, :) = child1;
                newPopulation(i + 1, :) = child2;
            end

            % Mutation: introduce random changes to some individuals
            newPopulation = mutate(newPopulation, mutationRate, numBS);

            % Replace old population with new one
            population = newPopulation;

            % Display best fitness value of the current generation
            disp(['Generation ', num2str(gen), ': Best fitness = ', num2str(currentBestFitness)]);
        end

        % Output the best solution
        disp(['Best fitness found: ', num2str(bestFitnessOverall)]);
        disp(['Best solution found at generation: ', num2str(bestGenerationOverall)]);
        bestBandIndices = find(bestIndividualOverall);
        disp('Optimal number of bands selected:');
        disp(length(bestBandIndices));

        BestBandCombinations = [BestBandCombinations;[clas,bestBandIndices]];

    end

    BBC = unique(reshape(BestBandCombinations(:,2:end),[(size(classes,1)-1)*numBS,1]));
    HSI = HSI(:,:,BBC);
    save(strcat('CBC_',num2str(size(BBC,1)),'.mat'),'BestBandCombinations');
    save(strcat('BBC_',num2str(size(BBC,1)),'.mat'),'BBC');
    save(strcat('HSI_',num2str(size(BBC,1)),'.mat'),'HSI');
    NumBandsCurr = size(HSI,3);
end

% Done
disp('Legacy 2024 GA-CS run complete.');

%%

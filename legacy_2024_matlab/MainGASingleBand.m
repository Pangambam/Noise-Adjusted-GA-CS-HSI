% Load and prepare data
clear; load('dataset.mat');
HSI = zscore(HSI); % Standardize HSI data

% Classwise data separation
classwiseHSI = classwise(HSI, GT);
clas = 3; % Select a specific class

% Define subset of samples
num_samples = 50;
rng default;
[~, samples] = kmeans(classwiseHSI{clas, 3}, num_samples); % Cluster samples
samples = classwiseHSI{clas, 3}(knnsearch(classwiseHSI{clas, 3}, samples), :); % Nearest points

% Dictionary learning
[Psi, ~] = KSVD(classwiseHSI{clas, 3}'); % Learn dictionary

%%
% Set parameters
nBands = size(HSI, 3); % Total number of bands
numBS = 5; % Fixed number of bands to select
popSize = 100; % Population size
maxGenerations = 100; % Maximum number of generations
mutationRate = 0.1; % Mutation rate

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

disp('Legacy single-class GA-CS run complete.');

classwiseHSI = classwise(HSI, GT);

tuningsamples = cell([size(unique(GT),1)-1,1]);
tuningGT = cell([size(unique(GT),1)-1,1]);

% Sample selection for each class
num_samples = 500;
for classIDX=2:size(classwiseHSI,1)
    if(size(classwiseHSI{classIDX, 3},1) >= num_samples)
        rng default;
        [~, centroids] = kmeans(classwiseHSI{classIDX, 3}, num_samples); % Cluster centroids
        tuningsamples{classIDX-1} = classwiseHSI{classIDX, 3}(knnsearch(classwiseHSI{classIDX, 3}, centroids), :); % Nearest points to the centroids
    else % for classes having very small number of elements, no need for clustering
        tuningsamples{classIDX-1} = oversample_by_duplication(classwiseHSI{classIDX, 3},num_samples);
    end
    tuningGT{classIDX-1} = (classIDX-1)*ones(num_samples,1);
end
tuningsamples = zscore(cell2mat(tuningsamples));
tuningGT = cell2mat(tuningGT);

%%


%rng default
%Mdl2 = fitcecoc(tuningsamples,tuningGT,'OptimizeHyperparameters','auto',...
%    'HyperparameterOptimizationOptions',struct('AcquisitionFunctionName',...
%    'expected-improvement-plus','MaxObjectiveEvaluations', 10));


% Specify hyperparameters to optimize
% 'BoxConstraint', 'KernelScale', and 'Coding' are commonly tuned
rng default
Mdl = fitcecoc(tuningsamples, tuningGT, ...
    'OptimizeHyperparameters', 'all', ...   % Optimize all available hyperparameters
    'HyperparameterOptimizationOptions', struct('AcquisitionFunctionName', 'expected-improvement-plus', ...
                                                'MaxObjectiveEvaluations', 10)); % Max iterations

% View best hyperparameters
bestHyperparameters = Mdl.HyperparameterOptimizationResults.XAtMinObjective;


disp('Legacy hyperparameter search complete.');
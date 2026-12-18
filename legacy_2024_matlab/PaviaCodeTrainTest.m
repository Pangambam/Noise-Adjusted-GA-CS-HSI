%%Run next line first
%load(fullfile('..', 'data', 'Pavia.mat'))

%All data, label
OriData = reshape(HSI, [size(HSI,1)*size(HSI,2),size(HSI,3)]);
OriLabels = reshape(GT, [size(GT,1)*size(GT,2),1]);

IDX = OriLabels ~= 0;
testData = OriData(IDX,:);
testLabels = OriLabels(IDX,:);

load(fullfile('..', 'data', 'Pavia_newGT.mat'))
ReSampleLabels = reshape(GT, [size(GT,1)*size(GT,2),1]);
%Only non-zero classes
IDX = ReSampleLabels ~= 0;
trainData = OriData(IDX,:);
trainLabels = OriLabels(IDX,:);


load(fullfile('..', 'data', 'Pavia_permIDX.mat'))

trainData = trainData(permIDX,:);
trainLabels = trainLabels(permIDX,:);


%% Run this segment for PAVIA dataset only
trainData = trainData(permIDX,:);
trainLabels = trainLabels(permIDX,:);

cv = cvpartition(trainLabels, 'KFold', 5);  % 5-fold cross-validation

% Salinas: Kernel: Linear, Standardize: True, Coding: OneVsOne
%svmTemplate = templateSVM('Standardize', true, 'KernelFunction', 'linear');

%Indian Pines, Pavia: Kernel: 'polynomial (2)', Standardize: true
svmTemplate = templateSVM('Standardize', true, 'KernelFunction', 'polynomial', 'PolynomialOrder', 2);


% Train a cross-validated SVM model on training data
svmModel = fitcecoc(trainData, trainLabels, 'Learners', svmTemplate, 'CrossVal', 'on', 'CVPartition', cv, 'Verbose', 1);


%%

numFolds = cv.NumTestSets; % Number of folds
Predictions = zeros(size(testData, 1), numFolds); % Initialize matrix to store predictions

for fold = 1:numFolds
    % Extract the model for the current fold
    currentModel = svmModel.Trained{fold};
    
    % Predict on the test data using the current model
    Predictions(:, fold) = predict(currentModel, testData);
end

% Aggregate predictions (e.g., by majority voting)
TestPredictions = mode(Predictions, 2);

confMatTrain = confusionmat(testLabels, TestPredictions);

% Overall Accuracy on training data
overallAccuracyTrain = sum(diag(confMatTrain)) / sum(confMatTrain(:));

% Class-wise Accuracy, Precision, Recall, and F1-Score for training data
numClasses = size(confMatTrain, 1);
classwisePrecisionTrain = zeros(numClasses, 1);
classwiseRecallTrain = zeros(numClasses, 1);
classwiseF1Train = zeros(numClasses, 1);
classwiseAccuracyTrain = zeros(numClasses, 1);

for i = 1:numClasses
    tp = confMatTrain(i,i);  % True Positive
    fp = sum(confMatTrain(:,i)) - tp;  % False Positive
    fn = sum(confMatTrain(i,:)) - tp;  % False Negative
    tn = sum(confMatTrain(:)) - (tp + fp + fn);  % True Negative
    
    % Class-wise metrics for training data
    classwiseAccuracyTrain(i) = (tp + tn) / sum(confMatTrain(:));  % Class-wise accuracy
    classwisePrecisionTrain(i) = tp / (tp + fp);  % Precision
    classwiseRecallTrain(i) = tp / (tp + fn);  % Recall
    classwiseF1Train(i) = 2 * (classwisePrecisionTrain(i) * classwiseRecallTrain(i)) / (classwisePrecisionTrain(i) + classwiseRecallTrain(i));  % F1-score
end

% Overall Precision, Recall, and F1-Score for training data (Macro-averaging)
overallPrecisionTrain = mean(classwisePrecisionTrain, 'omitnan');
overallRecallTrain = mean(classwiseRecallTrain, 'omitnan');
overallF1Train = mean(classwiseF1Train, 'omitnan');

disp(['Overall Precision on Training Data: ', num2str(overallPrecisionTrain)]);
disp(['Overall Recall on Training Data: ', num2str(overallRecallTrain)]);
disp(['Overall F1-Score on Training Data: ', num2str(overallF1Train)]);

%% Predict labels on whole dataset using the cross-validated model
numFolds = cv.NumTestSets; % Number of folds
testPredictions = zeros(size(OriData, 1), numFolds); % Initialize matrix to store predictions

for fold = 1:numFolds
    % Extract the model for the current fold
    currentModel = svmModel.Trained{fold};
    
    % Predict on the test data using the current model
    testPredictions(:, fold) = predict(currentModel, OriData);
end

% Aggregate predictions (e.g., by majority voting)
finalTestPredictions = mode(testPredictions, 2);

%% Visualize the predictions
% Reshape the predicted labels into a classification map of size m x n
classificationMap = reshape(finalTestPredictions, size(GT,1), size(GT,2));

% Plot the classification map as an image
figure;
imagesc(classificationMap);  % Display classification map as an image
title('Image Classification Map');
xlabel('X-axis');
ylabel('Y-axis');
colormap(jet);  % Apply a colormap (e.g., 'jet', 'parula', etc.)
colorbar;  % Add a color bar to indicate label values
axis image;  % Ensure correct aspect ratio

disp('Legacy Pavia script complete.');
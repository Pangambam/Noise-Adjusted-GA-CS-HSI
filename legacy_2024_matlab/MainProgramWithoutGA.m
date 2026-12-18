%% load HSI and GT
clear; load('dataset.mat');

%% plot ground truth
%plotGT(GT);

%% Standardize the data
HSI = zscore(HSI);

%% Classwise data separation
classwiseHSI = classwise(HSI,GT);
clas = 3;
x = classwiseHSI{clas,3};
%% Dictionary learning using K-SVD
disp('Building dictionary based basis functions using K-SVD.')
[Psi, ~] = KSVD(x');


%% Randomly sample the spectral signature
p = 5;
K = 20;
perm = randperm(size(HSI,3),p);

% Take representative signals through clustering
num_samples = 50;
rng default;
[~, samples] = kmeans(x,num_samples); %Samples are centroids
% Take nearest points to the centroids
samples = classwiseHSI{clas,3}(knnsearch(classwiseHSI{clas,3},samples),:);

y = samples(:,perm); % Compressed measurement

% Solve compressed sensing problem
X_recon = zeros(size(samples));
n = size(HSI,3);
for i = 1:num_samples
    %disp(i);

    Theta = Psi(perm, :); % Measure rows of Psi
    [s, it, e] = cosamp(Theta, y(i,:)', K, 1.e-5, 50); % CS via matching pursuit (CoSaMP)

    % Reconstruct the full signal
    %X_recon(i, :) = round(idct(s)); % Reconstruct full signal
    X_recon(i, :) = Psi * s;  % Reconstruct the signal

end
E = sum(rmse(X_recon,samples));

%%
for i =1:5:50
figure
plot(samples(i,:));
hold on;
plot(X_recon(i,:));
end
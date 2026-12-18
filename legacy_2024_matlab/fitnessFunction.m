function E = fitnessFunction(population, samples, Psi, numBands)
    % Convert binary vector to band indices
    selectedBands = find(population);

    % Ensure exactly numBands bands are selected
    if length(selectedBands) ~= numBands
        E = Inf; % Penalize heavily
        return;
    end

    % Prepare compressed measurements
    y = samples(:, selectedBands);

    % Solve compressed sensing problem
    num_samples = size(samples, 1);
    X_recon = zeros(size(samples));

    % Ensure Psi has the right dimensions
    dictSize = size(Psi, 2);

    for i = 1:num_samples
        Theta = Psi(selectedBands, :); % Dictionary for selected bands

        % Check if Theta dimensions are correct
        if size(Theta, 2) ~= dictSize
            error('Dimension mismatch: Theta columns do not match dictionary size');
        end
        
        % Perform Compressive Sensing
        [s, ~, ~] = cosamp(Theta, y(i, :)', length(selectedBands), 1.e-5, 10);

        % Check if s is a column vector and adjust dimensions if necessary
        if size(s, 2) > 1
            s = s';
        end

        % Reconstruct the signal
        X_recon(i, :) = Psi * s;
    end

    % Compute reconstruction error
    E = sum(rmse(X_recon, samples));
end

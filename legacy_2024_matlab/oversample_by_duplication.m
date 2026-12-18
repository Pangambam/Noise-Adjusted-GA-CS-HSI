function oversampled_data = oversample_by_duplication(sample, n)
    k = size(sample,1);
    
    % Check if oversampling is necessary
    if k < n
        % Calculate how many more samples are needed
        num_to_add = n - k;
        
        % Replicate the samples to ensure we have enough data
        oversampled_data = repmat(sample,[ceil(1+num_to_add/k),1]);

        % Truncate the data to exactly 'n' elements
        oversampled_data = oversampled_data(1:n,:);
    else
        % If no oversampling is required (k >= n), return the original sample
        oversampled_data = sample;
    end
end
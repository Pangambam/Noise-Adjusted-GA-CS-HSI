function [Dictionary, output] = KSVD(Data, varargin)
    % Default parameters
    %Sparsity K = 300 in the original code
    defaultParams = struct('K', size(Data,1), 'numIteration', 50, 'errorFlag', 0, ...
        'errorGoal', 0.01, 'preserveDCAtom', 0, 'InitializationMethod', 'DataElements', ...
        'displayProgress', 0, 'TrueDictionary', [], 'initialDictionary', [], ...
        'L', 1, 'waitBarHandle', [], 'counterForWaitBar', 1);

    % Parse input arguments
    p = inputParser;
    fields = fieldnames(defaultParams);
    for i = 1:numel(fields)
        addParameter(p, fields{i}, defaultParams.(fields{i}));
    end
    parse(p, varargin{:});
    param = p.Results;

    % Initialize variables
    totalerr = 99999;
    if ~isempty(param.TrueDictionary)
        displayErrorWithTrueDictionary = 1;
        ErrorBetweenDictionaries = zeros(param.numIteration + 1, 1);
        ratio = zeros(param.numIteration + 1, 1);
    else
        displayErrorWithTrueDictionary = 0;
        ratio = 0;
    end
    
    if param.preserveDCAtom > 0
        FixedDictionaryElement = ones(size(Data,1), 1) / sqrt(size(Data,1));
    else
        FixedDictionaryElement = [];
    end

    if size(Data, 2) < param.K
        disp('Size of data is smaller than the dictionary size. Trivial solution...');
        Dictionary = Data(:, 1:size(Data, 2));
        return;
    elseif strcmp(param.InitializationMethod, 'DataElements')
        Dictionary = Data(:, 1:param.K - param.preserveDCAtom);
    elseif strcmp(param.InitializationMethod, 'GivenMatrix')
        Dictionary = param.initialDictionary(:, 1:param.K - param.preserveDCAtom);
    end

    if param.preserveDCAtom
        tmpMat = FixedDictionaryElement \ Dictionary;
        Dictionary = Dictionary - FixedDictionaryElement * tmpMat;
    end

    Dictionary = Dictionary * diag(1 ./ sqrt(sum(Dictionary .* Dictionary)));
    Dictionary = Dictionary .* repmat(sign(Dictionary(1, :)), size(Dictionary, 1), 1);

    totalErr = zeros(1, param.numIteration);

    for iterNum = 1:param.numIteration
        if param.errorFlag == 0
            CoefMatrix = OMP([FixedDictionaryElement, Dictionary], Data, param.L);
        else
            CoefMatrix = OMPerr([FixedDictionaryElement, Dictionary], Data, param.errorGoal);
            param.L = 1;
        end

        replacedVectorCounter = 0;
        rPerm = randperm(size(Dictionary, 2));
        for j = rPerm
            [betterDictionaryElement, CoefMatrix, addedNewVector] = I_findBetterDictionaryElement(Data, ...
                [FixedDictionaryElement, Dictionary], j + size(FixedDictionaryElement, 2), ...
                CoefMatrix, param.L);
            Dictionary(:, j) = betterDictionaryElement;
            if param.preserveDCAtom
                tmpCoef = FixedDictionaryElement \ betterDictionaryElement;
                Dictionary(:, j) = betterDictionaryElement - FixedDictionaryElement * tmpCoef;
                Dictionary(:, j) = Dictionary(:, j) / sqrt(Dictionary(:, j)' * Dictionary(:, j));
            end
            replacedVectorCounter = replacedVectorCounter + addedNewVector;
        end

        if iterNum > 1 && param.displayProgress
            if param.errorFlag == 0
                output.totalerr(iterNum - 1) = sqrt(sum(sum((Data - [FixedDictionaryElement, Dictionary] * CoefMatrix).^2)) / prod(size(Data)));
                disp(['Iteration   ', num2str(iterNum), '   Total error is: ', num2str(output.totalerr(iterNum - 1))]);
            else
                output.numCoef(iterNum - 1) = length(find(CoefMatrix)) / size(Data, 2);
                disp(['Iteration   ', num2str(iterNum), '   Average number of coefficients: ', num2str(output.numCoef(iterNum - 1))]);
            end
        end

        if displayErrorWithTrueDictionary
            [ratio(iterNum + 1), ErrorBetweenDictionaries(iterNum + 1)] = I_findDistanseBetweenDictionaries(param.TrueDictionary, Dictionary);
            disp(strcat(['Iteration  ', num2str(iterNum), ' ratio of restored elements: ', num2str(ratio(iterNum + 1))]));
            output.ratio = ratio;
        end

        Dictionary = I_clearDictionary(Dictionary, CoefMatrix(size(FixedDictionaryElement, 2) + 1:end, :), Data);

        if ~isempty(param.waitBarHandle)
            waitbar(iterNum / param.counterForWaitBar, param.waitBarHandle);
        end
    end

    output.CoefMatrix = CoefMatrix;
    Dictionary = [FixedDictionaryElement, Dictionary];
end
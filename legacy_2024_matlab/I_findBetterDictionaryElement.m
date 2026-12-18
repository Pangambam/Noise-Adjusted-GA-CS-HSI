function [betterDictionaryElement, CoefMatrix, NewVectorAdded] = I_findBetterDictionaryElement(Data, Dictionary, j, CoefMatrix, numCoefUsed)
    if nargin < 5
        numCoefUsed = 1;
    end
    relevantDataIndices = find(CoefMatrix(j,:));
    if isempty(relevantDataIndices)
        ErrorMat = Data - Dictionary * CoefMatrix;
        ErrorNormVec = sum(ErrorMat.^2);
        [d, i] = max(ErrorNormVec);
        betterDictionaryElement = Data(:, i);
        betterDictionaryElement = betterDictionaryElement / sqrt(betterDictionaryElement' * betterDictionaryElement);
        betterDictionaryElement = betterDictionaryElement .* sign(betterDictionaryElement(1));
        CoefMatrix(j, :) = 0;
        NewVectorAdded = 1;
        return;
    end

    NewVectorAdded = 0;
    tmpCoefMatrix = CoefMatrix(:, relevantDataIndices);
    tmpCoefMatrix(j, :) = 0;
    errors = Data(:, relevantDataIndices) - Dictionary * tmpCoefMatrix;
    [betterDictionaryElement, singularValue, betaVector] = svds(errors, 1);
    CoefMatrix(j, relevantDataIndices) = singularValue * betaVector';
end
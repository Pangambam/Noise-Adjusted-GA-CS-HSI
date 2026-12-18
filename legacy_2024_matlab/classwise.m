%Divide into classwise data
function classwiseHSI = classwise(HSI,GT)
nClass = size(unique(GT),1);
classwiseHSI = cell(nClass,3);
for i=0:nClass-1
    currMask = GT==i;
    classwiseHSI(i+1,1) = {currMask.*HSI};
    classwiseHSI(i+1,2) = {currMask};
    currHSIreshape = reshape(HSI,[size(HSI,1)*size(HSI,2),size(HSI,3)]);
    IDX = reshape(currMask,[size(currMask,1)*size(currMask,2),1]);
    classwiseHSI(i+1,3) = {currHSIreshape(IDX,:)};
end
end
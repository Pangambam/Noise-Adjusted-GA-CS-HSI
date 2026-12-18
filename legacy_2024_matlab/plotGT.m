%Plot the ground tuth data
function plotGT(GT)
nClass = size(unique(GT),1);
cmap = jet(nClass);
cmap(1,:) = [0,0,0];
rgbImage = ind2rgb(GT,cmap);
imshow(rgbImage,[]);
end
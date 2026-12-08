
clc;
clear;
close all;

% Project directory
root = 'C:\Users\wwwni\Documents\OptiTort-Net';

% Image path
path = fullfile(root,'dataset','original','01_dr.JPG');

% Check whether image exists
if ~isfile(path)
    error('Image not found: %s', path);
end

% Read image
I = imread(path);

% Extract RGB channels
R = I(:,:,1);
G = I(:,:,2);
B = I(:,:,3);

% Grayscale conversion
Gray = uint8(0.299*double(R) + ...
             0.587*double(G) + ...
             0.114*double(B));

disp('Image dimensions:');
disp(size(I));

figure('Name','Retinal RGB Analysis');

subplot(2,3,1);
image(I);
axis image off;
title('Original Retinal Image');

subplot(2,3,2);
imagesc(R,[0 255]);
axis image off;
title('Red Channel');

subplot(2,3,3);
imagesc(G,[0 255]);
axis image off;
title('Green Channel');

subplot(2,3,4);
imagesc(B,[0 255]);
axis image off;
title('Blue Channel');

subplot(2,3,5);
imagesc(Gray,[0 255]);
axis image off;
title('Grayscale Image');

colormap gray;

subplot(2,3,6);
histogram(double(G(:)), ...
    'BinEdges',-0.5:1:255.5, ...
    'FaceColor','g');

title('Green Channel Histogram');
xlabel('Pixel Intensity');
ylabel('Frequency');

% Create output directory
output = fullfile(root,'results','graphs');

if ~isfolder(output)
    mkdir(output);
end

% Save results
saveas(gcf,fullfile(output,'experiment_02_MATLAB.png'));

disp('MATLAB Experiment Completed Successfully');

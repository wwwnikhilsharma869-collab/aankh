
clc;
clear;
close all;

% Project directory
root = 'C:\Users\wwwni\Documents\OptiTort-Net';

% Read retinal image
I = imread(fullfile(root,...
    'dataset','original','01_dr.JPG'));

% Extract green channel and normalize
G = double(I(:,:,2))/255;

% Create output folders
graphFolder = fullfile(root,'results','graphs');
blurFolder = fullfile(root,'dataset','degraded');
metricFolder = fullfile(root,'results','metrics');

if ~isfolder(graphFolder)
    mkdir(graphFolder);
end

if ~isfolder(blurFolder)
    mkdir(blurFolder);
end

if ~isfolder(metricFolder)
    mkdir(metricFolder);
end

% Different optical blur levels
sigmas = [1 2 4 8];

% Create figure
figure('Name','Optical Blur Analysis',...
    'Color','white');

subplot(2,3,1);
imshow(G,[0 1]);
title('Original Green Channel');

% Apply different Gaussian PSFs
for k = 1:length(sigmas)

    sigma = sigmas(k);

    % Calculate kernel size
    N = 2*ceil(6*sigma)+1;

    % Generate Gaussian PSF
    PSF = fspecial('gaussian',[N N],sigma);

    % Apply optical convolution
    blurred = imfilter(G,PSF,'replicate','conv');

    % Display blurred image
    subplot(2,3,k+1);
    imshow(blurred,[0 1]);

    title(sprintf('Sigma = %g',sigma));

    % Calculate FWHM
    FWHM = 2.35482*sigma;

    % Print results
    fprintf('Sigma = %.2f\n',sigma);
    fprintf('PSF sum = %.6f\n',sum(PSF(:)));
    fprintf('FWHM = %.4f pixels\n\n',FWHM);

    % Save blurred image
    filename = sprintf('MATLAB_blur_sigma%d.png',sigma);

    imwrite(blurred,fullfile(blurFolder,filename));

    % Save PSF matrix
    filename = sprintf('MATLAB_PSF_sigma%d.mat',sigma);

    save(fullfile(metricFolder,filename),'PSF','sigma');

end

% Display Gaussian PSF for sigma = 2
sigma = 2;
N = 25;

PSF = fspecial('gaussian',[N N],sigma);

[X,Y] = meshgrid(-12:12,-12:12);

subplot(2,3,6);

surf(X,Y,PSF);
shading interp;
colormap(gca, parula);

for k = 1:5
    ax = subplot(2,3,k);
    colormap(ax, gray(256));
end;

title('3D Gaussian PSF');
xlabel('X');
ylabel('Y');
zlabel('Intensity');

sgtitle('Optical PSF and Gaussian Blur Analysis');

% Save research figure
exportgraphics(gcf,...
    fullfile(graphFolder,'experiment_04_PSF.png'),...
    'Resolution',300);

disp('Experiment 04 Completed Successfully');

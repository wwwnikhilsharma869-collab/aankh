clc;
clear;
close all;

% Project directory
root = 'C:\Users\wwwni\Documents\OptiTort-Net';

inputFolder = fullfile(root,'dataset','original');
outputFolder = fullfile(root,'dataset','enhanced');
graphFolder = fullfile(root,'results','graphs');

if ~exist(outputFolder,'dir')
    mkdir(outputFolder);
end

if ~exist(graphFolder,'dir')
    mkdir(graphFolder);
end

% Read retinal image
I = imread(fullfile(inputFolder,'01_dr.JPG'));

% Extract green channel
G = im2double(I(:,:,2));

% Approximate retinal mask
mask = G > 10/255;
mask = imfill(mask,'holes');
mask = bwareafilt(mask,1);

% 1. Histogram Equalization
HE = histeq(G);

% 2. CLAHE
CLAHE = adapthisteq(G,...
    'ClipLimit',0.01,...
    'NumTiles',[8 8]);

% 3. Gamma Correction
Gamma = G.^0.7;

% 4. Gaussian Filtering
Gaussian = imgaussfilt(G,1);

% 5. Unsharp Masking
Unsharp = imsharpen(G,...
    'Radius',1,...
    'Amount',0.5);

% 6. Background Correction
background = imgaussfilt(G,30);

Corrected = G - background + 0.5;
Corrected = min(max(Corrected,0),1);

% 7. Hybrid Enhancement
Hybrid = adapthisteq(Corrected,...
    'ClipLimit',0.01,...
    'NumTiles',[8 8]);

% Store images
images = {G, HE, CLAHE, Gamma,...
    Gaussian, Unsharp, Corrected, Hybrid};

names = {'Original Green',...
    'Histogram Equalization',...
    'CLAHE',...
    'Gamma Correction',...
    'Gaussian Filtering',...
    'Unsharp Masking',...
    'Background Correction',...
    'Hybrid Enhancement'};

% Display all results
figure('Name','MATLAB Enhancement Analysis');

for k = 1:length(images)

    img = images{k};
    img(~mask) = 0;
    images{k} = img;

    subplot(2,4,k);
    imshow(img,[0 1]);
    title(names{k});

    filename = strrep(names{k},' ','_');

    imwrite(img,fullfile(outputFolder,...
        ['MATLAB_01_dr_' filename '.png']));
end

sgtitle('Retinal Image Enhancement Analysis');

exportgraphics(gcf,...
    fullfile(graphFolder,...
    'experiment_07_MATLAB.png'),...
    'Resolution',300);

% Quantitative Analysis
n = length(images);

Entropy = zeros(n,1);
Contrast = zeros(n,1);
MeanIntensity = zeros(n,1);
Gradient = zeros(n,1);

% Exclude retinal boundary from evaluation
validMask = imerode(mask,strel('disk',10));

for k = 1:n

    img = images{k};

    pixels = img(validMask);

    % Entropy
    counts = histcounts(pixels,linspace(0,1,257));
    p = counts / sum(counts);
    p = p(p > 0);

    Entropy(k) = -sum(p.*log2(p));

    % RMS contrast
    Contrast(k) = std(pixels,1);

    % Mean brightness
    MeanIntensity(k) = mean(pixels);

    % Edge strength
    grad = imgradient(img);
    Gradient(k) = mean(grad(validMask));

end

% Create result table
T = table(string(names(:)),Entropy,...
    Contrast,MeanIntensity,Gradient,...
    'VariableNames',{'Method','Entropy',...
    'RMSContrast','MeanIntensity','MeanGradient'});

disp(T);

% Save CSV
writetable(T,fullfile(root,'results',...
    'experiment_07_metrics.csv'));

% Plot quantitative results
figure('Name','Quantitative Analysis');

subplot(2,2,1);
bar(Entropy);
title('Entropy Comparison');
ylabel('Entropy (bits)');
xticks(1:n);
xticklabels(names);
xtickangle(45);
grid on;

subplot(2,2,2);
bar(Contrast);
title('RMS Contrast');
xticks(1:n);
xticklabels(names);
xtickangle(45);
grid on;

subplot(2,2,3);
bar(MeanIntensity);
title('Mean Intensity');
xticks(1:n);
xticklabels(names);
xtickangle(45);
grid on;

subplot(2,2,4);
bar(Gradient);
title('Mean Gradient Magnitude');
xticks(1:n);
xticklabels(names);
xtickangle(45);
grid on;

sgtitle('Quantitative Enhancement Analysis');

exportgraphics(gcf,...
    fullfile(graphFolder,...
    'experiment_07_metrics.png'),...
    'Resolution',300);

disp('Experiment 07B Completed Successfully');
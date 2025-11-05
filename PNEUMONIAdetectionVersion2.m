clc; clear; close all;

%% 1. Dataset Preparation
trainFolder = 'C:\Users\user\Downloads\archive\chest_xray\train';
imds = imageDatastore(trainFolder, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');

% Display class distribution
disp('Class distribution in full dataset:');
countEachLabel(imds)

% Preprocessing function (112x112 RGB)
imds.ReadFcn = @(x) preprocessXrayImage(x);

% Split dataset with stratification (80/20)
[imdsTrain, imdsVal] = splitEachLabel(imds, 0.8, 'randomized');

% Verify splits
disp('Training set distribution:');
countEachLabel(imdsTrain)
disp('Validation set distribution:');
countEachLabel(imdsVal)

%% 2. Network Modification with Class Balancing
net = squeezenet;
lgraph = layerGraph(net);

% Get class names and calculate weights
classNames = categories(imdsTrain.Labels);
classWeights = [5.0; 0.5]; % [Normal; Pneumonia] - stronger emphasis on normal cases
disp(['Class weights - Normal: ', num2str(classWeights(1)), ', Pneumonia: ', num2str(classWeights(2))]);

% Replace input layer
inputLayer = imageInputLayer([112 112 3], 'Name', 'new_input');
lgraph = replaceLayer(lgraph, lgraph.Layers(1).Name, inputLayer);

% Modify first convolution for smaller input
newConv1 = convolution2dLayer(3, 64, 'Stride', 2, 'Padding', 'same', 'Name', 'new_conv1');
lgraph = replaceLayer(lgraph, 'conv1', newConv1);

% Remove final classification layers
layersToRemove = {
    'conv10'
    'relu_conv10'
    'pool10'
    'prob'
    'ClassificationLayer_predictions'
};
lgraph = removeLayers(lgraph, layersToRemove);

% Add new classifier with class balancing
newLayers = [
    convolution2dLayer(1, 2, 'Name', 'final_conv', 'WeightLearnRateFactor', 15)
    globalAveragePooling2dLayer('Name', 'gap')
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'output', ...
        'Classes', classNames, ...
        'ClassWeights', classWeights)
];
lgraph = addLayers(lgraph, newLayers);

% Connect layers
lgraph = connectLayers(lgraph, 'drop9', 'final_conv');

% Verify network
analyzeNetwork(lgraph)

%% 3. Enhanced Training Configuration
options = trainingOptions('adam', ...
    'MiniBatchSize', 128, ...
    'MaxEpochs', 12, ...
    'InitialLearnRate', 0.0005, ...
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropFactor', 0.5, ...
    'LearnRateDropPeriod', 4, ...
    'ValidationData', imdsVal, ...
    'ValidationFrequency', 100, ...
    'Verbose', true, ...
    'ExecutionEnvironment', 'cpu', ...
    'Plots', 'training-progress', ...
    'OutputFcn', @(info)stopIfAccuracyNotImproving(info, 3));

%% 4. Train Network
trainedNet = trainNetwork(imdsTrain, lgraph, options);
save('pneumoniaModel_balanced.mat', 'trainedNet', '-v7.3');

%% 5. Evaluation and Testing
% Test on validation set
[valPreds, valScores] = classify(trainedNet, imdsVal);
valLabels = imdsVal.Labels;

% Confusion matrix
figure;
plotconfusion(valLabels, valPreds);
title('Validation Set Confusion Matrix');

% Precision/Recall for Normal class
[C,~] = confusionmat(valLabels, valPreds);
TP = C(1,1); % True positives (Normal)
FP = C(2,1); % False positives
FN = C(1,2); % False negatives

precision = TP/(TP+FP);
recall = TP/(TP+FN);
disp(['Normal Precision: ', num2str(precision)]);
disp(['Normal Recall: ', num2str(recall)]);

% Test specific normal image
testImgPath = fullfile('C:', 'Users', 'user', 'Downloads', 'archive', 'chest_xray', 'test', 'NORMAL', 'NORMAL2-IM-0352-0001.jpeg');
if isfile(testImgPath)
    testImg = preprocessXrayImage(testImgPath);
    [pred, scores] = classify(trainedNet, testImg);
    
    % Display results
    fig = figure('Name','Pneumonia Detection Result','Color','white');
    imshow(imread(testImgPath));
    
    resultText = sprintf(['True Label: NORMAL\n' ...
                        'Prediction: %s\n' ...
                        'Confidence: %.1f%%\n\n' ...
                        'Normal Score: %.4f\n' ...
                        'Pneumonia Score: %.4f'], ...
                        char(pred), max(scores)*100, scores(1), scores(2));
    
    if strcmp(char(pred), 'NORMAL')
        text(10, 30, resultText, 'Color', [0 0.8 0], 'FontSize', 12, 'FontWeight', 'bold');
        title('CORRECT: Normal X-ray', 'Color', [0 0.8 0]);
    else
        text(10, 30, resultText, 'Color', [0.8 0 0], 'FontSize', 12, 'FontWeight', 'bold');
        title('INCORRECT: Should be Normal', 'Color', [0.8 0 0]);
    end
else
    disp('Test image not found. Using random validation image:');
    valImg = readimage(imdsVal, find(imdsVal.Labels == 'NORMAL', 1));
    [pred, scores] = classify(trainedNet, valImg);
    
    fig = figure('Name','Pneumonia Detection Result','Color','white');
    imshow(valImg);
    title(sprintf('Prediction: %s (Normal Score: %.4f)', char(pred), scores(1)));
end

%% Helper Functions
function img = preprocessXrayImage(filename)
    % Read and resize to 112x112
    img = imread(filename);
    img = imresize(img, [112 112]);
    
    % Convert grayscale to RGB if needed
    if size(img, 3) == 1
        img = repmat(img, [1 1 3]);
    end
    
    % Convert to single precision
    img = im2single(img);
end

function stop = stopIfAccuracyNotImproving(info, patience)
    persistent bestLoss
    persistent triggerTimes
    
    stop = false;
    
    if isempty(bestLoss)
        bestLoss = info.ValidationLoss;
    end
    
    if info.ValidationLoss >= bestLoss
        triggerTimes = triggerTimes + 1;
    else
        bestLoss = info.ValidationLoss;
        triggerTimes = 0;
    end
    
    if triggerTimes >= patience
        stop = true;
        disp('Early stopping triggered');
    end
end
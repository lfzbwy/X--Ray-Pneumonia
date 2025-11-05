clc; clear; close all;

%% 1. Dataset Preparation
trainFolder = 'C:\Users\user\Downloads\archive\chest_xray\train';
imds = imageDatastore(trainFolder, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');

% Preprocessing function (112x112 RGB)
imds.ReadFcn = @(x) preprocessXrayImage(x);

% Split dataset (80/20)
[imdsTrain, imdsVal] = splitEachLabel(imds, 0.8, 'randomized');

%% 2. Network Modification
net = squeezenet;
lgraph = layerGraph(net);

% Calculate class weights
classCounts = countEachLabel(imdsTrain);
classWeights = 1./classCounts.Count;
classWeights = classWeights'/mean(classWeights);

% Replace input layer
inputLayer = imageInputLayer([112 112 3], 'Name', 'new_input');
lgraph = replaceLayer(lgraph, lgraph.Layers(1).Name, inputLayer);

% Modify early layers
newConv1 = convolution2dLayer(3, 64, 'Stride', 2, 'Padding', 'same', 'Name', 'new_conv1');
lgraph = replaceLayer(lgraph, 'conv1', newConv1);

% Remove final layers
layersToRemove = {'conv10', 'relu_conv10', 'pool10', 'prob', 'ClassificationLayer_predictions'};
lgraph = removeLayers(lgraph, layersToRemove);

% Add new classifier
lgraph = addLayers(lgraph, [
    convolution2dLayer(1, 2, 'Name', 'final_conv', 'WeightLearnRateFactor', 10)
    globalAveragePooling2dLayer('Name', 'gap')
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'output', 'Classes', categories(imdsTrain.Labels), 'ClassWeights', classWeights)
]);

% Connect layers
lgraph = connectLayers(lgraph, 'drop9', 'final_conv');

%% 3. Training Configuration
options = trainingOptions('adam', ...
    'MiniBatchSize', 128, ...
    'MaxEpochs', 10, ...
    'InitialLearnRate', 0.001, ...
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropFactor', 0.5, ...
    'LearnRateDropPeriod', 3, ...
    'ValidationData', imdsVal, ...
    'ValidationFrequency', 100, ...
    'Verbose', true, ...
    'ExecutionEnvironment', 'cpu', ...
    'Plots', 'training-progress');

%% 4. Train Network
trainedNet = trainNetwork(imdsTrain, lgraph, options);
save('pneumoniaModel.mat', 'trainedNet', '-v7.3');


%% 5. Clear Prediction Output
testImgPath = fullfile('C:','Users','user','Downloads','archive','chest_xray','train','NORMAL','NORMAL2-IM-1401-0001.jpeg');

if isfile(testImgPath)
    % Load and classify image
    testImg = preprocessXrayImage(testImgPath);
    [pred, scores] = classify(trainedNet, testImg);
    
    % Create figure
    try
        fig = figure('Name','Pneumonia Detection Result');
        imshow(imread(testImgPath));
        
        % Prepare result text
        trueLabel = 'NORMAL';
        isCorrect = strcmp(char(pred), trueLabel);
        
        % Create display text
        resultText = sprintf(['True Label: %s\n' ...
                            'Prediction: %s\n' ...
                            'Confidence: %.1f%%\n\n' ...
                            'Normal Score: %.4f\n' ...
                            'Pneumonia Score: %.4f'], ...
                            trueLabel, char(pred), max(scores)*100, scores(1), scores(2));
        
        % Display with color coding
        if isCorrect
            textColor = [0 0.8 0]; % Green
            title('CORRECT: Normal X-ray');
        else
            textColor = [0.8 0 0]; % Red
            title('INCORRECT: Misclassified as Pneumonia');
        end
        
        % Add text to image
        text(10, 30, resultText, 'Color', textColor, 'FontSize', 12, ...
            'VerticalAlignment', 'top', 'FontWeight', 'bold');
        
    catch ME
        disp('Figure display error. Showing text results:');
    end
    
    % Command window output
    disp('=====================================');
    disp('TEST RESULTS:');
    disp(['True Label: ' trueLabel]);
    disp(['Prediction: ' char(pred)]);
    disp(['Confidence: ' num2str(max(scores)*100) '%']);
    disp(['Normal Score: ' num2str(scores(1))]);
    disp(['Pneumonia Score: ' num2str(scores(2))]);
    disp('=====================================');
    
    % Accuracy assessment
    if scores(1) < scores(2)
        disp('WARNING: Model is over-predicting pneumonia!');
        disp('Recommended actions:');
        disp('1. Increase normal class weight during training');
        disp('2. Add more normal training examples');
        disp('3. Check for image quality issues');
    end
else
    disp(['Image not found: ' testImgPath]);
end

%% Helper function
function out = ifelse(condition, trueVal, falseVal)
    if condition
        out = trueVal;
    else
        out = falseVal;
    end
end
%% Helper Function
function img = preprocessXrayImage(filename)
    img = imread(filename);
    img = imresize(img, [112 112]);
    if size(img, 3) == 1
        img = repmat(img, [1 1 3]);
    end
    img = im2single(img);
end
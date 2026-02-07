clc; clear; close all;

%% --- Load MNIST CSV data ---
train_tbl = readtable("mnist_train.csv", "VariableNamingRule","preserve");
test_tbl  = readtable("mnist_test.csv",  "VariableNamingRule","preserve");

% Convert to numeric arrays
train_data = table2array(train_tbl);
test_data  = table2array(test_tbl);

% Normalize pixel values to [0,1]
train_data(:,2:end) = double(train_data(:,2:end)) / 255.0;
test_data(:,2:end)  = double(test_data(:,2:end)) / 255.0;

%% --- Create network ---
% MNIST: 28x28=784 inputs, two hidden layers, 10 outputs
network = Network([784, 300, 150, 10]);
network.eta = 0.01;  % learning rate

%% --- Train network with mini-batch SGD ---
epochs = 3;
mini_batch_size = 32;

network = network.SGD(train_data, epochs, mini_batch_size, test_data);

%% --- Save trained network ---
save("trained_network.mat", "network");
fprintf("Network saved to trained_network.mat\n");

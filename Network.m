classdef Network
    properties
        layers
        num_layers
        eta = 0.01; % learning rate
    end

    methods
        %% Constructor
        function network = Network(layer_sizes)
            network.num_layers = length(layer_sizes);
            network.layers = createArray(1, network.num_layers, "Layer");
            for i = 1:network.num_layers
                network.layers(i) = load_neurons(network.layers(i), layer_sizes(i));
                if i ~= 1
                    for j = 1:length(network.layers(i).neurons)
                        network.layers(i).neurons(j) = init(network.layers(i).neurons(j), layer_sizes(i-1));
                    end
                end
            end
        end

        %% Feedforward
        function outputs = feed_forward(network, inputs)
            input = inputs(:); % force column
            for l = 2:network.num_layers
                a_layer = zeros(length(network.layers(l).neurons),1);
                for j = 1:length(network.layers(l).neurons)
                    z = activate(network.layers(l).neurons(j), input);
                    if l == network.num_layers
                        a_layer(j) = z; % linear output
                    else
                        a_layer(j) = Network.ReLU(z);
                    end
                end
                input = a_layer(:);
            end
            outputs = input;
        end

        %% SGD
        function network = SGD(network, train_data, epochs, mini_batch_size, test_data)
            n = size(train_data,1);
            for e = 1:epochs
                idx = randperm(n);
                shuffled = train_data(idx,:);
                split_sizes = repmat(mini_batch_size,1,floor(n/mini_batch_size));
                remainder = n - sum(split_sizes);
                if remainder>0
                    split_sizes = [split_sizes remainder];
                end
                mini_batches = mat2cell(shuffled, split_sizes, size(train_data,2));
                for mb = 1:length(mini_batches)
                    network = network.update_mini_batch(mini_batches{mb});
                end
                if nargin > 4
                    acc = network.evaluate(test_data);
                    fprintf("Epoch %d: Test accuracy = %.2f%%\n", e, acc*100);
                else
                    fprintf("Epoch %d complete\n", e);
                end
            end
        end

        %% Update mini-batch
        function network = update_mini_batch(network, mini_batch)
            nabla_b = cell(network.num_layers,1);
            nabla_w = cell(network.num_layers,1);
            for l = 1:network.num_layers
                nabla_b{l} = zeros(length(network.layers(l).neurons),1);
                if l == 1
                    nabla_w{l} = [];
                else
                    nabla_w{l} = zeros(length(network.layers(l).neurons), length(network.layers(l-1).neurons));
                end
            end

            for i = 1:size(mini_batch,1)
                x = mini_batch(i,2:end)'; % column
                y = one_hot(mini_batch(i,1)); % column
                [delta_nabla_b, delta_nabla_w] = network.backprop(x, y);
                for l = 2:network.num_layers
                    nabla_b{l} = nabla_b{l} + delta_nabla_b{l};
                    nabla_w{l} = nabla_w{l} + delta_nabla_w{l};
                end
            end

            % update weights and biases
            m = size(mini_batch,1);
            for l = 2:network.num_layers
                for j = 1:length(network.layers(l).neurons)
                    network.layers(l).neurons(j).weights = network.layers(l).neurons(j).weights - ...
                        (network.eta/m) * nabla_w{l}(j,:);
                    network.layers(l).neurons(j).bias = network.layers(l).neurons(j).bias - ...
                        (network.eta/m) * nabla_b{l}(j);
                end
            end
        end

        %% Backpropagation
        function [nabla_b, nabla_w] = backprop(network, x, y)
            x = x(:); % ensure column
            y = y(:); % ensure column
            nabla_b = cell(network.num_layers,1);
            nabla_w = cell(network.num_layers,1);
            activations = cell(network.num_layers,1);
            zs = cell(network.num_layers,1);
            activations{1} = x;

            % Feedforward
            input = x;
            for l = 2:network.num_layers
                z_layer = zeros(length(network.layers(l).neurons),1);
                a_layer = zeros(length(network.layers(l).neurons),1);
                for j = 1:length(network.layers(l).neurons)
                    z = activate(network.layers(l).neurons(j), input);
                    z_layer(j) = z;
                    if l == network.num_layers
                        a_layer(j) = z;
                    else
                        a_layer(j) = Network.ReLU(z);
                    end
                end
                zs{l} = z_layer(:);
                activations{l} = a_layer(:);
                input = a_layer(:);
            end

            % Output layer delta
            delta = activations{end} - y; % column
            nabla_b{end} = delta; 
            nabla_w{end} = delta * activations{end-1}'; % n×1 * 1×m = n×m

            % Backpropagate to hidden layers
            for l = network.num_layers-1:-1:2
                W = zeros(length(network.layers(l+1).neurons), length(network.layers(l).neurons));
                for n = 1:length(network.layers(l+1).neurons)
                    W(n,:) = network.layers(l+1).neurons(n).weights;
                end
                sp = Network.ReLU_prime(zs{l}); % column
                delta = W' * delta .* sp;       % column
                nabla_b{l} = delta;
                nabla_w{l} = delta * activations{l-1}';
            end
        end

        %% Evaluate
        function acc = evaluate(network, test_data)
            correct = 0;
            for i = 1:size(test_data,1)
                x = test_data(i,2:end)';
                y = test_data(i,1);
                output = network.feed_forward(x);
                [~, pred] = max(output);
                if pred-1 == y
                    correct = correct + 1;
                end
            end
            acc = correct / size(test_data,1);
        end
    end

    %% Static activation functions
    methods (Static)
        function out = ReLU(x)
            out = max(0,x);
        end

        function out = ReLU_prime(x)
            out = double(x > 0);
        end
    end
end

%% One-hot helper
function oh = one_hot(val)
    oh = zeros(10,1);
    oh(val+1) = 1;
end

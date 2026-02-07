

% Neuron

classdef Neuron
    properties
        bias
        weights
    end

    methods
        function neuron = Neuron()
            neuron.bias;
            neuron.weights;
        end

        function neuron = init(neuron, layer_prev_size)
            mu = 0;
            sigma = sqrt(2 / layer_prev_size);
            pd = makedist('Normal', 'mu', mu, 'sigma', sigma);
            neuron.weights = random(pd, 1, layer_prev_size);
            neuron.bias = 0.01;
        end

        function neuron = update_bias(neuron, bias)
            neuron.bias = bias;
        end

        function neuron = update_weights(neuron, weights)
            neuron.weights = weights;
        end

        function output = activate(neuron, inputs)
            output = dot(inputs, neuron.weights) + neuron.bias;
        end
    end
end
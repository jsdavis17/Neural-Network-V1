

% Layer

classdef Layer
    properties
        neurons
    end

    methods
        function layer = Layer()
            layer.neurons;
        end

        function layer = load_neurons(layer, size)
            layer.neurons = createArray(1, size, "Neuron");
        end
    end
end
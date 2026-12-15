import numpy as np


class Layer:
    def __init__(self, input_dim, size, activation_method):
        self.activation_method = activation_method
        scale = np.sqrt((2 if activation_method == "relu" else 1) / input_dim)
        self.weights = np.random.normal(0, scale, (size, input_dim))
        self.biases = np.zeros((size, 1))

    def mutate(self, std, probability):
        for params in (self.weights, self.biases):
            mask = np.random.random(params.shape) < probability
            params[mask] += np.random.normal(0, std, mask.sum())

    def forward_prop(self, x_input):
        output = self.weights @ x_input + self.biases
        if self.activation_method == "relu":
            return np.maximum(0, output)
        return output

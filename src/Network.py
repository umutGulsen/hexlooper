from Layer import Layer


class Network:
    def __init__(self, layer_sizes, input_dim, activator):
        if not layer_sizes or layer_sizes[-1] != 6:
            raise ValueError("Hexlooper requires six action outputs")
        self.layers = []
        for size in layer_sizes[:-1]:
            self.layers.append(Layer(input_dim, size, activator))
            input_dim = size
        self.layers.append(Layer(input_dim, 6, "linear"))

    def mutate(self, std, probability):
        if std:
            for layer in self.layers:
                layer.mutate(std, probability)

    def forward_prop(self, x):
        for layer in self.layers:
            x = layer.forward_prop(x)
        return x

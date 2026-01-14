
from Layers.dense import dense
import tensorflow as tf
class MLP():
    def __init__(self, depth, input_dim, activation="Sigmoid", width = None, custom_architecture=None):
        self.width = width
        self.depth = depth
        self.input_dim = input_dim
        self.layers = []
        self.custom_architecture = custom_architecture
        if custom_architecture == None:
            if width != None:
                layer = dense(width=self.width, input_dim=self.input_dim, activation=activation)
                self.layers.append(layer)
                for i in range(self.depth - 1):
                    layer = dense(width=self.width, input_dim=self.layers[i].width, activation=activation)
                    self.layers.append(layer)
        else:
            layer = dense(width=self.custom_architecture[0], input_dim=self.input_dim, activation=activation)
            self.layers.append(layer)
            for i in range(self.depth - 1):
                layer = dense(width=self.custom_architecture[i + 1], input_dim=self.layers[i].width, activation=activation)
                self.layers.append(layer)
        self.output = self.layers[self.depth - 1]


    @tf.function
    def forward_pass(self, input):
        MLP_neurons = []
        neurons = self.layers[0].forward_pass(input)
        MLP_neurons.append(neurons)
        for i in range(self.depth - 1):
            neurons = self.layers[i + 1].forward_pass(neurons)
            MLP_neurons.append(neurons)
        return MLP_neurons

    def assign_neurons(self, neuron_array):
        for i in tf.range(self.depth):
            self.layers[i].assign_neurons(neuron_array[i])





        for i in range(self.depth - 1):
            self.layers[i + 1].forward_pass(self.layers[i].neurons)
        return self.output.neurons

    def gather_gradient_variables(self):
        gradient_variables = []
        for i in range(self.depth):
            gradient_variables.append(self.layers[i].gather_gradient_variables())
        return gradient_variables



    def print_output(self):
        print("Output: " + str(self.output.neurons))

    def print_weights(self):
        print("Weights: ")
        for i in range(self.depth):
            print("\tСлой " + str(i) + ": " + str(self.layers[i].weights))


    def prepare_learn(self):
        weights_correstions = []
        gradient_layers = []
        gradient_parameters = []
        for i in range(self.depth):
            entry = [0, 0]
            entry[0] = self.layers[i].weights
            entry[1] = self.layers[i].weights_correction
            gradient_parameters.append(entry)
        return gradient_parameters


    def learn(self, learning_rate, output, tape):
        for i in range(self.depth):
            self.layers[self.depth - i - 1].learn(learning_rate, output, tape)

    def apply_learning(self, parameters_correction, learning_rate=0.001):
        for i in range(self.depth):
            self.layers[i].apply_learning(parameters_correction[i], learning_rate=learning_rate)
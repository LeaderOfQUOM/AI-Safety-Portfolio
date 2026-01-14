
import tensorflow as tf
from Activations import *
class dense():
    def __init__(self, width, input_dim, weights=None, values=None, activation="Sigmoid"):
        self.width = width
        self.input_dim = input_dim
        self.values = values
        self.activation = generate_activation(activation)
        self.neurons = tf.Variable(tf.random.uniform(shape = [self.width], minval = -1.0, maxval = 1.0), trainable=False)
        if weights == None:
            self.weights = tf.Variable(tf.random.uniform(shape = [self.width, self.input_dim], minval = -1.0, maxval = 1.0))
        else:
            self.weights = weights
        self.weights_correction = tf.Variable(tf.zeros(shape = [self.width, self.input_dim]), trainable=False)
        self.biases = tf.Variable(tf.random.uniform(shape = [self.width], minval = -1.0, maxval = 1.0))
        self.biases_correction = tf.Variable(tf.zeros(shape=[self.width]), trainable=False)

    @tf.function
    def forward_pass(self, input):
        neurons = tf.linalg.matvec(self.weights, input) + self.biases
        neurons = tf.map_fn(self.activation, neurons)
        return neurons

    def assign_neurons(self, neurons):
        self.neurons.assign(neurons)

    def gather_gradient_variables(self):
        gradient_variables = []
        gradient_variables.append(self.weights)
        gradient_variables.append(self.biases)
        return gradient_variables



    def print_output(self):
        print("Output: " + str(self.neurons))

    def print_weights(self):
        print("Weights: " + str(self.weights))

    def learn(self, learning_rate, output, tape):
        gradient = tape.gradient(output, self.weights)
        self.weights_correction.assign_sub(gradient * learning_rate)

    def apply_learning(self, parameters_correction, learning_rate=0.001):
        weights = parameters_correction[0]
        biases = parameters_correction[1]
        weights_norm = tf.norm(weights)
        biases_norm = tf.norm(biases)
        self.weights.assign_sub(weights * learning_rate / weights_norm)
        self.biases.assign_sub(biases * learning_rate / biases_norm)



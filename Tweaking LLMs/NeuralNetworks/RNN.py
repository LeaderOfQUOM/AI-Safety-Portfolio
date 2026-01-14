

from NeuralNetworks.MLP import MLP
import tensorflow as tf
from Activations import *

class RNN():

    def __init__(self, width, depth, alphabet, embedding_width=None, embedding_depth=None):
        self.width = width
        self.depth = depth
        self.alphabet = alphabet
        self.inverse_alphabet = []
        for i in range(len(self.alphabet)):
            self.inverse_alphabet.append(0)
        for i in self.alphabet:
            self.inverse_alphabet[self.alphabet[i]] = i
        self.outputs = []
        self.embedding_in = MLP(depth=2, input_dim=len(self.alphabet), custom_architecture=[20, self.width], activation="Sigmoid")
        self.embedding_out = MLP(depth=2, input_dim=self.width, custom_architecture=[20, len(self.alphabet)], activation="Sigmoid")
        self.hidden_neurons = []
        self.hidden_weights = []
        self.hidden_biases = []
        for i in range(depth):
            layer = tf.Variable(tf.random.uniform(shape=[self.width], minval=-1.0, maxval=1.0), trainable=False)
            self.hidden_neurons.append(layer)

        for i in range(depth):
            hidden_weights_hidden = tf.Variable(tf.random.uniform(shape=[self.width, self.width], minval=-1.0, maxval=1.0))
            hidden_weights_input = tf.Variable(tf.random.uniform(shape=[self.width, self.embedding_in.output.width], minval=-1.0, maxval=1.0))
            hidden_weights = tf.Variable(tf.concat([hidden_weights_input, hidden_weights_hidden], axis=1))
            hidden_biases = tf.Variable(tf.random.uniform(shape=[self.width], minval=-1.0, maxval=1.0))
            self.hidden_weights.append(hidden_weights)
            self.hidden_biases.append(hidden_biases)
        self.gradient_variables = self.gather_gradient_variables()


    @tf.function
    def forward_pass(self, input, input_length):
        inputs = []
        for i in range(input_length):
            embedded_input = self.embedding_in.forward_pass(input[i])[self.embedding_in.depth - 1]
            inputs.append(embedded_input)

        for i in range(self.depth):
            hidden_state = tf.zeros(shape=[self.width], dtype=tf.float32)
            for j in range(input_length):
                cell_output = self.calculate_cell(j, i, hidden_state, inputs[j])
                hidden_state = cell_output
                inputs[j] = cell_output
        for i in range(input_length):
            inputs[i] = self.embedding_out.forward_pass(inputs[i])[self.embedding_out.depth - 1]
        outputs = tf.stack(inputs)
        return outputs



    @tf.function
    def calculate_cell(self, x, y, hidden_state, input):
        full_input = tf.concat([input, hidden_state], axis = 0)
        condition = (x == 0)
        pred = tf.constant(condition, dtype = tf.bool)
        hidden_state_zero = lambda: tf.zeros(shape=[self.width])
        hidden_state_not_zero = lambda: hidden_state
        hidden_state_ = tf.cond(pred, hidden_state_zero, hidden_state_not_zero)
        output = tf.linalg.matvec(self.hidden_weights[y], full_input) + self.hidden_biases[y]
        output = tf.map_fn(leaky_relu, output)
        return output

    def gather_gradient_variables(self):
        gradient_variables = []
        gradient_variables.append(self.embedding_in.gather_gradient_variables())
        gradient_variables.append(self.embedding_out.gather_gradient_variables())
        gradient_variables.append(self.hidden_weights)
        gradient_variables.append(self.hidden_biases)
        return gradient_variables


    #@tf.function
    def learn(self, input, answer, tape=None):
        with tf.GradientTape() as tape:
            outputs = self.forward_pass(input, len(input))

            errors = []
            for i in range(len(input)):
                output_vector = outputs[i]
                answer_vector = answer[i]
                error = self.calculate_error(output_vector, answer_vector)
                errors.append(error)

            source_gradients = tape.gradient(errors, self.gradient_variables)
            return source_gradients

    def apply_learning(self, parameters_correction, learning_rate = 0.001):
        self.embedding_in.apply_learning(parameters_correction[0], learning_rate=learning_rate)
        self.embedding_out.apply_learning(parameters_correction[1], learning_rate=learning_rate)
        for i in range(len(parameters_correction[2])):
            weights_norm = tf.norm(parameters_correction[2][i])
            biases_norm = tf.norm(parameters_correction[3][i])
            self.hidden_weights[i].assign_sub(parameters_correction[2][i] * learning_rate / weights_norm)
            self.hidden_biases[i].assign_sub(parameters_correction[3][i] * learning_rate / biases_norm)




    def code_input(self, input):
        coded_input = tf.TensorArray(size=len(input), dtype=tf.float32)
        for i in range(len(input)):
            position = self.alphabet[input[i]]
            one_hot = self.generate_one_hot(position)
            coded_input = coded_input.write(i, one_hot)
        return coded_input.stack()

    def code_answer(self, input):
        coded_answer = []
        for i in range(len(input)):
            coded_answer.append(self.generate_one_hot(self.alphabet[input[i]]))
        return coded_answer


    def generate_one_hot(self, position):
        one_hot = tf.Variable(tf.zeros(shape=[len(self.alphabet)]), dtype=tf.float32)
        one_hot = one_hot.numpy()
        one_hot[position] = 1.0
        one_hot = tf.convert_to_tensor(one_hot)
        return one_hot

    def print_output(self):
        for i in range(len(self.outputs)):
            print(self.outputs[i])

    def decode_output(self, output):
        length = len(output)
        output_ = ""
        for i in range(length):
            output_vector = output[i].numpy()
            max_value = 0
            letter_index = 0
            for j in range(len(self.alphabet)):
                if output_vector[j] > max_value:
                    max_value = output_vector[j]
                    letter_index = j
            output_ = output_ + self.inverse_alphabet[letter_index]
        return output_

    def calculate_error(self, output, answer):
        error__ = tf.square(output - answer)
        error_ = tf.reduce_sum(error__)
        error = tf.sqrt(error_)
        return error


import numpy
import tensorflow as tf
from PIL import Image
import numpy as np
import PyQt5

class NeuralNetwork():
    def __init__(self, hidden_layers, layer_width):

        self.hidden_layers = hidden_layers
        self.neurons = []
        self.weights = [[]]
        initial_neurons = tf.random.uniform(shape=[(28 * 28), 1], minval = -1.0, maxval= 1.0)
        self.neurons.append(initial_neurons)
        for layer in range(hidden_layers):
            self.neurons.append(tf.zeros(shape=[layer_width, 1]))
            self.weights.append(tf.Variable(tf.random.uniform(shape=[tf.shape(self.neurons[layer + 1])[0], tf.shape(self.neurons[layer])[0]], minval = -1.0, maxval= 1.0)))
        self.weights.append(tf.Variable(tf.random.uniform(shape=[10, layer_width], minval = -1.0, maxval= 1.0)))
        self.neurons.append(tf.zeros(shape=[10, 1]))






    def load_image(self, path):
        image = np.array(Image.open(path))
        numpy_array = np.reshape(image, [(28 * 28), 1]).astype(numpy.float32) / 256
        self.neurons[0] = tf.convert_to_tensor(numpy_array)



    def process_image(self, path):
        self.load_image(path)
        for layer in range(self.hidden_layers + 1):
            #print(layer)
            self.neurons[layer + 1] = tf.keras.activations.sigmoid((self.weights[layer + 1] @ self.neurons[layer]))


    def process_number(self):
        vector = tf.keras.utils.normalize(self.neurons[self.hidden_layers + 1], axis=0, order=2)

        for i in range(1):
            print(str(i) + ": " + "{:.1f}".format(vector[i].numpy()[0] * 100) + "%")

        return vector

    def train(self, delta, path):
        with tf.GradientTape(persistent=True) as tape:
            self.process_image(path)
            result_vector = tf.constant([[1.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0]])
            result = tf.norm(self.neurons[self.hidden_layers + 1] - result_vector, ord='euclidean')
            #print(result)
            weight_shift = [None] * (self.hidden_layers + 1)
            for layer in range(self.hidden_layers + 1):
                weight_shift = tape.gradient(result, self.weights[layer + 1]) * delta
                #print(weight_shift)
                self.weights[layer + 1].assign_sub(weight_shift)
    def train_(self):
        print("Cringe")
        self.train(1, "Dataset/train/0/1.png")
        print("end_cringe")
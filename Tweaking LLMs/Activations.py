
import math
import tensorflow as tf



@tf.function
def sigmoid(x):
    return 1 / (1 + math.e ** (-1 * x))

@tf.function
def tanh(x):
    activate = (math.e ** x - math.e ** (-x)) / (math.e ** x + math.e ** -x)
    return activate

@tf.function
def relu(x):
    return tf.maximum(0.0, x)

@tf.function
def leaky_relu(x, a=0.01):
    activate = tf.maximum(a * x, x)
    #return tf.minimum(activate, 0.99 + a * activate)
    return activate

@tf.function
def dummy(x):
    return x * 1000

def generate_activation(type="Sigmoid"):
    if type == "Sigmoid":
        return sigmoid
    if type == "tanh":
        return tanh
    if type == "ReLu":
        return relu
    if type == "leaky_ReLu":
        return leaky_relu
    if type == "dummy":
        return dummy




import os
import sys

import numpy
import random
import PIL
from time import sleep

import matplotlib.pyplot as plt
import numpy as np

from NetworkWidget import NetworkWidget
from NeuralNetwork import NeuralNetwork

from PyQt5 import QtWidgets, QtCore

import tensorboard


os.environ["TF_CPP_MIN_LOG_LEVEL"] = "0"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

logfile = "tf_log.txt"
os.environ["TF_CPP_LOG_FILE"] = logfile

from PIL import Image
import tensorflow as tf
from tensorflow.python.platform import build_info as tf_build_info

print("Is GPU available: " + str(tf.test.is_gpu_available()) + " " + str(tf.config.list_physical_devices()))



neural_network = NeuralNetwork(2, 20)
app = QtWidgets.QApplication(sys.argv)
widget = NetworkWidget(neural_network)
neural_network.train(1, "Dataset/train/0/1.png")
exit(app.exec_())



neural_network.load_image("Dataset/train/0/1.png")

neural_network.process_image("Dataset/train/0/1.png")
neural_network.process_number()


weights1 = neural_network.weights[1][0]



for i in range(50):
    pass
    neural_network.train(1, "Dataset/train/0/1.png")
    #neural_network.process_image("Dataset/train/0/1.png")
    #neural_network.process_number()
    sleep(0.2)

weights2 = neural_network.weights[1][0]

print(weights2 - weights1)



neural_network.process_image("Dataset/train/0/1.png")
neural_network.process_number()









import numpy
import tensorflow as tf
from PIL import Image
import numpy as np
import PyQt5





#alphabet = { "а": 0, "б": 1, "в": 2,
#}

alphabet = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
alphabet = {"а": 0, "б": 1, "в": 2, "г": 3, "д": 4, "е": 5, "ё": 6, "ж": 7, "з": 8, "и": 9, "й": 10,
            "к": 11, "л": 12, "м": 13, "н": 14, "о": 15, "п": 16, "р": 17, "с": 18, "т": 19, "у": 20, "ф": 21,
            "х": 22, "ц": 23, "ч": 24, "ш": 25, "щ": 26, "ъ": 27, "ы": 28, "ь": 29, "э": 30, "ю": 31, "я": 32}

#result_alphabet = ""
#for i in range(33):
#    result_alphabet = result_alphabet + "\"" + alphabet[i] + "\": " + str(i) + ", "
#print(result_alphabet)



class RNN():

    def __init__(self, layer_width=20, embedding_width=20):
        self.alphabet = {"а": 0, "б": 1, "в": 2, "г": 3, "д": 4, "е": 5, "ё": 6, "ж": 7, "з": 8, "и": 9, "й": 10,
            "к": 11, "л": 12, "м": 13, "н": 14, "о": 15, "п": 16, "р": 17, "с": 18, "т": 19, "у": 20, "ф": 21,
            "х": 22, "ц": 23, "ч": 24, "ш": 25, "щ": 26, "ъ": 27, "ы": 28, "ь": 29, "э": 30, "ю": 31, "я": 32, ".": 33}
        self.layer_width = layer_width
        self.embedding_width = embedding_width
        self.embedding_weights = tf.random.uniform(shape=[self.embedding_width, len(self.alphabet)], minval = -1.0, maxval = 1.0)    #Веса эмбеддингов форма = [длина эмбединга, длина алфавита]
        self.RNN_weights = tf.random.uniform(shape = [self.layer_width, self.layer_width + self.embedding_width], minval = -1.0, maxval = 1.0)
        self.inputs = []
        self.outputs = []
        self.RNN_neurons = []
    def init_sequence(self):
        









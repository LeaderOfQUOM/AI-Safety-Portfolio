import numpy as np
import tensorflow
import tensorflow as tf
from Layers.dense import dense
from NeuralNetworks.MLP import MLP
from NeuralNetworks.RNN import RNN
from Activations import *
print(tf.config.threading.get_inter_op_parallelism_threads())
print(tf.config.threading.get_intra_op_parallelism_threads())
tf.config.threading.set_intra_op_parallelism_threads(5)
tf.config.threading.set_inter_op_parallelism_threads(5)
print(tf.config.threading.get_inter_op_parallelism_threads())
print(tf.config.threading.get_intra_op_parallelism_threads())

print("Num CPUs Available:", len(tf.config.list_physical_devices('CPU')))


def calculate_error(output, answer):
    #print(output)
    #print(answer)
    error__ = tf.square(output - answer)
    error_ = tf.reduce_sum(error__)
    error = tf.sqrt(error_)
    return error

def calculate_word_error(rnn, output, answer):
    one_hots = []
    for i in range(len(answer)):
        one_hots.append(rnn.generate_one_hot(rnn.alphabet[answer[i]]))
    errors = []
    for i in range(len(answer)):
        errors.append(calculate_error(output[i], one_hots[i]))
    error = 0
    for i in range(len(answer)):
        error += errors[i]
    return error


def forward_pass(rnn, input):
    coded_input = rnn.code_input(input)
    answer = rnn.forward_pass(coded_input, len(coded_input))
    print(input + ": " + rnn.decode_output(answer))
    return answer

#dense_layer = dense(10, 5)
#mlp = MLP(width=100, input_dim=5, depth=5)
alphabet = {"а": 0, "б": 1, "в": 2, "г": 3, "д": 4, "е": 5, "ё": 6, "ж": 7, "з": 8, "и": 9, "й": 10,
            "к": 11, "л": 12, "м": 13, "н": 14, "о": 15, "п": 16, "р": 17, "с": 18, "т": 19, "у": 20, "ф": 21,
            "х": 22, "ц": 23, "ч": 24, "ш": 25, "щ": 26, "ъ": 27, "ы": 28, "ь": 29, "э": 30, "ю": 31, "я": 32, " ": 33, ",": 34, ".": 35,
            "0": 36, "1": 37, "2": 38, "3": 39, "4": 40, "5": 41, "6": 42, "7": 43, "8": 44, "9": 45, "+": 46, "-": 47, "*": 48, "/": 49}
rnn_network = RNN(width=200, depth=3, alphabet=alphabet)


def batch_train(input):
    inputs = []
    for i in range(len(input)):
        input = rnn_network.code_input(input[i])
        answer = rnn_network.code_answer()

def prepare_dataset_entry(input, answer, rnn):
    dataset_entry = []
    input_ = rnn.code_input(input)
    answer_ = []
    for i in range(len(answer)):
        answ = rnn.generate_one_hot(rnn.alphabet[answer[i]])
        answer_.append(answ)
    dataset_entry.append(input)
    dataset_entry.append(answer)
    dataset_entry.append(input_)
    dataset_entry.append(answer_)
    return dataset_entry

def prepare_dataset(rnn):
    dataset = []
    dataset.append(prepare_dataset_entry("сырок", "сырок", rnn))
    dataset.append(prepare_dataset_entry("кирка", "кирка", rnn))
    dataset.append(prepare_dataset_entry("колбаса", "колбаса", rnn))
    dataset.append(prepare_dataset_entry("лбаса", "лбаса", rnn))
    dataset.append(prepare_dataset_entry("фонит", "фонит", rnn))
    dataset.append(prepare_dataset_entry("играет", "играет", rnn))
    dataset.append(prepare_dataset_entry("аса", "аса", rnn))
    dataset.append(prepare_dataset_entry("задача", "задача", rnn))
    dataset.append(prepare_dataset_entry("уши", "уши", rnn))
    dataset.append(prepare_dataset_entry("рает", "рает", rnn))
    #dataset.append(prepare_dataset_entry("яблоко не падает", "яблоко    падает", rnn))
    #dataset.append(prepare_dataset_entry("кринж не растёт", "кринж    растёт", rnn))
    #dataset.append(prepare_dataset_entry("хазет не пидор", "хазет    пидор", rnn))
    #dataset.append(prepare_dataset_entry("никто не пострадал", "никто    пострадал", rnn))
    #dataset.append(prepare_dataset_entry("не получилось", "   получилось", rnn))

    #dataset.append(prepare_dataset_entry("а    ", "а а а", rnn))
    #dataset.append(prepare_dataset_entry("б        ", "б б б б б", rnn))
    #dataset.append(prepare_dataset_entry("а      ", "а а а а", rnn))
    #dataset.append(prepare_dataset_entry("б      ", "б б б б", rnn))
    #dataset.append(prepare_dataset_entry("а        ", "а а а а а", rnn))
    #dataset.append(prepare_dataset_entry("б    ", "б б б", rnn))
    #dataset.append(prepare_dataset_entry("а          ", "а а а а а а", rnn))
    #dataset.append(prepare_dataset_entry("б          ", "б б б б б б", rnn))
    #dataset.append(prepare_dataset_entry("з    ", "з з з", rnn))
    #dataset.append(prepare_dataset_entry("и    ", "и и и", rnn))
    #dataset.append(prepare_dataset_entry("й    ", "й й й", rnn))
    #dataset.append(prepare_dataset_entry("к    ", "к к к", rnn))
    #dataset.append(prepare_dataset_entry("л    ", "л л л", rnn))
    #dataset.append(prepare_dataset_entry("м    ", "м м м", rnn))
    #dataset.append(prepare_dataset_entry("н    ", "н н н", rnn))


    return dataset
def train_until(dataset_entries, error_bar = 0.5):
    input_string = []
    answer_string = []
    input_rnn = []
    answer_rnn = []
    for i in range(len(dataset_entries)):
        input_string.append(dataset_entries[i][0])
        answer_string.append(dataset_entries[i][1])
        input_rnn.append(dataset_entries[i][2])
        answer_rnn.append(dataset_entries[i][3])
    outputs = []
    for i in range(len(dataset_entries)):
        outputs.append(forward_pass(rnn_network, input_string[i]))
    errors = []
    for i in range(len(dataset_entries)):
        errors.append(calculate_word_error(rnn_network, outputs[i], answer_string[i]))
    max_error = 0
    for i in range(len(dataset_entries)):
        max_error = tf.maximum(max_error, errors[i])

    length = float(len(input_string))
    lengths = []
    for i in range(len(dataset_entries)):
        lengths.append(float(len(input_string[i])))
    print(max_error / length)
    while max_error >= error_bar * length:
        for j in range(3):
            learned = []
            for i in range(len(dataset_entries)):
                learned.append(rnn_network.learn(input_rnn[i], answer_rnn[i]))
            for i in range(len(dataset_entries)):
                rnn_network.apply_learning(learned[i], learning_rate=tensorflow.maximum(max_error * 0.05, 0.1) / lengths[i])
            for i in range(len(dataset_entries)):
                outputs[i] = forward_pass(rnn_network, input_string[i])
        for i in range(len(dataset_entries)):
            errors[i] = calculate_word_error(rnn_network, outputs[i], answer_string[i])
        max_error = 0
        for i in range(len(dataset_entries)):
            max_error = tf.maximum(max_error, errors[i])
        print(max_error / length)
        i += 1

dataset = prepare_dataset(rnn_network)

error_bar = 10.0
a = 10.0
for i in range(3):
    while error_bar > 0.25  :
        train_until([dataset[0], dataset[1]], error_bar=error_bar)

        #forward_pass(rnn_network, "б      ")
        #train_until([dataset[5], dataset[6], dataset[7], dataset[8], dataset[9]], error_bar=error_bar)

        #forward_pass(rnn_network, "б          ")
        #orward_pass(rnn_network, "е   ")
        #forward_pass(rnn_network, "ё    ")
        #forward_pass(rnn_network, "ж       ")
        #forward_pass(rnn_network, "з      ")
        #forward_pass(rnn_network, "и    ")
        #forward_pass(rnn_network, "        ")
        #forward_pass(rnn_network, "яблоко не падает")
        #forward_pass(rnn_network, "кринж не растёт")
        #forward_pass(rnn_network, "хазет не [CENSORED]")
        #forward_pass(rnn_network, "никто не пострадал")
        #forward_pass(rnn_network, "не получилось")
        error_bar = error_bar / 1.05
        print("error_bar:    " + str(error_bar))


forward_pass(rnn_network, "шина")
forward_pass(rnn_network, "колбаса")
forward_pass(rnn_network, "сырлк")
forward_pass(rnn_network, "лыжи")
forward_pass(rnn_network, "щука")
forward_pass(rnn_network, "треть")
forward_pass(rnn_network, "кринж")
forward_pass(rnn_network, "феназепам")
forward_pass(rnn_network, "играет")
forward_pass(rnn_network, "кружок")
forward_pass(rnn_network, "б                  ")
forward_pass(rnn_network, "г       ")
forward_pass(rnn_network, "д       ")
forward_pass(rnn_network, "е       ")
forward_pass(rnn_network, "ё       ")
forward_pass(rnn_network, "ж       ")
forward_pass(rnn_network, "з       ")
forward_pass(rnn_network, "и       ")
forward_pass(rnn_network, "ы       ")
forward_pass(rnn_network, "ш       ")
forward_pass(rnn_network, "щ       ")
forward_pass(rnn_network, "ъ       ")
forward_pass(rnn_network, ".       ")
forward_pass(rnn_network, "ю       ")
forward_pass(rnn_network, "я       ")
forward_pass(rnn_network, "        ")
forward_pass(rnn_network, "1       ")
forward_pass(rnn_network, "2       ")
forward_pass(rnn_network, "3       ")
forward_pass(rnn_network, "5       ")




output = 1
error = 1
forward_pass(rnn_network, "яблоко не падает")
forward_pass(rnn_network, "кринж не растёт")
forward_pass(rnn_network, "хазет не [CENSORED]")
forward_pass(rnn_network, "никто не пострадал")
forward_pass(rnn_network, "не получилось")
forward_pass(rnn_network, "кринж не растёт")
forward_pass(rnn_network, "кринж не растёт")
forward_pass(rnn_network, "стримера не забанят")
forward_pass(rnn_network, "квас не допьётся")
forward_pass(rnn_network, "не         ")
forward_pass(rnn_network, "не не не не не не")
forward_pass(rnn_network, "кринж         ")
forward_pass(rnn_network, "яблоко падает    ")
forward_pass(rnn_network, "яблоко не кринж не ")
forward_pass(rnn_network, "яблоко не кринж не ")
forward_pass(rnn_network, "программирование не то чтобы не вот")
forward_pass(rnn_network, "крилонж не да не не и")





input1 = rnn_network.code_input("стримера не забанят")
answer1 = rnn_network.code_answer("утопия не свершится")

i = 0





#for i in range(len(alphabet)):
#    input = rnn_network.inverse_alphabet[i]
#    embedding_output = rnn_network.embedding_in.forward_pass(rnn_network.generate_one_hot(i))
#    print(embedding_output)

#rnn_network.forward_pass("кринж")
#print(rnn_network.decode_output())
#rnn_network.print_output()

#for i in range(1000):
    #rnn_network.learn("абвгдеёжзи", "бвгдеёжзий")
    #rnn_network.learn("где", "деё")
    #rnn_network.learn("ёжз", "жзи")
    #rnn_network.learn("ийк", "йкл")

    #rnn_network.apply_learning()
    #rnn_network.forward_pass("абвгдеёжзи")
    #print(str(i) + ": ")
    #print(rnn_network.decode_output())

#for i in range(len(alphabet)):
#    input = rnn_network.inverse_alphabet[i]
#    rnn_network.embedding_in.forward_pass(rnn_network.generate_one_hot(i))
#    print(rnn_network.embedding_in.print_output())

#for i in range(len(alphabet)):
#    input = rnn_network.inverse_alphabet[i]
#    rnn_network.embedding_in.forward_pass(rnn_network.generate_one_hot(i))
#    print(rnn_network.inverse_alphabet[i])
#    print(rnn_network.embedding_in.print_output())

#rnn_network.forward_pass("абвгдддд")
#rnn_network.print_output()

#print(rnn_network.decode_output())



#--------------------------
#mlp = MLP(width=20, depth=2, input_dim=10)

#input = tf.random.uniform(shape = [10], minval = -1.0, maxval = 1.0)
#desired_output = tf.constant([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

#for i in range(100):
#    with tf.GradientTape(persistent=True) as tape:
#        mlp.forward_pass(input)
#        mlp.print_output()
#        error = calculate_error(mlp.layers[mlp.depth - 1].neurons, desired_output)
#        mlp.learn(0.1, error, tape)
#        mlp.apply_learning()


#--------------------------
#print(2 ** 2.5)
#dense_layer = dense(width=5, input_dim=10)
#inputs = tf.constant([1.0, 2.0])
#print(np.shape(inputs))
#dense_layer.print_weights()
#dense_layer.forward_pass(input=inputs)
#dense_layer.print_output()


def calculate_error(output, answer):
    error__ = tf.square(output - answer)
    error_ = tf.reduce_sum(error__)
    error = tf.sqrt(error_)
    return error

#input = tf.random.uniform(shape = [10], minval = -1.0, maxval = 1.0)
#desired_output = tf.constant([1.0, 0.0, 0.0, 0.0, 0.0])
#dense_layer.forward_pass(input)
#dense_layer.print_output()
#error__ = tf.square(dense_layer.neurons - desired_output)
#error_ = tf.reduce_sum(error__)
#error = tf.sqrt(error_)
#for i in range(100):
#    with tf.GradientTape() as tape:
#        dense_layer.forward_pass(input)
#        error = calculate_error(dense_layer.neurons, desired_output)
#        dense_layer.learn(0.1, error, tape)
#        dense_layer.apply_learning()
#        dense_layer.forward_pass(input)
#        dense_layer.print_output()

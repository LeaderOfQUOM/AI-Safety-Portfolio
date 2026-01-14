
import PyQt5
from PyQt5 import QtWidgets
from PyQt5.QtGui import QBrush, QPainter, QColor
from PyQt5.QtCore import Qt, QThread
from PyQt5.QtWidgets import QPushButton, QGraphicsScene, QGraphicsRectItem, QGraphicsItemGroup
import tensorflow as tf

from NeuralNetwork import NeuralNetwork
from WeightScene import WeightScene


class NetworkWidget(QtWidgets.QGraphicsView):

    def __init__(self, neural_network):
        super().__init__()
        self.neural_network = neural_network
        self.weight_size = 20
        self.resize(400, 300)
        self.setGeometry(0, 0, 355, 280)
        self.setWindowTitle("This is PyQt Widget example")

        self.init_weight_scene()
        self.init_GUI()
        self.setScene(self.weights_scene)
        self.show()





    def mousePressEvent(self, event):
        pass

    def init_GUI(self):
        button1 = QPushButton(self)
        button1.setText("Train")
        button1.move(650, 300)
        button1.clicked.connect(self.neural_network.train_)
        pass

    def init_weight_scene(self):
        self.weights_scene = WeightScene(self.neural_network)
        for row in range(tf.shape(self.neural_network.weights[3])[0]):
            #print(tf.shape(self.neural_network.weights[3])[0])
            for column in range(tf.shape(self.neural_network.weights[3])[1]):
                pass
                qcolor = QColor(255, 0, 0)
                rect = QGraphicsRectItem(row * self.weight_size, column * self.weight_size, self.weight_size, self.weight_size)
                rect.setBrush(QBrush(qcolor))
                self.weights_scene.addItem(rect)


    def draw_weights(self):
        weights = self.neural_network.weights[1][0].numpy()
        #print(weights[1])
        group = QGraphicsItemGroup()
        i = 0
        items = sorted(
            self.weights_scene.items(),
            key=lambda item: (item.rect().y(), item.rect().x())  # Sort by (row, column)
        )
        for idx, item in items:
            pass
            weight = (weights[i] * -1.0 + 1.0) / 2.0
            qcolor = PyQt5.QtGui.QColor()
            qcolor.setRgb(int(256.0 * weight), int(256.0 * weight), int(256.0 * weight))
            item.setBrush(qcolor)
            i += 1

                #rect.setBrush(QBrush(qcolor))
                #group.addToGroup(rect)
        #self.scene.addItem(group)



class TrainingThread(QThread):

    def __init__(self, neural_network):
        super().__init__()
        self.neural_network = neural_network



    def run(self):
        import time
        self.neural_network.train("")
import PyQt5
from PyQt5.QtWidgets import QGraphicsScene


class WeightScene(QGraphicsScene):

    def __init__(self, neural_network):
        super().__init__()
        self.neural_network = neural_network

    def drawBackground(self, painter, rect):


        weights = self.neural_network.weights[3].numpy()
        items = sorted(
            self.items(),
            key=lambda item: (item.rect().y(), item.rect().x())  # Sort by (row, column)
        )
        i = 0
        for item in items:
            pass
            weight = (weights[int(i / 20)][i % 20] * -1.0 + 1.0) / 2.0
            qcolor = PyQt5.QtGui.QColor()
            qcolor.setRgb(int(256.0 * weight), int(256.0 * weight), int(256.0 * weight))
            item.setBrush(qcolor)
            i += 1



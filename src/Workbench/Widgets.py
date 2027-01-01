"""Common plot and numeric controls."""

from io import BytesIO

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel,
    QPushButton, QScrollArea, QVBoxLayout, QWidget,
)


def Number(value, lower, upper, decimals=3, step=1):
    box = QDoubleSpinBox()
    box.setDecimals(decimals)
    box.setRange(lower, upper)
    box.setValue(value)
    box.setSingleStep(step)
    box.setKeyboardTracking(False)
    box.setAlignment(Qt.AlignRight)
    return box


def Choice(items):
    box = QComboBox()
    box.addItems(items)
    return box


def Button(text, action):
    button = QPushButton(text)
    button.clicked.connect(action)
    return button


class FigurePanel(QWidget):
    """The canvas holds the last computed plot, including its setting labels."""

    def __init__(self):
        super().__init__()
        self.figure = Figure(dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.canvas)
        self.scroll.setFrameShape(QScrollArea.NoFrame)
        self.tools = QHBoxLayout()
        self.tools.setSpacing(5)
        footer = QHBoxLayout()
        self.message = QLabel()
        self.message.setWordWrap(True)
        footer.addWidget(self.message, 1)
        footer.addWidget(Button("Copy", self.Copy))
        footer.addWidget(Button("Save image…", self.Save))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 6)
        layout.addLayout(self.tools)
        layout.addWidget(self.scroll, 1)
        layout.addLayout(footer)

    def Save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save figure", self.filename + ".png",
            "PNG image (*.png);;SVG drawing (*.svg);;PDF document (*.pdf)")
        if path:
            self.SaveFigure(path)

    def SaveFigure(self, path):
        self.figure.savefig(path, dpi=300, bbox_inches="tight", pad_inches=.18)

    def Copy(self):
        image = BytesIO()
        self.figure.savefig(image, format="png", dpi=180, bbox_inches="tight", pad_inches=.18)
        QApplication.clipboard().setImage(QImage.fromData(image.getvalue()))

"""Dockable lens study workspace."""

from PyQt5.QtCore import QSettings, Qt
from PyQt5.QtWidgets import (
    QDockWidget, QFileDialog, QMainWindow, QScrollArea,
)

from .Panels import AnalysisPanel, SpotPanel
from .Settings import LENSES, LensSettings, LoadLens


STYLE = """
QMainWindow { background: #e4ecf1; }
QDockWidget { background: white; color: white; font-weight: 600; }
QDockWidget::title { background: #23465d; color: white; padding: 6px 9px; }
QMainWindow::separator { width: 5px; height: 5px; background: #d7e3ea; }
QMainWindow::separator:hover { background: #508ba0; }
QLabel { color: #314f61; }
QLabel#info { background: #e6f4f2; color: #145753; padding: 9px; border-radius: 4px; }
QPushButton, QToolButton, QComboBox, QDoubleSpinBox, QSpinBox {
    padding: 4px; border: 1px solid #c1d0da; border-radius: 4px;
    background: white; color: #18384d; min-height: 18px;
}
QToolButton { padding-right: 14px; }
QPushButton:hover, QToolButton:hover, QComboBox:hover { background: #e8f4f6; }
QPushButton:checked, QPushButton#primary { background: #00796f; color: white; border-color: #00796f; }
QPushButton#primary { padding: 4px 10px; }
QPushButton#primary:hover { background: #08675f; }
QPushButton:disabled, QToolButton:disabled, QComboBox:disabled, QDoubleSpinBox:disabled {
    color: #8998a1; background: #eff3f5;
}
QHeaderView::section { color: #34516a; background: #e8eff4; padding: 4px; border: none; }
QTableWidget { border: 1px solid #d5e0e6; }
QTableWidget QDoubleSpinBox { border: 1px solid #edf2f5; }
QDoubleSpinBox:focus, QTableWidget QDoubleSpinBox:focus { border: 1px solid #00796f; }
QStatusBar { background: #e4ecf1; color: #365367; }
"""


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ISS  /  Lens Workbench")
        self.setStyleSheet(STYLE)
        screen = self.screen().availableGeometry()
        self.resize(min(1480, screen.width() - 24), min(920, screen.height() - 65))
        self.setDockNestingEnabled(True)
        self.settings = LensSettings()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.settings)
        scroll.setMinimumWidth(222)
        scroll.setFrameShape(QScrollArea.NoFrame)
        self.analysis = AnalysisPanel(self.settings)
        self.spots = SpotPanel(self.settings)
        self.controlsDock = self.Dock("Lens settings", scroll)
        self.analysisDock = self.Dock("Layout & aberrations", self.analysis)
        self.spotsDock = self.Dock("Through focus", self.spots)
        self.settings.files.setCurrentText("Helios-44")
        _, lens, configurations = LoadLens(self.settings.files.currentData(), None)
        self.settings.SetLens(lens, configurations)
        self.spots.Calculate(background=False)
        self.DefaultLayout()
        self.preferences = QSettings("ISS", "LensWorkbench")
        if self.preferences.contains("workspace"):
            self.restoreGeometry(self.preferences.value("geometry"))
            self.restoreState(self.preferences.value("workspace"))

        bar = self.menuBar()
        file = bar.addMenu("&File")
        file.addAction("Open lens…", self.Open, "Ctrl+O")
        file.addAction("Save analysis image…", self.analysis.Save)
        file.addAction("Save spot image…", self.spots.Save)
        file.addSeparator()
        file.addAction("Exit", self.close, "Ctrl+Q")
        edit = bar.addMenu("&Edit")
        edit.addAction("Copy analysis image", self.analysis.Copy)
        edit.addAction("Copy spot image", self.spots.Copy)
        edit.addAction("Reset fields", self.settings.ResetFields)
        analysis = bar.addMenu("&Analysis")
        analysis.addAction("Switch 2D / 3D", self.analysis.threeD.click, "Ctrl+3")
        analysis.addAction("Through-focus columns…", self.spots.EditDistances)
        analysis.addAction("Update spots", self.spots.updateButton.click, "F5")
        window = bar.addMenu("&Window")
        for dock in (self.controlsDock, self.analysisDock, self.spotsDock):
            window.addAction(dock.toggleViewAction())
        window.addSeparator()
        window.addAction("Reset layout", self.DefaultLayout)
        self.statusBar().showMessage("Object sets the aberration conjugate. Spot focus sets the ray source.    F5   Update spots")

    def Dock(self, title, content):
        dock = QDockWidget(title, self)
        dock.setObjectName(title)
        dock.setWidget(content)
        return dock

    def DefaultLayout(self):
        for dock in (self.controlsDock, self.analysisDock, self.spotsDock):
            dock.setFloating(False)
            self.addDockWidget(Qt.LeftDockWidgetArea, dock)
            dock.show()
        self.splitDockWidget(self.controlsDock, self.analysisDock, Qt.Horizontal)
        self.splitDockWidget(self.analysisDock, self.spotsDock, Qt.Horizontal)
        if self.width() < 1160:
            self.tabifyDockWidget(self.analysisDock, self.spotsDock)
            self.analysisDock.raise_()
        self.resizeDocks([self.controlsDock, self.analysisDock, self.spotsDock],
                         [238, 625, 550], Qt.Horizontal)

    def Open(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open lens", str(LENSES), "Zemax lens (*.zmx)")
        if path:
            self.settings.Open(path)

    def closeEvent(self, event):
        self.preferences.setValue("geometry", self.saveGeometry())
        self.preferences.setValue("workspace", self.saveState())
        super().closeEvent(event)

"""Dockable lens study workspace."""

from PyQt5.QtCore import QSettings, Qt
from PyQt5.QtGui import QFontDatabase, QFontMetricsF, QTextCursor, QTextOption
from PyQt5.QtWidgets import (
    QDockWidget, QFileDialog, QLabel, QMainWindow, QScrollArea, QTextEdit,
    QVBoxLayout, QWidget,
)

from .Aperture import AperturePanel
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
        self.aperture = AperturePanel(self.settings)
        self.spots = SpotPanel(self.settings, self.aperture)
        self.comparison = None
        self.controlsDock = self.Dock("Lens settings", scroll)
        self.apertureDock = self.Dock("Aperture", self.aperture)
        self.analysisDock = self.Dock("Layout & aberrations", self.analysis)
        self.spotsDock = self.Dock("Through focus", self.spots)
        self.docks = (self.controlsDock, self.apertureDock, self.analysisDock, self.spotsDock)
        self.reports = {}
        self.settings.files.setCurrentText("Helios-44")
        _, lens, configurations = LoadLens(self.settings.files.currentData(), None)
        self.settings.SetLens(lens, configurations)
        self.spots.Calculate(background=False)
        self.DefaultLayout()
        self.preferences = QSettings("ISS", "LensWorkbench")
        if self.preferences.contains("workspace"):
            self.restoreGeometry(self.preferences.value("geometry"))
            workspace = self.preferences.value("workspace")
            if not self.restoreState(workspace, 1):
                # The original three-panel layout predates the aperture dock.
                self.restoreState(workspace)
                self.tabifyDockWidget(self.controlsDock, self.apertureDock)
                self.controlsDock.raise_()

        bar = self.menuBar()
        file = bar.addMenu("&File")
        file.addAction("Open lens…", self.Open, "Ctrl+O")
        file.addAction("Save analysis image…", self.analysis.Save)
        file.addAction("Save aperture image…", self.aperture.Save)
        file.addAction("Save spot image…", self.spots.Save)
        file.addSeparator()
        file.addAction("Exit", self.close, "Ctrl+Q")
        edit = bar.addMenu("&Edit")
        edit.addAction("Copy analysis image", self.analysis.Copy)
        edit.addAction("Copy aperture image", self.aperture.Copy)
        edit.addAction("Copy spot image", self.spots.Copy)
        edit.addAction("Reset fields", self.settings.ResetFields)
        analysis = bar.addMenu("&Analysis")
        analysis.addAction("Prescription data", lambda: self.ShowReport("Prescription data", self.settings.lens.GetInfo()))
        analysis.addAction("Surface data", lambda: self.ShowReport("Surface data", self.settings.lens.SurfaceReport()))
        analysis.addSeparator()
        analysis.addAction("Aperture and blades…", self.ShowAperture, "Ctrl+D")
        analysis.addAction("Switch 2D / 3D", self.analysis.threeD.click, "Ctrl+3")
        analysis.addAction("Through-focus columns…", self.spots.EditDistances)
        analysis.addAction("Update spots", self.spots.updateButton.click, "F5")
        analysis.addAction("Spot comparison", self.ShowComparison, "F6")
        window = bar.addMenu("&Window")
        for dock in self.docks:
            window.addAction(dock.toggleViewAction())
        window.addSeparator()
        window.addAction("Reset layout", self.DefaultLayout)
        self.statusBar().showMessage("Object sets the aberration conjugate. Spot focus sets the detector and column reference.    F5   Update spots")

    def Dock(self, title, content):
        dock = QDockWidget(title, self)
        dock.setObjectName(title)
        dock.setWidget(content)
        return dock

    def ShowAperture(self):
        self.apertureDock.show()
        self.apertureDock.raise_()

    def ShowComparison(self):
        if self.comparison is None:
            self.comparison = SpotPanel(self.settings, self.aperture, self.spots)
            self.comparisonDock = self.Dock("Spot comparison", self.comparison)
            if not self.restoreDockWidget(self.comparisonDock):
                self.tabifyDockWidget(self.spotsDock, self.comparisonDock)
        self.comparisonDock.show()
        self.comparisonDock.raise_()
        if not self.comparison.running:
            self.comparison.Calculate()

    def ShowReport(self, title, text):
        if title not in self.reports:
            panel = QWidget()
            layout = QVBoxLayout(panel)
            heading = QLabel()
            heading.setObjectName("info")
            output = QTextEdit()
            output.setReadOnly(True)
            output.setLineWrapMode(QTextEdit.NoWrap)
            font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
            font.setPointSize(10)
            output.setFont(font)
            layout.addWidget(heading)
            layout.addWidget(output)
            dock = self.Dock(title, panel)
            if not self.restoreDockWidget(dock):
                self.tabifyDockWidget(self.analysisDock, dock)
            self.reports[title] = dock, heading, output
        dock, heading, output = self.reports[title]
        heading.setText(self.settings.name)
        output.setPlainText(text)
        width = QFontMetricsF(output.font()).horizontalAdvance("0")

        def TabStops(cursor, columns):
            options = QTextOption()
            options.setTabArray([column * width for column in columns])
            block = cursor.blockFormat()
            block.setTabPositions(options.tabs())
            cursor.setBlockFormat(block)

        cursor = output.textCursor()
        cursor.select(QTextCursor.Document)
        if title == "Surface data":
            TabStops(cursor, (8, 22, 25, 39, 52, 55))
            # STOP has one tab before thickness and four before the material.
            TabStops(output.document().find("STOP"), (8, 25, 39, 44, 52, 55))
        else:
            TabStops(cursor, (40,))
        dock.show()
        dock.raise_()
        output.setFocus()

    def DefaultLayout(self):
        for dock in self.docks:
            dock.setFloating(False)
            self.addDockWidget(Qt.LeftDockWidgetArea, dock)
            dock.show()
        self.splitDockWidget(self.controlsDock, self.analysisDock, Qt.Horizontal)
        self.splitDockWidget(self.analysisDock, self.spotsDock, Qt.Horizontal)
        self.tabifyDockWidget(self.controlsDock, self.apertureDock)
        self.controlsDock.raise_()
        if self.width() < 1160:
            self.tabifyDockWidget(self.analysisDock, self.spotsDock)
            self.analysisDock.raise_()
        for dock, _, _ in self.reports.values():
            dock.hide()
            dock.setFloating(False)
            self.tabifyDockWidget(self.analysisDock, dock)
        if self.comparison is not None:
            self.comparisonDock.hide()
            self.comparisonDock.setFloating(False)
            self.tabifyDockWidget(self.spotsDock, self.comparisonDock)
        self.resizeDocks([self.controlsDock, self.analysisDock, self.spotsDock],
                         [238, 625, 550], Qt.Horizontal)

    def Open(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open lens", str(LENSES), "Zemax lens (*.zmx)")
        if path:
            self.settings.Open(path)

    def closeEvent(self, event):
        self.preferences.setValue("geometry", self.saveGeometry())
        self.preferences.setValue("workspace", self.saveState(1))
        super().closeEvent(event)

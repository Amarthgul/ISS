"""The diaphragm preview and the imaging lens used by the spot panel."""

from copy import deepcopy
from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QFormLayout, QHBoxLayout, QLabel, QSpinBox

from Util.Globals import ROOT_PATH
from . import Plots
from .Optics import FitDiaphragm
from .Widgets import Button, Choice, FigurePanel, Number


class AperturePanel(FigurePanel):
    changed = pyqtSignal()
    fitted = pyqtSignal(object)

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.physical = QLabel()
        self.physical.setObjectName("info")
        self.nominal = Number(2, .01, 256, 3, .1)
        self.current = Number(2, .01, 256, 3, .1)
        self.nominal.setPrefix("f/")
        self.current.setPrefix("f/")
        self.nominal.setToolTip("The widest circular opening for this lens. Blades engage above this f-number.")
        self.profile = Choice(["Circular"])
        for path in sorted((ROOT_PATH / "resources").glob("diaphragm*.svg")):
            self.profile.addItem(path.name, str(path))
        self.profile.setCurrentText("diaphragmL.svg")
        self.blades = QSpinBox()
        self.blades.setRange(6, 20)
        self.blades.setValue(8)
        self.blades.setKeyboardTracking(False)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.addRow(self.physical)
        form.addRow("Nominal max", self.nominal)
        form.addRow("Working", self.current)
        actions = QHBoxLayout()
        actions.addWidget(Button("Reset max", lambda: self.nominal.setValue(self.nominal.minimum())))
        actions.addWidget(Button("Wide open", lambda: self.current.setValue(self.current.minimum())))
        form.addRow(actions)
        form.addRow("Profile", self.profile)
        form.addRow("Blades", self.blades)
        self.tools.addLayout(form)
        self.canvas.setMinimumSize(198, 250)
        self.nominal.valueChanged.connect(self.SetNominal)
        self.current.valueChanged.connect(settings.aperture.setValue)
        self.profile.currentIndexChanged.connect(self.ProfileChanged)
        self.blades.valueChanged.connect(self.Refresh)
        settings.prescriptionChanged.connect(self.SetLens)
        settings.apertureChanged.connect(self.Refresh)
        self.fitted.connect(self.Finish, Qt.QueuedConnection)

    def SetLens(self):
        state = self.settings
        self.physical.setText(f"<b>{state.files.currentText()}</b><br>Physical max &nbsp; f/{state.physical:.3f}")
        self.physical.setWordWrap(True)
        self.nominal.blockSignals(True)
        self.nominal.setMinimum(state.physical)
        self.nominal.setValue(state.physical)
        self.nominal.blockSignals(False)
        self.Refresh()

    def SetNominal(self, value):
        self.settings.SetNominal(self.settings.physical if value == self.nominal.minimum() else value)

    def ProfileChanged(self):
        self.blades.setEnabled(self.profile.currentIndex() != 0)
        # Five of the long blades leave gaps before the opening can close.
        self.blades.blockSignals(True)
        self.blades.setMinimum(6 if self.profile.currentText() == "diaphragmL.svg" else 5)
        self.blades.blockSignals(False)
        self.Refresh()

    def Refresh(self):
        state = self.settings
        self.current.blockSignals(True)
        self.current.setMinimum(state.aperture.minimum())
        self.current.setValue(state.aperture.value())
        self.current.blockSignals(False)
        self.lens = deepcopy(state.lens)
        self.task = None
        profile = self.profile.currentData()
        opened = self.current.value() == self.nominal.value()
        self.label = "Wide open" if opened else "Circular"
        if profile and not opened:
            self.label = f"{Path(profile).stem} × {self.blades.value()}"
            self.message.setText("Fitting…")
            # The same worker runs the trace after this fit, even if F5 is
            # pressed immediately. A subsequent edit gets its own snapshot.
            self.task = state.worker.submit(FitDiaphragm, self.lens, profile, self.blades.value())
            self.task.add_done_callback(self.fitted.emit)
        else:
            self.Draw()
        self.changed.emit()

    def Finish(self, task):
        if task is self.task:
            task.result()
            self.Draw()

    def Draw(self):
        self.figure.clear()
        Plots.Aperture(self.figure, self.lens, self.label)
        self.canvas.draw_idle()
        self.filename = (f"{self.settings.files.currentText()}_f{self.current.value():g}_"
                         f"max{self.nominal.value():g}_{self.label}")
        self.message.setText("F5 · Spots")

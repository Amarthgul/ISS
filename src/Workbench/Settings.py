"""Lens controls and editable object-space coordinates."""

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import traceback

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractSpinBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout,
    QHeaderView, QLabel, QMessageBox, QSpinBox, QTableWidget, QVBoxLayout, QWidget,
)

from Surfaces.Surface import CurvatureType
from Util.Globals import MIRROR, ROOT_PATH
from ZmxReader import LensFromZmx
from .Optics import DefaultDistances, DefaultFields, ReferenceField
from .Widgets import Button, Number


LENSES = ROOT_PATH / "resources" / "Zmx"


def LoadLens(path, configuration):
    reader = LensFromZmx(path)
    if (any(s.material.name == MIRROR for s in reader.lens.surfaces)
            or any(row["TYPE"][0] not in ("STANDARD", "EVENASPH") for row in reader._SurfDict)):
        return "This analysis uses centered refracting STANDARD and EVENASPH surfaces.", None, ()
    lens = reader.GetLens(configuration=configuration)
    if lens.focalLength <= 0:
        return f"ISS calculated a non-positive working focal length ({float(lens.focalLength):.3f} mm).", None, ()
    return "", lens, sorted(reader._thicknessByConfiguration)


def Table(labels):
    table = QTableWidget(0, len(labels))
    table.setHorizontalHeaderLabels(labels)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    table.verticalHeader().setDefaultSectionSize(30)
    table.setShowGrid(False)
    return table


class DistanceEditor(QDialog):
    """Edit absolute detector conjugates in metres."""

    def __init__(self, parent, focus, distances):
        super().__init__(parent)
        self.setWindowTitle("Through-focus columns")
        self.focus = focus
        self.table = Table(["Object distance (m)"])
        self.count = QSpinBox()
        self.count.setRange(1, 99)
        self.count.setValue(len(distances))
        self.count.setKeyboardTracking(False)
        self.count.valueChanged.connect(self.Reset)
        self.Load(distances)
        row = QHBoxLayout()
        row.addWidget(QLabel("Columns"))
        row.addWidget(self.count)
        row.addStretch()
        row.addWidget(Button("Reset to 5 m steps", self.Reset))
        note = QLabel("Negative distances use virtual objects. Zero leaves a column blank. "
                      "Keep the middle distance equal to focus to link it to the focus control.")
        note.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(row)
        layout.addWidget(self.table)
        layout.addWidget(note)
        layout.addWidget(buttons)
        self.resize(340, 365)

    def Load(self, distances):
        self.table.setRowCount(len(distances))
        for i, d in enumerate(distances):
            self.table.setCellWidget(i, 0, Number(d, -1e6, 1e6))

    def Reset(self):
        self.Load(DefaultDistances(self.focus, self.count.value()))

    def Distances(self):
        return [self.table.cellWidget(i, 0).value() for i in range(self.table.rowCount())]


class LensSettings(QWidget):
    prescriptionChanged = pyqtSignal()
    apertureChanged = pyqtSignal()
    fieldsChanged = pyqtSignal()
    loaded = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.files = QComboBox()
        self.files.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        for path in sorted(LENSES.glob("*.zmx")):
            self.files.addItem(path.stem, str(path))
        self.config = QComboBox()
        self.info = QLabel()
        self.info.setObjectName("info")
        self.aperture = Number(2, .01, 256, 3, .1)
        self.aperture.setPrefix("f/")
        self.object = Number(0, 0, 1e6)
        self.object.setSpecialValueText("Infinity")
        self.object.setToolTip("Aberration conjugate in metres. Set to 0 for infinity.")
        self.focus = Number(15, .001, 1e6)
        self.focus.setToolTip("Source distance for spot rays and the central detector, in metres.")
        self.fields = Table(["X (°)", "Y (°)"])
        self.fields.setMinimumHeight(130)
        self.reference = QLabel()
        self.remove = Button("−", self.RemoveField)
        self.remove.setToolTip("Remove the selected field")
        add = Button("+", self.AddField)
        add.setToolTip("Append a field")
        buttons = QHBoxLayout()
        buttons.addWidget(QLabel("Fields"))
        buttons.addStretch()
        buttons.addWidget(self.remove)
        buttons.addWidget(add)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.addRow("Configuration", self.config)
        form.addRow("Aperture", self.aperture)
        form.addRow("Object (m)", self.object)
        form.addRow("Spot focus (m)", self.focus)
        layout = QVBoxLayout(self)
        layout.addWidget(self.files)
        layout.addWidget(self.info)
        layout.addLayout(form)
        layout.addLayout(buttons)
        layout.addWidget(self.fields, 1)
        layout.addWidget(self.reference)
        layout.addWidget(Button("Reset 5 fields · 36 × 24 mm", self.ResetFields))
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.loaded.connect(self.FinishLoad, Qt.QueuedConnection)
        self.files.activated.connect(self.SelectFile)
        self.config.activated.connect(self.SelectConfig)
        self.aperture.valueChanged.connect(self.ApplyAperture)

    @property
    def name(self):
        return self.files.currentText() + "  ·  " + self.config.currentText()

    @property
    def objectDistance(self):
        return self.object.value() or math.inf

    @property
    def angles(self):
        return [(self.fields.cellWidget(i, 0).value(), self.fields.cellWidget(i, 1).value())
                for i in range(self.fields.rowCount())]

    def Open(self, path):
        index = self.files.findData(str(path))
        if index < 0:
            self.files.addItem(Path(path).stem, str(path))
            index = self.files.count() - 1
        self.files.setCurrentIndex(index)
        self.SelectFile()

    def SelectFile(self):
        self.config.setCurrentIndex(0)
        self.SelectConfig()

    def SelectConfig(self):
        self.window().setEnabled(False)
        self.window().setCursor(Qt.WaitCursor)
        task = self.worker.submit(LoadLens, self.files.currentData(), self.config.currentData())
        task.add_done_callback(self.loaded.emit)

    def FinishLoad(self, task):
        self.window().unsetCursor()
        self.window().setEnabled(True)
        error = task.exception()
        if error is not None:
            message = "".join(traceback.format_exception(error))
        else:
            message, lens, configurations = task.result()
        if message:
            self.files.setCurrentIndex(self.currentIndex)
            self.config.setCurrentIndex(self.configIndex)
            QMessageBox.warning(self, "Could not load prescription", message)
            return
        self.SetLens(lens, configurations)

    def SetLens(self, lens, configurations):
        self.currentIndex = self.files.currentIndex()
        self.configIndex = max(0, self.config.currentIndex())
        self.config.clear()
        self.config.addItem("File default", None)
        for index in configurations:
            self.config.addItem(f"Config {index}", index)
        self.config.setCurrentIndex(self.configIndex)
        self.lens = lens
        self.spherical = all(s.cType == CurvatureType.Standard for s in lens.surfaces)
        fl = float(lens.focalLength)
        limit = fl / float(lens.entrancePupil.GetMaxPupilSize())
        self.info.setText(f"<b>{fl:.2f} mm</b>  ·  f/{limit:.2f}<br>"
                          f"{len(lens.lenses)} elements  ·  {len(lens.groups)} groups<br>"
                          f"Axial length  {float(lens.totalAxialLength):.2f} mm")
        self.aperture.blockSignals(True)
        self.aperture.setMinimum(math.ceil(limit * 1000) / 1000)
        self.aperture.setValue(self.aperture.minimum())
        self.aperture.blockSignals(False)
        lens.SetAperture(self.aperture.value(), useDiaphragm=False)
        self.LoadFields()
        self.prescriptionChanged.emit()

    def ApplyAperture(self):
        self.lens.SetAperture(self.aperture.value(), useDiaphragm=False)
        self.apertureChanged.emit()

    def LoadFields(self):
        self.fields.setRowCount(0)
        for x, y in DefaultFields(self.lens):
            self.AppendField(x, y)
        self.ShowReference()

    def ResetFields(self):
        self.LoadFields()
        self.fieldsChanged.emit()

    def AppendField(self, x, y):
        i = self.fields.rowCount()
        self.fields.insertRow(i)
        for j, value in enumerate((x, y)):
            box = Number(value, -89.999, 89.999, 5)
            box.setButtonSymbols(QAbstractSpinBox.NoButtons)
            box.valueChanged.connect(self.FieldEdited)
            self.fields.setCellWidget(i, j, box)
        self.fields.setCurrentCell(i, 0)

    def AddField(self):
        self.AppendField(0, 0)
        self.FieldEdited()

    def RemoveField(self):
        self.fields.removeRow(self.fields.currentRow())
        self.FieldEdited()

    def ShowReference(self):
        self.remove.setEnabled(self.fields.rowCount() > 1)
        self.reference.setText(f"Reference field   {ReferenceField(self.angles):.4f}°")

    def FieldEdited(self):
        self.ShowReference()
        self.fieldsChanged.emit()

"""Independently dockable optical analysis and manual through-focus views."""

from copy import deepcopy
import math

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QGridLayout, QLabel, QMenu, QPushButton, QSpinBox, QToolButton

from Util.Analysis import SurfaceData as SD
from . import Plots
from .Optics import Aberrations, DefaultDistances, Detector, ProjectSpots, ReferenceField, TraceSpots
from .Settings import DistanceEditor
from .Widgets import Button, Choice, FigurePanel, Number


def MenuButton(text):
    button = QToolButton()
    button.setText(text)
    button.setPopupMode(QToolButton.InstantPopup)
    button.setMenu(QMenu(button))
    return button


def Toggle(menu, text, checked, action):
    item = menu.addAction(text)
    item.setCheckable(True)
    item.setChecked(checked)
    item.triggered.connect(action)
    return item


class AnalysisPanel(FigurePanel):
    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.power = Choice(["Group power", "Surface power"])
        self.mode = Choice(["Cumulative", "Surface", "Group", "Wavefront"])
        self.mode.setToolTip("Seidel sums, individual surfaces, groups or cumulative optical-path W")
        self.tracks = MenuButton("Tracks")
        self.keys = {}
        menu = self.tracks.menu()
        for track in SD._WavefrontTracks:
            key = track.name
            degree = int(key[1]) + int(key[2])
            if key in ("W040", "W060", "W080"):
                menu.addSection(f"Degree {degree}")
            self.keys[key] = Toggle(menu, key, degree == 4, self.Draw)
        self.overlays = MenuButton("Layout")
        menu = self.overlays.menu()
        self.pupils = Toggle(menu, "Pupils", True, self.Draw)
        self.planes = Toggle(menu, "Principal planes", False, self.Draw)
        self.marginal = Toggle(menu, "Marginal ray", True, self.Draw)
        self.threeD = QPushButton("3D")
        self.threeD.setCheckable(True)
        for widget in (self.power, self.mode, self.tracks, self.overlays, self.threeD):
            self.tools.addWidget(widget)
        self.tools.addStretch()
        self.power.activated.connect(self.Draw)
        self.mode.activated.connect(self.Draw)
        self.threeD.clicked.connect(self.Draw)
        self.canvas.mpl_connect("motion_notify_event", self.Hover)
        self.canvas.mpl_connect("figure_leave_event", self.ClearHover)
        self.canvas.mpl_connect("resize_event", self.Resize)
        settings.prescriptionChanged.connect(self.PrescriptionChanged)
        settings.fieldsChanged.connect(self.Draw)
        settings.apertureChanged.connect(self.Draw)
        settings.object.valueChanged.connect(self.Draw)

    def PrescriptionChanged(self):
        self.mode.model().item(3).setEnabled(self.settings.spherical)
        if not self.settings.spherical and self.mode.currentIndex() == 3:
            self.mode.setCurrentIndex(0)
        self.Draw()

    def Draw(self):
        state = self.settings
        lens = state.lens
        figure = self.figure
        figure.clear()
        self.selected = None
        self.bands = []
        self.filename = f"{state.files.currentText()}_{state.config.currentText()}_f{state.aperture.value():g}"
        title = f"{state.name}  ·  f/{state.aperture.value():g}"
        spatial = self.threeD.isChecked()
        for control in (self.power, self.mode, self.tracks, self.planes, self.marginal):
            control.setEnabled(not spatial)
        if spatial:
            self.canvas.setMinimumSize(420, 400)
            self.filename += "_3D"
            Plots.Heading(figure, title, "3D layout   /   axial coordinate Z")
            Plots.Lens3D(figure, lens, self.pupils.isChecked())
            self.message.setText("Drag to rotate. Right-drag to zoom.")
            self.canvas.draw_idle()
            return

        mode = self.mode.currentText()
        keys = []
        order = 0
        for key, action in self.keys.items():
            degree = int(key[1]) + int(key[2])
            enabled = degree == 4 or mode == "Wavefront"
            action.setEnabled(enabled)
            if enabled and action.isChecked():
                keys.append(key)
                if mode == "Wavefront":
                    order = max(order, degree - 1)

        self.filename += "_" + mode
        fields = state.angles
        seidel, higher = Aberrations(lens, fields, state.objectDistance, order)
        self.data = list(Plots.Tracks(lens, seidel, higher, self.power.currentIndex() == 0,
                                      mode, keys))
        self.canvas.setMinimumSize(475, 205 + 55 * len(self.data))
        kind = "Cumulative optical-path W" if higher else f"Seidel · {mode.lower()}"
        distance = f"{state.objectDistance:g} m" if state.object.value() else "∞"
        caption = (f"{kind}   /   {ReferenceField(fields):.3f}°   /   "
                   f"object {distance}   /   d 587.56 nm")
        Plots.Heading(figure, title, caption)
        self.vertices, self.ends = Plots.Prescription(
            figure, lens, self.data, self.pupils.isChecked(),
            self.planes.isChecked(), self.marginal.isChecked())
        self.Resize()
        for ax in figure.axes:
            band = ax.axvspan(0, 0, color="#f0ac34", alpha=.28, zorder=6, visible=False)
            self.bands.append(band)
        self.hint = "Hover over a track for its value and surface."
        if not state.spherical:
            self.hint += " Higher orders require spherical surfaces."
        self.message.setText(self.hint)
        self.canvas.draw_idle()

    def Resize(self, event=None):
        if not self.threeD.isChecked():
            height = self.figure.get_figheight()
            self.figure.subplots_adjust(top=1 - .62 / height, bottom=.53 / height)

    def ClearHover(self, event):
        if self.selected is not None:
            self.selected = None
            for band in self.bands:
                band.set_visible(False)
            self.message.setText(self.hint)
            self.canvas.draw_idle()

    def Hover(self, event):
        if not self.bands or event.inaxes is None:
            self.ClearHover(event)
            return
        index = self.figure.axes.index(event.inaxes)
        if index:
            label, unit, ranges, values, _ = self.data[index - 1]
        else:
            ranges = [(i, i) for i in range(len(self.vertices))]
        for i, (a, b) in enumerate(ranges):
            start = self.vertices[a]
            end = self.ends[b] if a == b else self.vertices[b]
            if start <= event.xdata < end:
                if self.selected == (index, i):
                    return
                self.selected = index, i
                for band in self.bands:
                    band.set_x(start)
                    band.set_width(end - start)
                    band.set_visible(True)
                text = f"S{a+1}" if a == b else f"G{i+1} · S{a+1}–{b+1}"
                if index:
                    text += f"    {label}   {values[i]:+.6g} {unit}"
                else:
                    text += f"    Z = {start:.4f} mm"
                self.message.setText(text)
                self.canvas.draw_idle()
                return
        self.ClearHover(event)


class SpotPanel(FigurePanel):
    finished = pyqtSignal(object)

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.distances = DefaultDistances(settings.focus.value())
        self.automatic = True
        self.linkCentre = True
        self.updateButton = Button("Update spots", lambda: self.Calculate())
        self.updateButton.setObjectName("primary")
        self.columns = Button("5 columns…", self.EditDistances)
        self.tools.addWidget(self.updateButton)
        self.tools.addWidget(self.columns)
        self.tools.addStretch()
        self.samples = Choice([])
        for power in range(11, 18):
            self.samples.addItem(f"{2 ** power:,}", 2 ** power)
        self.samples.setCurrentIndex(3)
        self.samples.setToolTip("Incident spectral rays per field, shared across detector planes")
        self.tools.addWidget(QLabel("Rays / field"))
        self.tools.addWidget(self.samples)
        self.offset = Number(0, -10000, 10000, 2, 1)
        self.offset.setToolTip("Axial shift of all detectors. Positive moves away from the lens.")
        self.pixels = QSpinBox()
        self.pixels.setRange(16, 1024)
        self.pixels.setSingleStep(32)
        self.pixels.setValue(160)
        self.pixels.setKeyboardTracking(False)
        self.pixels.setToolTip("Pixel count along each side of one square detector")
        self.region = Number(0, 0, 100000, 2, 25)
        self.region.setSpecialValueText("Auto")
        self.region.setToolTip("Full width around each centroid. Set to zero to fit the grid automatically.")
        self.exposure = Number(0, -16, 16, 2, .5)
        self.exposure.setToolTip("Each additional stop doubles the light before display compression.")
        controls = QGridLayout()
        controls.setVerticalSpacing(2)
        for column, (label, box) in enumerate((
                ("Offset (µm)", self.offset), ("Pixels / side", self.pixels),
                ("Region (µm)", self.region), ("Exposure (EV)", self.exposure))):
            controls.addWidget(QLabel(label), 0, column)
            controls.addWidget(box, 1, column)
            controls.setColumnStretch(column, 1)
            box.valueChanged.connect(self.AdjustDetector)
        self.layout().insertLayout(1, controls)
        self.running = False
        self.samples.currentIndexChanged.connect(self.MarkStale)
        self.finished.connect(self.Finish, Qt.QueuedConnection)
        settings.focus.valueChanged.connect(self.FocusChanged)
        settings.prescriptionChanged.connect(self.MarkStale)
        settings.fieldsChanged.connect(self.MarkStale)
        settings.apertureChanged.connect(self.MarkStale)
        self.canvas.mpl_connect("resize_event", self.Resize)
        self.canvas.mpl_connect("motion_notify_event", self.Hover)
        self.canvas.mpl_connect("figure_leave_event", self.Hover)

    def Resize(self, event=None):
        height = self.figure.get_figheight()
        self.figure.axes[0].set_position([.04, .035, .92, .965 - .77 / height])

    def FocusChanged(self, focus):
        n = len(self.distances)
        if self.automatic:
            self.distances = DefaultDistances(focus, n)
        elif self.linkCentre:
            self.distances[n // 2] = focus
        self.MarkStale()

    def EditDistances(self):
        focus = self.settings.focus.value()
        editor = DistanceEditor(self, focus, self.distances)
        if editor.exec():
            self.distances = editor.Distances()
            n = len(self.distances)
            self.automatic = self.distances == [round(d, 3) for d in DefaultDistances(focus, n)]
            self.linkCentre = self.distances[n // 2] == focus
            self.columns.setText(f"{n} columns…")
            self.MarkStale()
        editor.deleteLater()

    def MarkStale(self):
        self.stale = True
        self.Status()

    def Status(self):
        if self.stale:
            self.message.setStyleSheet("color: #ac511d; font-weight: bold")
            self.hint = "Settings changed · showing previous spots"
        else:
            self.message.setStyleSheet("")
            self.hint = "Hover over a spot for its RMS radius"
        self.message.setText(self.hint)

    def Hover(self, event):
        rows, columns = self.grid.rms.shape
        if (event.name == "motion_notify_event" and event.inaxes is not None
                and 0 <= event.xdata < columns and 0 <= event.ydata < rows):
            i, j = rows - 1 - int(event.ydata), int(event.xdata)
            radius = self.grid.rms[i, j]
            value = f"{radius:.2f} µm RMS" if math.isfinite(radius) else "No spot"
            prefix = "Previous · " if self.stale else ""
            self.message.setText(f"{prefix}Field {i + 1}  ·  {self.grid.distances[j]:g} m  ·  {value}")
        else:
            self.message.setText(self.hint)

    def DetectorSettings(self):
        return Detector(self.offset.value(), self.pixels.value(), self.region.value(),
                        self.exposure.value())

    def AdjustDetector(self):
        if not self.running:
            self.Submit("Rendering…", ProjectSpots, self.grid, self.DetectorSettings())

    def Submit(self, label, operation, *args):
        self.running = True
        self.updateButton.setEnabled(False)
        self.updateButton.setText(label)
        task = self.settings.worker.submit(operation, *args)
        task.add_done_callback(self.finished.emit)

    def Calculate(self, background=True):
        state = self.settings
        self.focus = state.focus.value()
        self.title = f"{state.name}  ·  f/{state.aperture.value():g}"
        self.pendingName = (f"{state.files.currentText()}_{state.config.currentText()}_"
                            f"f{state.aperture.value():g}_focus{self.focus:g}m_Spots")
        samples = self.samples.currentData()
        args = state.angles, self.focus, tuple(self.distances), samples, self.DetectorSettings()
        self.stale = False
        if background:
            self.Submit("Tracing…", TraceSpots, deepcopy(state.lens), *args)
        else:
            self.Draw(TraceSpots(state.lens, *args))

    def Finish(self, task):
        grid = task.result()
        # Coalesce spin-box changes while tracing or projecting a previous setting.
        detector = self.DetectorSettings()
        if grid.detector != detector:
            self.Submit("Rendering…", ProjectSpots, grid, detector)
            return
        self.running = False
        self.updateButton.setEnabled(True)
        self.updateButton.setText("Update spots")
        self.Draw(grid)

    def Draw(self, grid):
        self.grid = grid
        self.figure.clear()
        Plots.Spots(self.figure, grid, self.title, self.focus)
        self.canvas.setMinimumSize(max(430, 80 + 73 * len(grid.distances)),
                                   145 + 67 * len(grid.fields))
        self.Resize()
        self.canvas.draw_idle()
        self.filename = self.pendingName
        self.Status()

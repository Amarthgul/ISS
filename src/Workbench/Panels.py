"""Independently dockable optical analysis and manual through-focus views."""

import math

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QGridLayout, QLabel, QMenu, QPushButton, QSpinBox, QToolButton

from Util.Analysis import SurfaceData as SD
from . import Plots
from .Optics import (
    Aberrations, DEFAULT_OFFSETS, Detector, ProjectSpots, ReferenceField,
    SourceDistances, TraceComparison, TraceSpots,
)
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
    columnsChanged = pyqtSignal()

    def __init__(self, settings, aperture, throughFocus=None):
        super().__init__()
        self.settings = settings
        self.aperture = aperture
        self.throughFocus = throughFocus
        self.updateLabel = "Compare spots" if throughFocus else "Update spots"
        self.updateButton = Button(self.updateLabel, lambda: self.Calculate())
        self.updateButton.setObjectName("primary")
        self.tools.addWidget(self.updateButton)
        if throughFocus is None:
            self.offsets = DEFAULT_OFFSETS
            self.columns = Button("5 columns…", self.EditDistances)
            self.tools.addWidget(self.columns)
        else:
            self.tools.addWidget(Button("Columns…", throughFocus.EditDistances))
            self.AddComparisonControls()
        self.fit = Button("Fit", self.Fit)
        self.fit.setToolTip("Show the full spot grid (double-click the diagram)")
        self.tools.addWidget(self.fit)
        self.tools.addStretch()
        self.samples = Choice([])
        for power in range(11, 18):
            self.samples.addItem(f"{2 ** power:,}", 2 ** power)
        self.samples.setCurrentIndex(3)
        self.samples.setToolTip("Incident spectral rays per point at each field and source distance")
        self.tools.addWidget(QLabel("Rays / point"))
        self.tools.addWidget(self.samples)
        self.offset = Number(0, -10000, 10000, 2, 1)
        self.offset.setToolTip("Axial shift of the detector. Positive moves away from the lens.")
        self.pixels = QSpinBox()
        self.pixels.setRange(16, 1024)
        self.pixels.setSingleStep(32)
        self.pixels.setValue(160)
        self.pixels.setKeyboardTracking(False)
        self.pixels.setToolTip("Pixel count along each side of one square detector")
        self.region = Number(0, 0, 100000, 2, 25)
        self.region.setSpecialValueText("Auto")
        self.region.setToolTip("Full cell width. Set to zero to fit all spots automatically.")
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
        self.layout().insertLayout(2 if throughFocus else 1, controls)
        self.running = False
        self.samples.currentIndexChanged.connect(self.MarkStale)
        self.finished.connect(self.Finish, Qt.QueuedConnection)
        settings.focus.valueChanged.connect(self.MarkStale)
        settings.fieldsChanged.connect(self.MarkStale)
        aperture.changed.connect(self.MarkStale)
        self.zoom = 1
        self.drag = None
        self.grid = None
        self.setEnabled(False)

    def AddComparisonControls(self):
        self.source = Choice([])
        self.source.setToolTip("Through-focus column, distance from the lens and offset from focus")
        self.inner = Number(0, 0, .999, step=.05)
        self.outer = Number(1, .001, 1, step=.05)
        for box in (self.inner, self.outer):
            box.setToolTip("Normalized entrance-pupil height, measured relative to the blade outline")
            box.valueChanged.connect(self.MarkStale)
        self.inner.valueChanged.connect(lambda value: self.outer.setMinimum(value + .001))
        self.outer.valueChanged.connect(lambda value: self.inner.setMaximum(value - .001))
        controls = QGridLayout()
        controls.setVerticalSpacing(2)
        for column, (label, box) in enumerate((
                ("Column · from lens (offset)", self.source), ("Inner height", self.inner),
                ("Outer height", self.outer))):
            controls.addWidget(QLabel(label), 0, column)
            controls.addWidget(box, 1, column)
            controls.setColumnStretch(column, 1 if column else 2)
        self.layout().insertLayout(1, controls)
        self.RefreshColumns()
        self.throughFocus.columnsChanged.connect(self.RefreshColumns)
        self.throughFocus.columnsChanged.connect(self.MarkStale)
        self.settings.focus.valueChanged.connect(self.RefreshColumns)
        self.source.activated.connect(self.updateButton.click)

    def RefreshColumns(self):
        offsets = self.throughFocus.offsets
        distances = SourceDistances(self.settings.focus.value(), offsets)
        index = self.source.currentIndex()
        if index < 0 or index >= len(offsets):
            index = min(range(len(offsets)), key=lambda i: abs(offsets[i]))
        self.source.clear()
        for i, (distance, offset) in enumerate(zip(distances, offsets)):
            self.source.addItem(f"{i + 1}  ·  {distance:g} m  ({offset:+g} m)", distance)
        self.source.setCurrentIndex(index)

    def ConnectCanvas(self):
        self.canvas.mpl_connect("resize_event", self.Resize)
        self.canvas.mpl_connect("scroll_event", self.Zoom)
        self.canvas.mpl_connect("button_press_event", self.Press)
        self.canvas.mpl_connect("button_release_event", self.Release)
        self.canvas.mpl_connect("motion_notify_event", self.Motion)
        self.canvas.mpl_connect("figure_leave_event", self.Hover)

    def Resize(self, event=None):
        height = self.figure.get_figheight()
        self.figure.axes[0].set_position([.04, .035, .92, .965 - .94 / height])

    def SetView(self, origin, zoom):
        ax = self.figure.axes[0]
        self.zoom = zoom
        span = self.bounds.size / zoom
        self.origin = np.clip(origin, self.bounds.min, self.bounds.max - span)
        ax.set_xlim(self.origin[0], self.origin[0] + span[0])
        ax.set_ylim(self.origin[1], self.origin[1] + span[1])
        self.fit.setEnabled(zoom > 1)
        self.canvas.draw_idle()

    def Fit(self):
        self.drag = None
        self.SetView(self.bounds.min, 1)
        self.canvas.unsetCursor()

    def Zoom(self, event):
        if event.inaxes is None or self.drag is not None:
            return
        zoom = min(32, max(1, self.zoom * 1.25 ** event.step))
        anchor = np.array([event.xdata, event.ydata])
        self.SetView(anchor + (self.origin - anchor) * (self.zoom / zoom), zoom)
        self.canvas.setCursor(Qt.OpenHandCursor if zoom > 1 else Qt.ArrowCursor)

    def Press(self, event):
        if event.button == 1 and event.inaxes is not None:
            if event.dblclick:
                self.Fit()
            elif self.zoom > 1:
                self.drag = self.origin, np.array([event.x, event.y])
                self.canvas.setCursor(Qt.ClosedHandCursor)

    def Motion(self, event):
        if self.drag is None:
            self.Hover(event)
        else:
            origin, anchor = self.drag
            pixels = self.figure.axes[0].bbox.size
            shift = (anchor - [event.x, event.y]) * self.bounds.size / (pixels * self.zoom)
            self.SetView(origin + shift, self.zoom)

    def Release(self, event):
        if self.drag is not None:
            self.drag = None
            self.canvas.setCursor(Qt.OpenHandCursor)
            self.Status()

    def EditDistances(self):
        editor = DistanceEditor(self, self.settings.focus.value(), self.offsets)
        if editor.exec():
            self.offsets = editor.Offsets()
            self.columns.setText(f"{len(self.offsets)} columns…")
            self.MarkStale()
            self.columnsChanged.emit()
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
            self.hint = "Scroll to zoom · Drag to pan · Hover for RMS"
        self.message.setText(self.hint)

    def Hover(self, event):
        rows, columns = self.grid.rms.shape
        if (event.name == "motion_notify_event" and event.inaxes is not None
                and 0 <= event.xdata < columns and 0 <= event.ydata < rows):
            i, j = rows - 1 - int(event.ydata), int(event.xdata)
            radius = self.grid.rms[i, j]
            value = f"{radius:.2f} µm RMS" if math.isfinite(radius) else "No spot"
            prefix = "Previous · " if self.stale else ""
            column = ("Paraxial", "Geometric")[j] if self.grid.comparison else f"{self.grid.distances[j]:g} m"
            self.message.setText(f"{prefix}Field {i + 1}  ·  {column}  ·  {value}")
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
        if self.throughFocus:
            self.source.setEnabled(False)
        self.updateButton.setText(label)
        task = self.settings.worker.submit(operation, *args)
        task.add_done_callback(self.finished.emit)

    def Calculate(self, background=True):
        state = self.settings
        focus = state.focus.value()
        self.pendingFocus = focus
        label = self.aperture.label
        self.pendingTitle = f"{state.name}  ·  f/{state.aperture.value():g}"
        self.pendingIris = f"{label}   /   Nominal max f/{self.aperture.nominal.value():g}"
        self.pendingName = (f"{state.files.currentText()}_{state.config.currentText()}_"
                            f"f{state.aperture.value():g}_max{self.aperture.nominal.value():g}_"
                            f"{label}_focus{focus:g}m_Spots")
        samples = self.samples.currentData()
        if self.throughFocus:
            operation = TraceComparison
            distance = self.source.currentData()
            zonal = self.inner.value(), self.outer.value()
            args = state.angles, focus, distance, samples, self.DetectorSettings(), zonal
            self.pendingName += f"_Comparison_{distance:g}m_zone{zonal[0]:g}-{zonal[1]:g}"
        else:
            operation = TraceSpots
            args = state.angles, focus, SourceDistances(focus, self.offsets), samples, self.DetectorSettings()
        self.stale = False
        if background:
            self.Submit("Tracing…", operation, self.aperture.lens, *args)
        else:
            if self.aperture.task is not None:
                self.aperture.task.result()
            self.Draw(operation(self.aperture.lens, *args))

    def Finish(self, task):
        grid = task.result()
        # Coalesce spin-box changes while tracing or projecting a previous setting.
        detector = self.DetectorSettings()
        if grid.detector != detector:
            self.Submit("Rendering…", ProjectSpots, grid, detector)
            return
        self.running = False
        self.updateButton.setEnabled(True)
        self.updateButton.setText(self.updateLabel)
        if self.throughFocus:
            self.source.setEnabled(True)
        self.Draw(grid)

    def Draw(self, grid):
        if self.grid is None:
            self.ConnectCanvas()
            self.setEnabled(True)
        self.grid = grid
        self.focus = self.pendingFocus
        self.title = self.pendingTitle
        self.iris = self.pendingIris
        self.figure.clear()
        Plots.Spots(self.figure, grid, self.title, self.focus, self.iris)
        bounds = self.figure.axes[0].viewLim.frozen()
        if self.zoom == 1 or not np.array_equal(bounds.size, self.bounds.size):
            self.bounds = bounds
            self.Fit()
        else:
            self.SetView(self.origin, self.zoom)
        if grid.comparison:
            self.canvas.setMinimumSize(470, 195 + 74 * len(grid.fields))
        else:
            self.canvas.setMinimumSize(max(430, 80 + 73 * len(grid.distances)),
                                       145 + 67 * len(grid.fields))
        self.Resize()
        self.filename = f"{self.pendingName}_{grid.detector.pixels}px"
        self.Status()

    def SaveFigure(self, path):
        Plots.SaveSpots(path, self.grid, self.title, self.focus, self.iris)

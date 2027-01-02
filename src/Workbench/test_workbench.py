"""Run with python src/Workbench/test_workbench.py from the repository root."""

from copy import deepcopy
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Util.Backend import set_backend
set_backend("CPU")

from PyQt5.QtCore import QSettings
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QFileDialog
from matplotlib.backend_bases import MouseEvent
from ObjectSpace.Points import PointsSource
from Util.ColorPDF import LAM_MAX, LAM_MIN
from Util.Globals import Channels
from Workbench.MainWindow import MainWindow
from Workbench.Optics import (
    Aberrations, DEFAULT_OFFSETS, DefaultFields, ReferenceField, SourceBundle, SourceDistances,
    Detector, FitDiaphragm, IntegrateSpot, ProjectSpots, SeidelRows, SpectralSamples, SpotTrace,
    TraceComparison, TraceSpots, ZonalTargets,
)
from Workbench.Settings import DistanceEditor, LENSES, LoadLens


class OpticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.lens, _ = LoadLens(LENSES / "Helios-44.zmx", None)
        cls.lens.SetAperture(4, useDiaphragm=False)

    def test_corner_and_field(self):
        corner = math.degrees(math.atan(math.hypot(18, 12) / self.lens.focalLength))
        np.testing.assert_allclose(DefaultFields(self.lens),
                                   [(0, corner * i / 4) for i in range(4, -1, -1)])
        self.assertEqual(ReferenceField([(0, 0), (-3, 4), (0, 4.9)]), 5)

    def test_common_conjugate(self):
        seidel, higher = Aberrations(self.lens, [(3, -4), (0, 0)], 2.5, 7)
        self.assertEqual(seidel.seidel.paraxial, higher.paraxial)
        self.assertEqual(higher.paraxial.objectDistance, 2500)
        self.assertEqual(higher.paraxial.fieldAngle, 5)
        self.assertEqual(higher.paraxial.pupilSemiDiameter, float(self.lens.entrancePupil.clearSemiDiameter))
        for mode in ("Surface", "Group"):
            rows = SeidelRows(self.lens, seidel, mode)
            np.testing.assert_allclose([sum(row[key] for row in rows) for key in seidel.totals.AsDict()],
                                       seidel.totals.AsTuple(), atol=1e-12)

    def test_virtual_object(self):
        targets = self.lens.entrancePupil.GetEvenSamplePoints()
        field = (3, -4)
        rays = SourceBundle(field, -2, targets)
        p, v = rays.Position(), rays.Direction()
        self.assertGreater(v[:, 2].min(), 0)
        self.assertLess(p[:, 2].max(), 0)
        xy = p[:, :2] + (2000 - p[:, 2:]) * v[:, :2] / v[:, 2:]
        np.testing.assert_allclose(xy + 2000 * np.tan(np.radians(field)), 0, atol=1e-12)

    def test_distinct_sources_at_one_detector(self):
        distances = SourceDistances(1.2, DEFAULT_OFFSETS)
        self.assertEqual(distances, (.7, 1, 1.2, 5, 50))
        self.assertEqual(SourceDistances(1.5, [10]), (11.5,))
        fields = DefaultFields(self.lens)
        exiting = []
        propagate = self.lens.Propagate

        def capture(incident):
            origin = incident.Position()[0]
            batch = propagate(incident)
            if np.ptp(incident.Wavelength()) > 0:
                exiting.append((origin, batch[0]))
            return batch

        with patch.object(self.lens, "Propagate", capture):
            grid = TraceSpots(self.lens, fields, 1.2, distances, 2048)
        self.assertEqual(len(exiting), 25)
        self.assertAlmostEqual(grid.detectorZ, self.lens.totalAxialLength + self.lens.BestFocusBFD(1200))
        pdf = PointsSource().emissionPDF
        # Two channels receive 683 rays and the third gets 682.
        density = np.array([683, 683, 682]) @ pdf._pdf
        for index, (origin, rays) in enumerate(exiting):
            i, j = divmod(index, len(distances))
            distance = distances[j] * 1000
            np.testing.assert_allclose(origin[:2], distance * np.tan(np.radians(fields[i])))
            self.assertEqual(origin[2], -distance)
            p, v = rays.Position(), rays.Direction()
            wl = rays.Wavelength()
            response = sum(pdf.SpectralResponse(wl, np.full(len(wl), c)) for c in range(3))
            energy = rays.PolarizedRadiance() * response / np.interp(wl, pdf._sampleGrid, density)
            xy = p[:, :2] + (grid.detectorZ - p[:, 2:]) * v[:, :2] / v[:, 2:]
            xy -= np.average(xy, axis=0, weights=energy)
            self.assertAlmostEqual(grid.rms[i, j], 1000 * np.sqrt(np.average((xy**2).sum(axis=1), weights=energy)))

    def test_blade_profiles_and_sample_budget(self):
        lens = deepcopy(self.lens)
        lens.nominalAperture = 2.
        for profile, current in (("diaphragm.svg", 4), ("diaphragmL.svg", 4), ("diaphragmS.svg", 32)):
            lens.SetAperture(current, useDiaphragm=False)
            FitDiaphragm(lens, str(LENSES.parent / profile), 8)
            pupil = lens.entrancePupil
            mask = lens.surfaces[lens.stopIndex].apertureShape
            np.testing.assert_array_equal(mask, pupil._alphaShape)
            np.testing.assert_array_equal(mask, lens.exitPupil._alphaShape)
            self.assertAlmostEqual(mask.mean() * 4 / np.pi, (2 / current) ** 2, delta=.001)
            targets, wl, weights = SpectralSamples(pupil, 4096)
            self.assertEqual(len(targets), 4096)
            self.assertEqual(len(np.unique(wl)), 4096)
            self.assertEqual(weights.shape, (4096, 3))
            x, y = targets[:, :2].T / pupil.clearSemiDiameter
            half = mask.shape[0] / 2
            self.assertTrue(mask[((1 - y) * half).astype(int), ((1 + x) * half).astype(int)].all())
            grid = TraceSpots(lens, [(0, 0)], 1.5, [.7, 1.5], 2048)
            self.assertTrue(np.isfinite(grid.rms).all())
            repeated = TraceSpots(lens, [(0, 0)], 1.5, [.7, 1.5], 4096)
            self.assertEqual(grid.nominalZ, repeated.nominalZ)

    def test_spectral_sampling_and_addition(self):
        pupil = self.lens.entrancePupil
        targets, wl, weights = SpectralSamples(pupil, 4096)
        self.assertEqual(len(np.unique(wl)), 4096)
        self.assertGreaterEqual(wl.min(), LAM_MIN)
        self.assertLessEqual(wl.max(), LAM_MAX)
        pdf = PointsSource().emissionPDF
        for channel in Channels:
            c = channel.value
            band = wl[c::3]
            q = np.interp(band, pdf._sampleGrid, pdf._cdf[c])
            np.testing.assert_array_equal(np.sort(np.floor(q * len(band))), np.arange(len(band)))
            response = pdf.SpectralResponse(pdf._sampleGrid, np.full(pdf.floorLiftSamples, c))
            expected = np.trapezoid(response, pdf._sampleGrid) / (LAM_MAX - LAM_MIN)
            self.assertAlmostEqual(weights[:, c].sum(), expected, delta=.0005)
        other, otherWL, _ = SpectralSamples(pupil, 4096)
        self.assertFalse(np.array_equal(targets, other))
        self.assertFalse(np.array_equal(wl, otherWL))
        radii = np.linalg.norm(targets[:, :2], axis=1) / pupil.clearSemiDiameter
        self.assertLessEqual(radii.max(), 1)
        np.testing.assert_array_equal(np.sort((radii ** 2 * 4096).astype(int)), np.arange(4096))
        image = IntegrateSpot(np.zeros((3, 2)), np.array([[1, 0, 0], [1, 2, 0], [0, 0, 3]]), 100)
        np.testing.assert_allclose(image.sum(axis=(0, 1)), [2, 2, 3])
        self.assertEqual(np.count_nonzero(image[0]), 0)

    def test_configuration(self):
        path = LENSES / "CanonFD85f2.8SoftFocus.zmx"
        _, first, indices = LoadLens(path, 1)
        _, second, _ = LoadLens(path, 2)
        self.assertEqual(indices, [1, 2])
        self.assertNotEqual(first.focalLength, second.focalLength)

    def test_comparison_uses_one_launch_and_one_centroid_per_field(self):
        lens = deepcopy(self.lens)
        lens.SetAperture(2, useDiaphragm=False)
        fields = [(4, 17), (0, 0)]
        launches, outputs = [], []
        paraxial, geometric = lens.PropagateParaxial, lens.Propagate

        def capture_ideal(incident, matrices):
            launches.append(incident.value.copy())
            output = paraxial(incident, matrices)
            outputs.append(output)
            return output

        def capture_real(incident):
            np.testing.assert_array_equal(launches[-1], incident.value)
            result = geometric(incident)
            outputs.append(result[0])
            return result

        with patch.object(lens, "PropagateParaxial", capture_ideal), \
                patch.object(lens, "Propagate", capture_real):
            grid = TraceComparison(lens, fields, 1.2, .7, 2048, zonal=(.2, .9))
        self.assertEqual(len(launches), len(fields))
        self.assertEqual(grid.images.shape, (2, 2, 160, 160, 3))
        self.assertAlmostEqual(grid.nominalZ, lens.totalAxialLength + lens.ParaxialBFD(1200))
        self.assertFalse(np.array_equal(*grid.comparison.sampleIds[0]))
        for projected in (grid, ProjectSpots(grid, Detector(offset=250))):
            self.assertIs(projected.comparison, grid.comparison)
            for i, row in enumerate(projected.rows):
                for j, (intercept, slope, rgb) in enumerate(row):
                    rays = outputs[2 * i + j]
                    np.testing.assert_array_equal(grid.comparison.sampleIds[i][j], rays.GetAoV()[:, 0])
                    p, v = rays.Position(), rays.Direction()
                    z = projected.detectorZ
                    hits = 1000 * (p[:, :2] + (z - p[:, 2:]) * v[:, :2] / v[:, 2:])
                    energy = rgb.sum(axis=1)
                    center = np.average(hits, axis=0, weights=energy)
                    if j == 0:
                        reference = center
                    else:
                        np.testing.assert_allclose(projected.shift[i], center - reference, atol=1e-9)
                    np.testing.assert_allclose(intercept + z * slope, hits - reference, atol=1e-9)
                    self.assertLess(np.max(np.abs(hits - reference)), projected.width / 2)
                    rms = np.sqrt(np.average(((hits - center) ** 2).sum(axis=1), weights=energy))
                    self.assertAlmostEqual(projected.rms[i, j], rms)

    def test_comparison_conjugates(self):
        fields = [(0, 12), (-3, 0), (0, 0)]
        focused = TraceComparison(self.lens, fields, 1.2, 1.2, 2048)
        np.testing.assert_allclose(focused.rms[:, 0], 0, atol=1e-8)
        self.assertTrue((focused.rms[:, 1] > 0).all())
        virtual = TraceComparison(self.lens, fields, 1.2, -2, 2048)
        self.assertTrue((virtual.rms > 0).all())
        empty = TraceComparison(self.lens, fields, 1.2, 0, 2048)
        self.assertTrue(np.isnan(empty.rms).all())
        self.assertFalse(empty.images.any())

    def test_comparison_zonal_budget_and_outline(self):
        pupil = deepcopy(self.lens.entrancePupil)
        points = ZonalTargets(pupil, 2048, (.6, .9))
        radius = np.linalg.norm(points[:, :2], axis=1) / pupil.clearSemiDiameter
        bins = 2048 * (radius ** 2 - .6 ** 2) / (.9 ** 2 - .6 ** 2)
        np.testing.assert_array_equal(np.sort(bins.astype(int)), np.arange(2048))
        mask = np.zeros((100, 100), dtype=bool)
        mask[30:70, 30:70] = True
        pupil.SetPupilShape(mask, cacheSamples=False)
        points = ZonalTargets(pupil, 2048, (.6, .9))
        self.assertEqual(points.shape, (2048, 3))
        extent = np.max(np.abs(points[:, :2]), axis=1) / pupil.clearSemiDiameter
        self.assertTrue(((extent >= .6 * .4) & (extent <= .9 * .4)).all())

    def test_detector_region(self):
        # A ray just outside the negative edge must not round into pixel zero.
        xy = np.array([[-50, 0], [-50.01, 0], [50, 0], [0, -51], [0, 100]])
        image = IntegrateSpot(xy, np.ones((5, 3)), 100, 64)
        self.assertEqual(image.shape, (64, 64, 3))
        np.testing.assert_allclose(image.sum(axis=(0, 1)), 1)

    def test_detector_refocus(self):
        grid = TraceSpots(self.lens, [(0, 0), (1, 4)], 3, [-2, 0, 3, 8], 2048)
        moved = ProjectSpots(grid, Detector(offset=25))
        np.testing.assert_allclose(moved.detectorZ, grid.detectorZ + .025)
        self.assertFalse(np.allclose(moved.rms[:, 2], grid.rms[:, 2]))
        cropped = ProjectSpots(moved, Detector(offset=25, region=5, pixels=64))
        self.assertIs(grid.rows, cropped.rows)
        self.assertEqual(cropped.width, 5)
        self.assertEqual(cropped.images.shape, (2, 4, 64, 64, 3))
        self.assertFalse(cropped.images[:, 1].any())
        np.testing.assert_array_equal(cropped.rms, moved.rms)
        reset = ProjectSpots(cropped, Detector())
        np.testing.assert_array_equal(reset.images, grid.images)

    def test_exposure_before_display_curve(self):
        xy = np.zeros((1, 2))
        rgb = np.array([[.001, .002, .003]])
        trace = SpotTrace((3,), 50., ((0, 0),), 1, [[(xy, xy, rgb)]], 100)
        linear = IntegrateSpot(xy, rgb, 100, 32) * 32 ** 2
        for stops in (-1, 0, 1, 2):
            grid = ProjectSpots(trace, Detector(pixels=32, exposure=stops))
            light = linear * 2 ** stops
            expected = 255 * (light / (light + .5)) ** (1 / 2.2)
            np.testing.assert_array_equal(grid.images[0, 0], expected.astype(np.uint8))


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        cls.app = QApplication.instance() or QApplication([])

    def test_comparison_columns_zones_and_export(self):
        with tempfile.TemporaryDirectory() as directory:
            prefs = QSettings(str(Path(directory) / "workspace.ini"), QSettings.IniFormat)
            with patch("Workbench.MainWindow.QSettings", return_value=prefs):
                window = MainWindow()
            window.show()
            menu = next(item.menu() for item in window.menuBar().actions() if item.text() == "&Analysis")
            action = next(item for item in menu.actions() if item.text() == "Spot comparison")
            action.trigger()
            panel = window.comparison
            while panel.running:
                QTest.qWait(20)
            self.assertTrue(window.comparisonDock.isVisible())
            self.assertEqual(panel.source.currentIndex(), 2)
            self.assertEqual(panel.grid.distances, (1.2,))
            self.assertEqual(panel.grid.rms.shape, (5, 2))
            self.assertEqual(panel.grid.comparison.zonal, (0, 1))
            original = window.spots.grid
            window.settings.focus.setValue(2)
            window.settings.AddField()
            window.settings.aperture.setValue(4)

            def edit(editor):
                editor.count.setValue(2)
                editor.table.cellWidget(0, 0).setValue(-.75)
                return editor.Accepted

            with patch.object(DistanceEditor, "exec", edit):
                window.spots.EditDistances()
            self.assertEqual(panel.source.count(), 2)
            self.assertEqual(panel.source.itemData(0), 1.25)
            panel.inner.setValue(.6)
            panel.outer.setValue(.9)
            panel.samples.setCurrentIndex(0)
            self.assertTrue(panel.stale)
            panel.source.setCurrentIndex(0)
            panel.source.activated.emit(0)
            while panel.running:
                QTest.qWait(20)
            self.assertFalse(panel.stale)
            self.assertIs(window.spots.grid, original)
            self.assertEqual(panel.grid.distances, (1.25,))
            self.assertEqual(panel.grid.comparison.zonal, (.6, .9))
            self.assertEqual(panel.grid.rms.shape, (6, 2))
            self.assertEqual(len(panel.figure.axes[0].images), 12)
            self.assertIn("Zone 0.6–0.9", panel.figure.texts[1].get_text())
            self.assertIn("diaphragmL", panel.iris)
            traced = panel.grid
            panel.offset.setValue(50)
            while panel.running:
                QTest.qWait(20)
            self.assertIs(panel.grid.rows, traced.rows)
            self.assertAlmostEqual(panel.grid.detectorZ, traced.nominalZ + .05)
            panel.canvas.draw()
            ax = panel.figure.axes[0]
            self.assertIn("Paraxial", [label.get_text() for label in ax.texts])
            x, y = ax.transData.transform((1.5, 5.5))
            panel.Hover(MouseEvent("motion_notify_event", panel.canvas, x, y))
            self.assertIn("Geometric", panel.message.text())
            path = Path(directory) / "comparison.png"
            panel.SaveFigure(path)
            self.assertGreater(path.stat().st_size, 1000)
            window.DefaultLayout()
            self.assertTrue(window.comparisonDock.isHidden())
            window.close()

    def test_controls_docks_and_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            prefs = QSettings(str(Path(directory) / "workspace.ini"), QSettings.IniFormat)
            with patch("Workbench.MainWindow.QSettings", return_value=prefs):
                window = MainWindow()
                window.show()
                self.app.processEvents()
                settings, spots, analysis = window.settings, window.spots, window.analysis
                original = spots.grid
                self.assertEqual(settings.focus.value(), 1.2)
                self.assertEqual(original.distances, SourceDistances(1.2, DEFAULT_OFFSETS))
                self.assertEqual(original.fields, tuple(settings.angles))
                self.assertGreater(original.fields[0][1], original.fields[1][1])
                self.assertEqual(original.fields[-1], (0, 0))
                spots.canvas.draw()
                ax = spots.figure.axes[0]
                self.assertEqual(ax.images[0].origin, "upper")
                self.assertEqual(tuple(ax.images[0].get_extent()), (0, 1, 4, 5))
                home = ax.viewLim.get_points().copy()
                x, y = ax.transData.transform((2.5, 2.5))
                wheel = MouseEvent("scroll_event", spots.canvas, x, y, step=4)
                spots.Zoom(wheel)
                np.testing.assert_allclose(ax.transData.transform((2.5, 2.5)), (x, y))
                self.assertGreater(spots.zoom, 1)
                spots.Press(MouseEvent("button_press_event", spots.canvas, x, y, button=1))
                spots.Motion(MouseEvent("motion_notify_event", spots.canvas, x + 24, y, button=1))
                spots.Release(MouseEvent("button_release_event", spots.canvas, x + 24, y, button=1))
                np.testing.assert_allclose(ax.transData.transform((2.5, 2.5)), (x + 24, y))
                panned = ax.viewLim.get_points().copy()
                self.assertIs(spots.grid, original)
                sizes = []
                for pixels in (160, 512):
                    spots.pixels.setValue(pixels)
                    while spots.running:
                        QTest.qWait(20)
                    path = str(Path(directory) / f"grid-{pixels}.png")
                    with patch.object(QFileDialog, "getSaveFileName", return_value=(path, "")):
                        spots.Save()
                    with Image.open(path) as image:
                        sizes.append(image.size)
                np.testing.assert_allclose(sizes[1], np.multiply(sizes[0], 512 / 160), atol=1)
                self.assertIs(spots.grid.rows, original.rows)
                ax = spots.figure.axes[0]
                np.testing.assert_allclose(ax.viewLim.get_points(), panned)
                spots.fit.click()
                np.testing.assert_allclose(ax.viewLim.get_points(), home)
                full = Path(directory) / "full.png"
                spots.SaveFigure(str(full))
                self.assertEqual(full.read_bytes(), Path(path).read_bytes())
                original = spots.grid
                settings.object.setValue(2)
                self.assertNotIn("changed", spots.message.text())
                settings.focus.setValue(3)
                settings.AddField()
                settings.fields.cellWidget(5, 0).setValue(-7)
                self.assertIs(spots.grid, original)
                self.assertIn("changed", spots.message.text())
                editor = DistanceEditor(spots, 3, spots.offsets)
                editor.count.setValue(3)
                editor.table.cellWidget(0, 0).setValue(-1.5)
                spots.offsets = editor.Offsets()
                self.assertEqual(editor.table.cellWidget(0, 1).text(), "1.500")
                spots.samples.setCurrentText("4,096")
                spots.updateButton.click()
                self.assertFalse(spots.updateButton.isEnabled())
                while not spots.updateButton.isEnabled():
                    QTest.qWait(20)
                self.assertEqual(spots.grid.samples, 4096)
                self.assertEqual(spots.grid.distances, (1.5, 3, 6.8))
                self.assertEqual(spots.grid.fields[-1], (-7, 0))
                self.assertEqual(spots.grid.images.shape[:2], (6, 3))
                self.assertEqual(spots.figure.get_facecolor(), (0, 0, 0, 1))
                self.assertTrue(np.all(spots.grid.images[:, :, 0, 0] == 0))
                spots.canvas.draw()
                ax = spots.figure.axes[0]
                self.assertFalse(any("RMS" in text.get_text() for text in ax.texts))
                x, y = ax.transData.transform((1.5, 5.5))
                spots.Hover(MouseEvent("motion_notify_event", spots.canvas, x, y))
                self.assertIn(f"{spots.grid.rms[0, 1]:.2f} µm RMS", spots.message.text())
                original = spots.grid
                spots.offset.setValue(-15)
                spots.pixels.setValue(96)
                spots.region.setValue(250)
                spots.exposure.setValue(-1.5)
                while spots.running:
                    QTest.qWait(20)
                self.assertIs(spots.grid.rows, original.rows)
                self.assertEqual(spots.grid.detector, Detector(-15, 96, 250, -1.5))
                np.testing.assert_allclose(spots.grid.detectorZ, original.detectorZ - .015)
                self.assertIn("-1.5 EV", spots.figure.texts[1].get_text())
                settings.RemoveField()
                self.assertEqual(len(settings.angles), 5)
                aperture = window.aperture
                window.ShowAperture()
                self.assertTrue(window.apertureDock.isVisible())
                self.assertEqual(settings.lens.fNumberNominal, settings.physical)
                self.assertEqual(aperture.current.value(), aperture.nominal.value())
                aperture.nominal.setValue(2)
                self.assertEqual(settings.aperture.value(), 2)
                self.assertEqual(settings.lens.fNumberNominal, 2)
                self.assertIsNone(aperture.lens.entrancePupil._alphaShape)
                aperture.profile.setCurrentText("diaphragmS.svg")
                aperture.blades.setValue(6)
                settings.aperture.setValue(4)
                self.assertEqual(aperture.current.value(), 4)
                self.assertIsNone(settings.lens.surfaces[settings.lens.stopIndex].apertureShape)
                self.assertAlmostEqual(settings.lens.entrancePupil.clearSemiDiameter, settings.lens.focalLength / 8)
                tracks = analysis.data
                spots.updateButton.click()
                while spots.running:
                    QTest.qWait(20)
                self.assertIn("diaphragmS × 6", spots.iris)
                self.assertFalse(spots.stale)
                np.testing.assert_array_equal(aperture.figure.axes[0].images[0].get_array(),
                                              aperture.lens.entrancePupil._alphaShape)
                shaped = spots.grid
                aperture.profile.setCurrentText("Circular")
                self.assertTrue(spots.stale)
                self.assertIs(analysis.data, tracks)
                spots.updateButton.click()
                while spots.running:
                    QTest.qWait(20)
                self.assertFalse(np.array_equal(spots.grid.images, shaped.images))
                aperture.nominal.setValue(2.8)
                self.assertEqual(aperture.current.value(), 4)
                aperture.current.setValue(2.8)
                self.assertEqual(settings.aperture.value(), 2.8)
                aperture.nominal.setValue(aperture.nominal.minimum())
                self.assertEqual(settings.lens.fNumberNominal, settings.physical)
                self.assertAlmostEqual(settings.lens.entrancePupil.GetMaxPupilSize(),
                                       settings.lens.focalLength / settings.physical)
                analysis.canvas.draw()
                layout = analysis.figure.axes[0].get_position()
                for ax in analysis.figure.axes[1:]:
                    self.assertAlmostEqual(layout.x0, ax.get_position().x0)
                    self.assertAlmostEqual(layout.x1, ax.get_position().x1)
                for panel, ext in [(analysis, "svg"), (spots, "png"), (aperture, "png")]:
                    path = str(Path(directory) / ("export." + ext))
                    with patch.object(QFileDialog, "getSaveFileName", return_value=(path, "")):
                        panel.Save()
                    self.assertGreater(Path(path).stat().st_size, 1000)
                analysis.threeD.click()
                self.assertEqual(analysis.figure.axes[0].name, "3d")
                self.assertFalse(window.reports)
                menu = next(item.menu() for item in window.menuBar().actions() if item.text() == "&Analysis")
                actions = {action.text(): action for action in menu.actions()}
                for title, report in (("Prescription data", settings.lens.GetInfo),
                                      ("Surface data", settings.lens.SurfaceReport)):
                    actions[title].trigger()
                    dock, heading, output = window.reports[title]
                    self.assertTrue(dock.isVisible())
                    self.assertEqual(heading.text(), settings.name)
                    self.assertTrue(output.isReadOnly())
                    self.assertEqual(output.toPlainText(), report())
                    dock.close()
                    output.clear()
                    actions[title].trigger()
                    self.assertTrue(dock.isVisible())
                    self.assertEqual(output.toPlainText(), report())
                window.spotsDock.hide()
                window.close()
                restored = MainWindow()
                restored.show()
                self.app.processEvents()
                self.assertTrue(restored.spotsDock.isHidden())
                self.assertFalse(restored.reports)
                restored.ShowReport("Prescription data", restored.settings.lens.GetInfo())
                reportDock = restored.reports["Prescription data"][0]
                self.assertTrue(reportDock.isVisible())
                restored.DefaultLayout()
                self.assertFalse(restored.spotsDock.isHidden())
                self.assertTrue(reportDock.isHidden())
                restored.close()


if __name__ == "__main__":
    unittest.main()

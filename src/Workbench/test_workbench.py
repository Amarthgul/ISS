"""Run with python src/Workbench/test_workbench.py from the repository root."""

import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Util.Backend import set_backend
set_backend("CPU")

from PyQt5.QtCore import QSettings
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QFileDialog
from matplotlib.backend_bases import MouseEvent
from Util.ColorPDF import ColorPDF
from Workbench.MainWindow import MainWindow
from Workbench.Optics import (
    Aberrations, AxialBundle, DefaultDistances, DefaultFields, ReferenceField,
    Detector, IntegrateSpot, ProjectSpots, SeidelRows, SpectralSamples, SpotTrace, TraceSpots,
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
                                   [(0, corner * i / 4) for i in range(5)])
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
        rays = AxialBundle(-2, targets)
        p, v = rays.Position(), rays.Direction()
        self.assertGreater(v[:, 2].min(), 0)
        self.assertLess(p[:, 2].max(), 0)
        xy = p[:, :2] + (2000 - p[:, 2:]) * v[:, :2] / v[:, 2:]
        np.testing.assert_allclose(xy, 0, atol=1e-12)

    def test_same_exit_bundle_for_all_planes(self):
        distances = DefaultDistances(3)
        self.assertEqual(distances, [-7, -2, 3, 8, 13])
        fields = [(0, 0), (3, -4)]
        exiting = []
        propagate = self.lens.Propagate

        def capture(incident):
            batch = propagate(incident)
            if np.ptp(incident.Wavelength()) > 0:
                exiting.append(batch[0])
            return batch

        with patch.object(self.lens, "Propagate", capture):
            grid = TraceSpots(self.lens, fields, 3, distances, 4096)
        self.assertEqual(len(exiting), len(fields))
        self.assertAlmostEqual(grid.detectorZ[2], self.lens.totalAxialLength + self.lens.BestFocusBFD(3000))
        self.assertLess(grid.detectorZ[1], grid.detectorZ[-1])
        pdf = ColorPDF()
        for row, rays in zip(grid.rms, exiting):
            p, v = rays.Position(), rays.Direction()
            wl = rays.Wavelength()
            energy = rays.Radiance() * sum(pdf.SpectralResponse(wl, np.full(len(wl), c))
                                           for c in range(3))
            for radius, z in zip(row, grid.detectorZ):
                xy = p[:, :2] + (z - p[:, 2:]) * v[:, :2] / v[:, 2:]
                xy -= np.average(xy, axis=0, weights=energy)
                self.assertAlmostEqual(radius, 1000 * np.sqrt(np.average((xy**2).sum(axis=1), weights=energy)))

    def test_spectral_sampling_and_addition(self):
        pupil = self.lens.entrancePupil
        targets, wl = SpectralSamples(pupil, 4096)
        self.assertEqual(len(np.unique(wl)), 4096)
        self.assertLess(wl.min(), 381)
        self.assertGreater(wl.max(), 779)
        np.testing.assert_array_equal(targets, SpectralSamples(pupil, 4096)[0])
        image = IntegrateSpot(np.zeros((3, 2)), np.array([[1, 0, 0], [1, 2, 0], [0, 0, 3]]), 100)
        np.testing.assert_allclose(image.sum(axis=(0, 1)), [2, 2, 3])
        self.assertEqual(np.count_nonzero(image[0]), 0)

    def test_configuration(self):
        path = LENSES / "CanonFD85f2.8SoftFocus.zmx"
        _, first, indices = LoadLens(path, 1)
        _, second, _ = LoadLens(path, 2)
        self.assertEqual(indices, [1, 2])
        self.assertNotEqual(first.focalLength, second.focalLength)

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
        trace = SpotTrace((3,), np.array([50.]), ((0, 0),), 1, [(xy, xy, rgb)], 100)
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

    def test_controls_docks_and_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            prefs = QSettings(str(Path(directory) / "workspace.ini"), QSettings.IniFormat)
            with patch("Workbench.MainWindow.QSettings", return_value=prefs):
                window = MainWindow()
                window.show()
                self.app.processEvents()
                settings, spots, analysis = window.settings, window.spots, window.analysis
                original = spots.grid
                settings.object.setValue(2)
                self.assertNotIn("changed", spots.message.text())
                settings.focus.setValue(3)
                settings.AddField()
                settings.fields.cellWidget(5, 0).setValue(-7)
                self.assertIs(spots.grid, original)
                self.assertIn("changed", spots.message.text())
                editor = DistanceEditor(spots, 3, spots.distances)
                editor.count.setValue(3)
                editor.table.cellWidget(0, 0).setValue(-1.5)
                spots.distances = editor.Distances()
                spots.samples.setCurrentText("4,096")
                spots.updateButton.click()
                self.assertFalse(spots.updateButton.isEnabled())
                while not spots.updateButton.isEnabled():
                    QTest.qWait(20)
                self.assertEqual(spots.grid.samples, 4096)
                self.assertEqual(spots.grid.distances, (-1.5, 3, 8))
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
                settings.aperture.setValue(4)
                self.assertIsNone(settings.lens.surfaces[settings.lens.stopIndex].apertureShape)
                analysis.canvas.draw()
                layout = analysis.figure.axes[0].get_position()
                for ax in analysis.figure.axes[1:]:
                    self.assertAlmostEqual(layout.x0, ax.get_position().x0)
                    self.assertAlmostEqual(layout.x1, ax.get_position().x1)
                for panel, ext in [(analysis, "svg"), (spots, "png")]:
                    path = str(Path(directory) / ("export." + ext))
                    with patch.object(QFileDialog, "getSaveFileName", return_value=(path, "")):
                        panel.Save()
                    self.assertGreater(Path(path).stat().st_size, 1000)
                analysis.threeD.click()
                self.assertEqual(analysis.figure.axes[0].name, "3d")
                window.spotsDock.hide()
                window.close()
                restored = MainWindow()
                restored.show()
                self.app.processEvents()
                self.assertTrue(restored.spotsDock.isHidden())
                restored.DefaultLayout()
                self.assertFalse(restored.spotsDock.isHidden())
                restored.close()


if __name__ == "__main__":
    unittest.main()

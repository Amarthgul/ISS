"""Compare image-plane spot positions for corresponding field, pupil and spectral samples."""

from copy import copy, deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import RendererAgg
import numpy as np
from PIL import Image

from Raytracing.Emission import EmitField
from Raytracing.RayBatch import GenerateEmpty, RayBatch
from Util.Backend import backend as bd
from Util.Globals import LambdaLines
from Util.ImageIO import SaveAsEXR
from Util.Misc import NumpyConversion, RectPath
from Util.Sampling import PolarDistribution


class DualSystem:
    """Sparse spot comparison at fieldAngles = [horizontal, vertical] in degrees.

    objectDistance and focusDistance are in mm, with one entry per system. A None fNumber uses that lens's configured aperture.

    pupilSampleCount is a target rounded up to complete polar rings. wavelengths is a sequence in nm. The closest of C, e and F selects the diagnostic RGB channel. Each field/pupil/wavelength combination has one ID on both sides.
    """


    def __init__(self, systemOne=None, systemTwo=None):
        self.systemOne = systemOne
        self.systemTwo = systemTwo

        self.objectDistance = [13500, 13500]
        self.focusDistance = [1350, 1350]
        self.fNumber = [None, None]

        self.fieldAngles = [0, 0]
        self.pupilSampleCount = 25
        self.matchCentroids = True  # Align the second spot along the field direction in the plot.

        self.wavelengths = tuple(LambdaLines[line] for line in ("e", "F", "C"))

        self.unmatchedOpacity = [0.4, 0.4]  # First and second spot, respectively (0–1).

        self._dotSize = 4  # Matched-ray marker area in points squared.
        self._arrowSize = 1  # Arrowhead scale relative to the standard quiver head.
        self._arrowLine = 0.002  # Shaft width as a fraction of axes width; None uses autosizing.
        self._plotDPI = 300

        self._blendMode = "add"  # "add": linear-light sum of wavelength layers; "over": normal overlay.


    def Render(self, fileName=None):
        """Trace each configured system once at its own object distance, focus and aperture.

        Return paths to the two RGB EXRs and the shift PNG. fileName is a stem, relative to resources/Results or absolute.
        """
        return self._Render(False, fileName or "RayShift")


    def RenderParaxial(self, fileName=None):
        """Compare system one's Gaussian and geometric images using entry zero for both."""
        return self._Render(True, fileName or "RayShiftParaxial")


    def RenderParaxialPerSurface(self, fileName=None, *, fps=2, gifDPI=100, loop=0):
        """Save lens-surface and final detector PNGs, a GIF and raw NPZ records.

        The contract is the same centered refractive lens as RenderParaxial. fileName names a folder relative to resources/Results, or an absolute folder. Return (PNG paths, GIF path, NPZ path). fps is positive; loop=0 repeats forever. PNG resolution uses _plotDPI; gifDPI controls GIF size.

        Records have axes (stage, route, ray ID, XYZ); the last stage is the detector, with routes paraxial, geometric. Missing rays have NaN coordinates and present=False. Geometric positions are actual surface intersections, without axial projection.
        Plot alignment never modifies these records. PNGs fit each surface spot. GIF frames share one scale and are centered on the paraxial center-pupil ray (ID 0, first wavelength). Its unclipped continuation anchors frames even after that ray is lost. The detector uses the Gaussian focus at focusDistance[0], with the same hit filtering as RenderParaxial. No image integration is performed.
        """
        pupil, indexed, channels = self._Samples()
        lens = self.systemOne.lens
        if self.fNumber[0] is not None:
            lens = deepcopy(lens)
            lens.SetAperture(self.fNumber[0])
        launch = self._Launch(lens, pupil, indexed, self.objectDistance[0])
        matrices = lens.ParaxialSurfaceMatrices()
        detector = copy(self.systemOne.imager)
        detector.SetBFD(lens.ParaxialBFD(self.focusDistance[0]))
        detector.SetLensLength(lens.totalAxialLength)
        surfaceCount = len(lens.surfaces)
        shape = (surfaceCount + 1, 2, len(indexed.value))
        positions = np.full((*shape, 3), np.nan)
        directions = np.full_like(positions, np.nan)
        present = np.zeros(shape, dtype=bool)

        def recorder(side):
            def record(index, rays):
                if not rays.IsNoneType():
                    ids = NumpyConversion(rays.GetAoV()[:, 0]).astype(int)
                    positions[index, side, ids] = NumpyConversion(rays.Position())
                    directions[index, side, ids] = NumpyConversion(rays.Direction())
                    present[index, side, ids] = True
            return record

        raysA = lens.PropagateParaxial(launch.Copy(), matrices, surfaceRecorder=recorder(0))
        raysB = lens.Propagate(launch.Copy(), reflection=False, surfaceRecorder=recorder(1))[0]
        recorder(0)(surfaceCount, self._DetectorHits(detector, raysA, True))
        recorder(1)(surfaceCount, self._DetectorHits(copy(detector), raysB, False))

        # Track the same center aim independently of clipping for display only.
        targets, _keep = lens.entrancePupil.MapNormalizedSamples(pupil[:1])
        anchorRay = EmitField(*self.fieldAngles, self.objectDistance[0], targets)
        position = NumpyConversion(anchorRay.Position())[0]
        direction = NumpyConversion(anchorRay.Direction())[0]
        slope = direction[:2] / direction[2]
        vertexZ = np.array([float(surface.frontVertex[2]) for surface in lens.surfaces]
                           + [float(detector.frontVertex[2])])
        anchors = np.empty((len(vertexZ), 2))
        for index, (z, matrix) in enumerate(zip(vertexZ, matrices)):
            position[:2] += (z - position[2]) * slope
            position[2] = z
            anchors[index] = position[:2]
            c, d = matrix[1]
            slope = c * position[:2] + d * slope
        anchors[-1] = position[:2] + (vertexZ[-1] - position[2]) * slope

        fieldDirection = np.tan(np.deg2rad(self.fieldAngles))
        norm = np.linalg.norm(fieldDirection)
        if norm:
            fieldDirection /= norm
        frames = []
        extent = 0.
        for index in range(len(vertexZ)):
            idsA, idsB = (np.flatnonzero(mask) for mask in present[index])
            xyA = positions[index, 0, idsA, :2] - anchors[index]
            xyB = positions[index, 1, idsB, :2] - anchors[index]
            ids, a, b = np.intersect1d(idsA, idsB, assume_unique=True, return_indices=True)
            offset = None
            if len(ids):
                offset = (xyB[b] - xyA[a]).mean(axis=0) @ fieldDirection
                if self.matchCentroids:
                    xyB -= offset * fieldDirection
            onlyA = ~np.isin(idsA, ids, assume_unique=True)
            onlyB = ~np.isin(idsB, ids, assume_unique=True)
            counts = len(ids), onlyA.sum(), onlyB.sum()
            unmatched = ((xyA[onlyA], idsA[onlyA]), (xyB[onlyB], idsB[onlyB]))
            frames.append((xyA[a], xyB[b], ids, counts, offset, unmatched))
            for xy in (xyA, xyB):
                if len(xy):
                    extent = max(extent, np.abs(xy).max())
        # A centered point or an entirely clipped sequence still needs finite axes.
        extent = 1.1 * extent if extent else 1.
        folder = Path(RectPath("resources/Results")) / (fileName or "RayShiftParaxialPerSurface")
        folder.mkdir(parents=True, exist_ok=True)
        dataPath = folder / "Rays.npz"
        np.savez_compressed(dataPath, positions=positions, directions=directions,
                            present=present, vertexZ=vertexZ, anchors=anchors, anchorID=0,
                            wavelengths=np.asarray(self.wavelengths), pupil=NumpyConversion(pupil),
                            routes=np.array(["Paraxial", "Geometric"]),
                            fieldAngles=self.fieldAngles, objectDistance=self.objectDistance[0],
                            focusDistance=self.focusDistance[0],
                            stageNames=np.array([f"Surface {i + 1}" for i in range(surfaceCount)]
                                                + ["Detector"]))
        pngPaths, images = [], []
        for index, (start, end, ids, counts, offset, unmatched) in enumerate(frames):
            isDetector = index == surfaceCount
            path = folder / ("Detector.png" if isDetector else f"Surface_{index + 1:03d}.png")
            title = (f"Detector · Z {vertexZ[index]:.6g} mm" if isDetector else
                     f"Surface {index + 1}/{surfaceCount} · vertex Z {vertexZ[index]:.6g} mm")
            images.append(self._Plot(
                path, ("Paraxial", "Geometric"), start, end, ids, channels, counts,
                offset, unmatched=unmatched, extent=extent, gifDPI=gifDPI,
                surfaceTitle=title))
            pngPaths.append(path)
        gifPath = folder / "RayShift.gif"
        images[0].save(gifPath, save_all=True, append_images=images[1:],
                       duration=1000 / fps, loop=loop, disposal=2)
        for image in images:
            image.close()
        return pngPaths, gifPath, dataPath


    def _Launch(self, lens, unitPupil, indexed, objectDistance):
        """Map a copy of the indexed sample grid onto this lens's working pupil."""
        targets, keep = lens.entrancePupil.MapNormalizedSamples(unitPupil)
        rows = indexed.value.reshape(len(targets), len(self.wavelengths), -1)[keep].copy()
        launch = EmitField(*self.fieldAngles, objectDistance, targets[keep])
        rows[:, :, :6] = launch.value[:, None, :6]
        return RayBatch(rows.reshape(-1, indexed.value.shape[1]))


    def _Samples(self):
        pupil = PolarDistribution(1., self.pupilSampleCount, radialExponent=0.75)
        count = len(pupil) * len(self.wavelengths)
        lines = bd.asarray(self.wavelengths)
        rgbLines = bd.asarray([LambdaLines[k] for k in ("C", "e", "F")])
        channels = bd.abs(lines[:, None] - rgbLines).argmin(axis=1)
        indexed = GenerateEmpty(count)
        indexed.value[:, 6] = bd.tile(lines, len(pupil))
        indexed.SetChannel(bd.tile(channels, len(pupil)))
        indexed.AppendAOV(bd.arange(count))

        return pupil, indexed, NumpyConversion(channels)


    def _Render(self, idealFirst, fileName):
        pupil, indexed, channels = self._Samples()

        def prepare(system, index, gaussianFocus):
            lens = system.lens
            if self.fNumber[index] is not None:
                lens = deepcopy(lens)
                lens.SetAperture(self.fNumber[index])
            focus = self.focusDistance[index]
            bfd = lens.ParaxialBFD(focus) if gaussianFocus else lens.BestFocusBFD(focus)
            detector = copy(system.imager)
            detector.SetBFD(bfd)
            detector.SetLensLength(lens.totalAxialLength)
            launch = self._Launch(lens, pupil, indexed, self.objectDistance[index])
            return lens, detector, launch

        lensA, detectorA, launchA = prepare(self.systemOne, 0, idealFirst)
        if idealFirst:
            lensB, detectorB, launchB = lensA, copy(detectorA), launchA.Copy()
            matrices = lensA.ParaxialSurfaceMatrices()
        else:
            lensB, detectorB, launchB = prepare(self.systemTwo, 1, False)
            matrices = None

        imageA, idsA, xyA = self._Capture(lensA, detectorA, launchA, matrices)
        imageB, idsB, xyB = self._Capture(lensB, detectorB, launchB, None)
        ids, a, b = np.intersect1d(idsA, idsB, assume_unique=True, return_indices=True)
        counts = len(ids), len(idsA) - len(ids), len(idsB) - len(ids)

        names = ("Paraxial", "Geometric") if idealFirst else ("SystemOne", "SystemTwo")
        stem = Path(RectPath("resources/Results")) / fileName
        paths = []
        for name, image in zip(names, (imageA, imageB)):
            base = stem.name + "_" + name
            SaveAsEXR(image, str(stem.parent), base, flipVert=True, rotate=True)
            paths.append(stem.parent / (base + ".exr"))

        plot = stem.parent / (stem.name + "_Shift.png")
        start = xyA[a]
        offset = None
        if len(ids):
            direction = np.tan(np.deg2rad(self.fieldAngles))
            norm = np.linalg.norm(direction)
            if norm:
                direction /= norm
            offset = (xyB[b] - start).mean(axis=0) @ direction
            if self.matchCentroids:
                xyB = xyB - offset * direction
        onlyA = ~np.isin(idsA, ids, assume_unique=True)
        onlyB = ~np.isin(idsB, ids, assume_unique=True)
        self._Plot(plot, names, start, xyB[b], ids, channels, counts, offset,
                   unmatched=((xyA[onlyA], idsA[onlyA]), (xyB[onlyB], idsB[onlyB])))
        return paths[0], paths[1], plot


    def _Capture(self, lens, detector, rays, matrices):
        if not rays.IsNoneType():
            rays = (lens.Propagate(rays, reflection=False)[0] if matrices is None else
                    lens.PropagateParaxial(rays, matrices))
        rays = self._DetectorHits(detector, rays, matrices is not None)
        if rays.IsNoneType():
            return detector.AcquireEmpty(), np.empty(0, dtype=int), np.empty((0, 2))

        ids = NumpyConversion(rays.GetAoV()[:, 0]).astype(int)
        xy = NumpyConversion(rays.Position()[:, :2])
        # The correspondence ID has no radiometric meaning. Deposit RGB only.
        rays.value = rays.value[:, :12]
        image = detector.IntegralHits(rays, overExpNoiseRemoval=None)
        return image, ids, xy


    def _DetectorHits(self, detector, rays, paraxial):
        """Intersect and retain the same half-open pixel footprint in both renders."""
        if rays.IsNoneType():
            return rays
        rays = detector.IntersectParaxial(rays)[0] if paraxial else detector.DetectorHits(rays)
        if not rays.IsNoneType():
            pitch = detector.width / detector.horizontalPx
            size = bd.asarray([detector.horizontalPx, detector.verticalPx])
            pixels = rays.value[:, :2] / pitch + size / 2
            rays.Mask(bd.all((pixels >= 0) & (pixels < size), axis=1))
        return rays


    def _Plot(self, path, names, start, end, ids, channels, counts, offset, *, unmatched,
              extent=None, surfaceTitle=None, gifDPI=None):
        fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
        additive = self._blendMode == "add"
        dark = additive or names[0] == "Paraxial"
        foreground = "white" if dark else "black"
        background = "black" if dark else "white"
        fig.set_facecolor(background)
        ax.set_facecolor(background)
        ax.tick_params(colors=foreground)
        ax.xaxis.label.set_color(foreground)
        ax.yaxis.label.set_color(foreground)
        ax.title.set_color(foreground)
        for spine in ax.spines.values():
            spine.set_color(foreground)
        colors = np.array(["red", "lime", "blue"] if additive else
                          ["tab:red", "tab:green", "tab:blue"])
        layers = []
        for side, (points, rayIDs) in enumerate(unmatched):
            if len(points):
                # Paraxial-only rays stay neutral; geometric rays separate by wavelength.
                groups = ([np.ones(len(points), dtype=bool)] if names[side] == "Paraxial"
                          else [rayIDs % len(self.wavelengths) == i
                                for i in range(len(self.wavelengths))])
                labelled = False
                for mask in groups:
                    if not np.any(mask):
                        continue
                    color = ("0.7" if names[side] == "Paraxial" else
                             colors[channels[rayIDs[mask] % len(self.wavelengths)]])
                    layers.append([ax.scatter(
                        *points[mask].T, s=32, marker=("o", "x")[side], color=color,
                        alpha=self.unmatchedOpacity[side],
                        label=f"{names[side]} only" if not labelled else "_nolegend_")])
                    labelled = True
        for i, wavelength in enumerate(self.wavelengths):
            mask = ids % len(self.wavelengths) == i
            origin, target = start[mask], end[mask]
            color = colors[channels[i]]
            # Each wavelength is drawn in two collection calls, regardless of ray count.
            layer = [ax.scatter(*origin.T, s=self._dotSize, linewidths=0, color=color,
                                label=f"{wavelength:g} nm")]
            if len(origin):
                layer.append(ax.quiver(
                    *origin.T, *(target - origin).T, color=color, angles="xy",
                    scale_units="xy", scale=1, minlength=0, width=self._arrowLine,
                    headwidth=3 * self._arrowSize, headlength=5 * self._arrowSize,
                    headaxislength=4.5 * self._arrowSize))
                ax.update_datalim(target)
            layers.append(layer)
        ax.autoscale_view()
        ax.set_aspect("equal", adjustable="box")
        offsetText = "unavailable (no paired hits)" if offset is None else f"{offset:+.6g} mm"
        alignment = "on" if self.matchCentroids else "off"
        ax.set(xlabel="Sensor X (mm)", ylabel="Sensor Y (mm)",
               title=f"{names[0]} → {names[1]}\n{counts[0]} paired hits · "
                     f"{counts[1]} {names[0]} only · {counts[2]} {names[1]} only\n"
                     f"Field-direction centroid offset {offsetText} · alignment {alignment}")
        if surfaceTitle is not None:
            ax.set(xlabel="X relative to paraxial center ray (mm)",
                   ylabel="Y relative to paraxial center ray (mm)",
                   title=surfaceTitle + "\n" + ax.get_title())
        ax.legend(loc="upper right" if extent is not None else "best",
                  facecolor=background, edgecolor=foreground, labelcolor=foreground)
        if additive:
            png = self._AdditiveFrame(fig, ax, layers, self._plotDPI)
            png.save(path, dpi=(self._plotDPI, self._plotDPI))
            png.close()
        else:
            fig.savefig(path, dpi=self._plotDPI, facecolor=background)
        frame = None
        if gifDPI is not None:
            # PNGs autoscale like RenderParaxial; only animation uses fixed axes.
            fig.set_layout_engine(None)
            fig.subplots_adjust(left=0.15, right=0.85, bottom=0.12, top=0.76)
            ax.set(xlim=(-extent, extent), ylim=(-extent, extent))
            ax.plot(0, 0, "+", color=foreground, markersize=8)
            if additive:
                frame = self._AdditiveFrame(fig, ax, layers, gifDPI)
            else:
                fig.set_dpi(gifDPI)
                fig.canvas.draw()
                frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        plt.close(fig)
        return frame


    def _AdditiveFrame(self, fig, ax, layers, dpi):
        """Add wavelength rasters in linear RGB on the configured NumPy/CuPy backend.

        Matplotlib batches rays into collections on CPU. Within each layer,
        overlap uses normal compositing; between layers, intensities add.
        Transparent rasters stay in memory and transfer once per layer to the
        numerical backend. Decorations are composited separately after addition.
        """
        fig.set_dpi(dpi)
        fig.canvas.draw()
        layout = fig.get_layout_engine()
        fig.set_layout_engine(None)
        width, height = fig.canvas.get_width_height()
        renderer = RendererAgg(width, height, dpi)
        total = bd.zeros((height, width, 3), dtype=bd.float32)
        # Decode the 8-bit raster colors with one shared linear-light lookup table.
        values = bd.arange(256, dtype=bd.float32) / 255
        decode = bd.where(values <= 0.04045, values / 12.92,
                          ((values + 0.055) / 1.055) ** 2.4)
        for layer in layers:
            renderer.clear()
            for artist in layer:
                artist.draw(renderer)
                artist.set_visible(False)
            rgba = bd.asarray(np.asarray(renderer.buffer_rgba()))
            total += decode[rgba[:, :, :3]] * (rgba[:, :, 3:4].astype(bd.float32) / 255)
        total = bd.minimum(total, 1.)
        srgb = bd.where(total <= 0.0031308, 12.92 * total,
                        1.055 * total ** (1 / 2.4) - 0.055)
        pixels = NumpyConversion(bd.rint(srgb * 255).astype(bd.uint8))
        rays = Image.fromarray(pixels).convert("RGBA")
        fig.patch.set_alpha(0)
        ax.patch.set_alpha(0)
        fig.canvas.draw()
        decorations = Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy())
        result = Image.alpha_composite(rays, decorations).convert("RGB")
        rays.close()
        decorations.close()
        fig.patch.set_alpha(1)
        ax.patch.set_alpha(1)
        for layer in layers:
            for artist in layer:
                artist.set_visible(True)
        fig.set_layout_engine(layout)
        return result

"""Numerics shared by the Workbench panels. UI distances are metres, ISS uses mm."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import qmc

from Raytracing.Emission import EmitField
from Raytracing.Raypath import RayPath
from Util.Analysis.PAEFL import LensPartitionFL
from Util.ColorPDF import ColorPDF, LAM_MIN, LAM_MAX
from Util.Globals import LambdaLines


def DefaultFields(lens, count=5):
    """Equally spaced meridional angles through the full-frame corner."""
    diagonal = float(lens.GetAoV(w=36, h=24)[2])
    return [(0.0, y) for y in np.linspace(0, diagonal, count)]


def ReferenceField(fields):
    return max(math.hypot(x, y) for x, y in fields)


def DefaultDistances(focus, count=5):
    """Absolute object distances for successive detector planes, in metres."""
    return [focus + 5 * (index - count // 2) for index in range(count)]


def Aberrations(lens, fields, objectDistance, higherOrder=0):
    """Use one circular pupil, angular field and conjugate for every W track."""
    settings = dict(referenceField=ReferenceField(fields), referenceFieldUnits="degrees",
                    wavelength=LambdaLines["d"], objectDistance=1000 * objectDistance,
                    pupilSemiDiameter=float(lens.entrancePupil.clearSemiDiameter))
    seidel = lens.ComputeSeidelCoefficients(**settings)
    higher = lens.ComputeHigherOrder(maxOrder=higherOrder, **settings) if higherOrder else None
    return seidel, higher


def Powers(lens, paraxial, grouped):
    """Power in dioptres, including the air spaces within each group transfer."""
    if grouped:
        return [1000 / float(f) for f in LensPartitionFL(lens)]
    return [1000 * (s.outgoingRI - s.incidentRI) * s.curvature
            for s in paraxial.surfaces]


def SeidelRows(lens, seidel, mode):
    if mode == "Group":
        return [seidel.SumSurfaces(g[0], g[-1]).AsDict() for g in lens.groups]
    if mode == "Surface":
        return [s.coefficients.AsDict() for s in seidel.surfaces]
    return [c.AsDict() for c in seidel.CumulativeCoefficients()]


@dataclass(frozen=True)
class Detector:
    """Offset and full square width in µm. Zero width selects automatic framing."""
    offset: float = 0
    pixels: int = 160
    region: float = 0
    exposure: float = 0


@dataclass
class SpotTrace:
    distances: tuple
    nominalZ: np.ndarray
    fields: tuple
    samples: int
    rows: list
    nominalWidth: float


@dataclass
class SpotGrid(SpotTrace):
    detector: Detector
    detectorZ: np.ndarray
    width: float  # Square detector crop in µm, common to every cell
    rms: np.ndarray
    images: np.ndarray


def AxialBundle(distance, targets):
    """Aim from a real object or toward a virtual one, always travelling forward."""
    rays = EmitField(0, 0, distance * 1000, targets)
    if distance < 0:
        # Extrapolate the line through each pupil sample back into object space.
        slopes = targets[:, :2] / (distance * 1000 + targets[:, 2:])
        directions = np.column_stack((slopes, np.ones(len(targets))))
        rays.SetDirection(directions / np.linalg.norm(directions, axis=1, keepdims=True),
                          transport=False)
        rays.SetPosition(targets - (targets[:, 2:] + 1000) * directions)
    return rays


def DetectorPlanes(lens, distances):
    """Locate the detectors with the same d-line reference at any sampling density."""
    targets = lens.entrancePupil.GetEvenSamplePoints(1024)
    path = RayPath()
    detector = {0: np.nan}
    for d in dict.fromkeys(distances):
        if d:
            rays, _, _ = lens.Propagate(AxialBundle(d, targets))
            # One transmitted ray cannot establish a point of convergence.
            detector[d] = (path.FindConvergingPoint(rays.Position(), rays.Direction())[2]
                           if len(rays.value) > 1 else np.nan)
    return np.array([detector[d] for d in distances])


def SpectralSamples(pupil, samples):
    """Repeatable, joint area and wavelength sampling over a circular pupil."""
    sequence = qmc.Sobol(3, seed=42)
    area, azimuth, spectral = sequence.random_base2((samples - 1).bit_length())[:samples].T
    r = np.sqrt(area)
    angle = 2 * np.pi * azimuth
    unit = np.column_stack((r * np.cos(angle), r * np.sin(angle), np.zeros(samples)))
    targets, keep = pupil.MapNormalizedSamples(unit)
    return targets[keep], LAM_MIN + (LAM_MAX - LAM_MIN) * spectral[keep]


def SpectralField(lens, field, focus, targets, wavelengths, pdf):
    """Return centred exit lines in µm and RGB energy for a white point source."""
    incident = EmitField(*field, focus * 1000, targets)
    incident.value[:, 6] = wavelengths
    # Apply the SpotGrid source's cos⁴ falloff by weighting instead of random rejection.
    incident.RadianceChange(incident.value[:, 5] ** 4)
    rays, _, _ = lens.Propagate(incident)
    if rays.IsNoneType():
        return None

    # Uniform spectral sampling lets each ray contribute to all three overlapping
    # ColorPDF bands. Fresnel transmission and vignetting are already in the batch.
    wl = rays.Wavelength()
    rgb = np.column_stack([pdf.SpectralResponse(wl, np.full(len(wl), channel))
                           for channel in range(3)])
    rgb *= rays.PolarizedRadiance()[:, None] / len(targets)
    energy = rgb.sum(axis=1)
    p, v = rays.Position(), rays.Direction()
    slope = v[:, :2] / v[:, 2:]
    intercept = p[:, :2] - p[:, 2:] * slope
    # A centroid moves linearly with detector Z. Centre the bundle once, across
    # all colours, to preserve lateral chromatic displacement at every plane.
    intercept -= np.average(intercept, axis=0, weights=energy)
    slope -= np.average(slope, axis=0, weights=energy)
    return intercept * 1000, slope * 1000, rgb


def IntegrateSpot(xy, rgb, width, pixels=160):
    """Clip to the square detector before binning. The upper edge is exclusive."""
    ix, iy = np.floor((xy / width + .5) * pixels).astype(int).T
    inside = (ix >= 0) & (ix < pixels) & (iy >= 0) & (iy < pixels)
    pixel = iy[inside] * pixels + ix[inside]
    linear = np.column_stack([np.bincount(pixel, weights=c, minlength=pixels ** 2)
                              for c in rgb[inside].T]).reshape(pixels, pixels, 3)
    return gaussian_filter(linear, (.9, .9, 0))


def TraceSpots(lens, fields, focus, distances, samples=16384, detector=Detector()):
    """Trace one spectral batch per field and intersect it with every detector."""
    planes = DetectorPlanes(lens, distances)
    targets, wavelengths = SpectralSamples(lens.entrancePupil, samples)
    pdf = ColorPDF()
    rows = [SpectralField(lens, field, focus, targets, wavelengths, pdf) for field in fields]
    trace = SpotTrace(tuple(distances), planes, tuple(fields), samples, rows, AutoWidth(rows, planes))
    return ProjectSpots(trace, detector)


def AutoWidth(rows, planes):
    """Extremes of a straight ray over the sweep occur at the two outer planes."""
    assigned = planes[np.isfinite(planes)]
    width = .01
    if assigned.size:
        limits = assigned.min(), assigned.max()
        for row in rows:
            if row is not None:
                p, slope, _ = row
                for z in limits:
                    width = max(width, 2.25 * np.max(np.abs(p + z * slope)))
    return width


def ProjectSpots(trace, detector):
    """Move the detectors along +Z and rasterize the stored exit rays."""
    planes = trace.nominalZ + detector.offset / 1000
    assigned = np.flatnonzero(np.isfinite(planes))
    width = detector.region or (AutoWidth(trace.rows, planes) if detector.offset else trace.nominalWidth)
    pixels = detector.pixels
    # Keep the original exposure reference fixed while refocusing or cropping.
    gain = (pixels * trace.nominalWidth / width) ** 2 * 2 ** detector.exposure
    rms = np.full((len(trace.fields), len(trace.distances)), np.nan)
    images = np.zeros((*rms.shape, pixels, pixels, 3), dtype=np.uint8)
    for i, row in enumerate(trace.rows):
        if row is None:
            continue
        p, slope, rgb = row
        energy = rgb.sum(axis=1)
        for j in assigned:
            xy = p + planes[j] * slope
            rms[i, j] = np.sqrt(np.average(np.sum(xy ** 2, axis=1), weights=energy))
            light = IntegrateSpot(xy, rgb, width, pixels) * gain
            # One exposure and display curve for every field and detector.
            images[i, j] = 255 * (light / (light + .5)) ** (1 / 2.2)
    return SpotGrid(trace.distances, trace.nominalZ, trace.fields, trace.samples, trace.rows,
                    trace.nominalWidth, detector, planes, width, rms, images)

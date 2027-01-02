"""Numerics shared by the Workbench panels. UI distances are metres, ISS uses mm."""

from dataclasses import dataclass, field
import math

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import qmc

from ObjectSpace.Points import EMISSION_EQUALIZATION
from Raytracing.Emission import EmitField
from Raytracing.Raypath import RayPath
from Util.Analysis.PAEFL import LensPartitionFL
from Util.Analysis.Paraxial import SystemMatrix
from Util.ColorPDF import ColorPDF, LAM_MIN, LAM_MAX
from Util.DiaphragmSVG import SingleEndPinnedDiaphragm
from Util.Globals import Channels, LambdaLines


def DefaultFields(lens, count=5):
    """Equally spaced meridional angles from the full-frame corner to the axis."""
    diagonal = float(lens.GetAoV(w=36, h=24)[2])
    return [(0.0, y) for y in np.linspace(diagonal, 0, count)]


def ReferenceField(fields):
    return max(math.hypot(x, y) for x, y in fields)


DEFAULT_OFFSETS = (-.5, -.2, 0, 3.8, 48.8)


def SourceDistances(focus, offsets):
    """Signed distances from the first vertex, at the editor's millimetre precision."""
    return tuple(round(focus + offset, 3) for offset in offsets)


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
class Comparison:
    zonal: tuple
    sampleIds: list  # Per field, surviving launch indices in paraxial and geometric order


@dataclass
class SpotTrace:
    distances: tuple
    nominalZ: float
    fields: tuple
    samples: int
    rows: list
    nominalWidth: float
    comparison: Comparison | None = field(default=None, kw_only=True)


@dataclass
class SpotGrid(SpotTrace):
    detector: Detector
    detectorZ: float
    width: float  # Square detector crop in µm, common to every cell
    rms: np.ndarray
    images: np.ndarray
    shift: np.ndarray | None = None  # Geometric minus paraxial centroid in detector µm


def SourceBundle(field, distance, targets):
    """Aim from a real object or toward a virtual one, always travelling forward."""
    rays = EmitField(*field, distance * 1000, targets)
    if distance < 0:
        # Extrapolate the line through each pupil sample back into object space.
        slopes = (targets[:, :2] - rays.value[:, :2]) / (distance * 1000 + targets[:, 2:])
        directions = np.column_stack((slopes, np.ones(len(targets))))
        rays.SetDirection(directions / np.linalg.norm(directions, axis=1, keepdims=True),
                          transport=False)
        rays.SetPosition(targets - (targets[:, 2:] + 1000) * directions)
    return rays


def FitDiaphragm(lens, profile, blades):
    """Fit the imaging copy once. The analysis lens always stays circular."""
    iris = SingleEndPinnedDiaphragm(profile)
    iris.bladeCount = blades
    # Repeatable blade positions for comparisons across lenses and settings.
    iris.randRateMax = iris.randOffsetMax = 0
    lens.diaphragm = iris
    lens.SetAperture(lens.fNumber, maskOnly=True)


def DetectorPlane(lens, focus):
    """Fit the single detector at the chosen focus independently of the source grid."""
    pupil = lens.entrancePupil
    if pupil._alphaShape is None:
        targets = pupil.GetEvenSamplePoints(1024)
    else:
        # Keep the d-line focus fixed when F5 draws a fresh spectral sample.
        area, azimuth, _ = qmc.Sobol(3, seed=42).random_base2(10).T
        targets, keep = PupilTargets(pupil, area, azimuth)
        targets = targets[keep]
    rays, _, _ = lens.Propagate(EmitField(0, 0, focus * 1000, targets))
    return float(RayPath().FindConvergingPoint(rays.Position(), rays.Direction())[2])


def PupilTargets(pupil, area, azimuth):
    """Map two uniform coordinates into the opening and check the final mask."""
    mask = pupil._alphaShape
    if mask is None:
        r = np.sqrt(area)
        angle = 2 * np.pi * azimuth
        x, y = r * np.cos(angle), r * np.sin(angle)
    else:
        # Invert the mask's row and column area distributions. Sample within
        # each pixel, keeping the full ray budget even at very small apertures.
        if mask.ndim == 3:
            mask = mask[..., 0]
        height, width = mask.shape
        rows, columns = np.nonzero(mask)
        sizes = np.bincount(rows, minlength=height)
        starts = np.cumsum(sizes) - sizes
        target = area * len(rows)
        row = rows[target.astype(int)]
        along = azimuth * sizes[row]
        col = columns[starts[row] + along.astype(int)]
        x = 2 * (col + along % 1) / width - 1
        y = 1 - 2 * (row + (target - starts[row]) / sizes[row]) / height
    unit = np.column_stack((x, y, np.zeros(len(area))))
    return pupil.MapNormalizedSamples(unit)


def ZonalTargets(pupil, samples, zonal):
    """Draw a full ray budget between two normalized entrance-pupil heights."""
    inner, outer = zonal
    sampler = qmc.LatinHypercube(2)
    if pupil._alphaShape is None or (inner == 0 and outer == 1):
        area, azimuth = sampler.random(samples).T
        if inner or outer != 1:
            area = inner ** 2 + area * (outer ** 2 - inner ** 2)
        targets, keep = PupilTargets(pupil, area, azimuth)
        return targets[keep]

    # Sample the scaled opening directly, then exclude the inner blade outline.
    # Sampling the full reference disk would waste most rays when stopped down.
    targets = np.empty((samples, 3))
    filled = 0
    fraction = 1 - (inner / outer) ** 2
    while filled < samples:
        count = min(262144, math.ceil((samples - filled) / fraction))
        points, _ = PupilTargets(pupil, *sampler.random(count).T)
        points[:, :2] *= outer
        zone = pupil.FilterShapedZone(points, inner, outer)[:samples - filled]
        targets[filled:filled + len(zone)] = zone
        filled += len(zone)
    return targets


def SpectralSamples(pupil, samples, zonal=(0, 1)):
    """Sample a white point with the same equalized channel spectra as PointsSource."""
    targets = ZonalTargets(pupil, samples, zonal)

    # Split the accepted ray budget across the three channels. Each channel
    # gets its own shuffled quantiles for one white source, shared by the grid.
    pdf = ColorPDF(equalizationPower=EMISSION_EQUALIZATION)
    wavelengths = np.empty(len(targets))
    counts = []
    for channel in Channels:
        band = wavelengths[channel.value::3]
        counts.append(len(band))
        band[:] = pdf.SampleStratified(channel, np.zeros(len(band), dtype=int), np.array([len(band)]))

    # Each wavelength contributes to all three bands. Divide by the combined
    # sampling density to avoid applying the emission spectrum twice. Retain
    # the exposure scale of the previous uniform wavelength integral.
    density = np.interp(wavelengths, pdf._sampleGrid, counts @ pdf._pdf)
    rgb = np.column_stack([pdf.SpectralResponse(wavelengths, np.full(len(targets), c.value))
                           for c in Channels])
    rgb /= ((LAM_MAX - LAM_MIN) * density[:, None])
    return targets, wavelengths, rgb


def SpectralSource(field, distance, targets, wavelengths):
    """Attach the launch index so independent clipping preserves ray correspondence."""
    incident = SourceBundle(field, distance, targets)
    incident.value[:, 6] = wavelengths
    incident.AppendAOV(np.arange(len(targets)))
    # Apply the SpotGrid source's cos⁴ falloff by weighting instead of random rejection.
    incident.RadianceChange(incident.value[:, 5] ** 4)
    return incident


def ExitLines(rays, weights):
    """Return transverse exit lines in µm and RGB energy, indexed by launch sample."""
    if rays.IsNoneType():
        return None, np.empty(0, int)
    ids = rays.GetAoV()[:, 0].astype(int)
    rgb = weights[ids] * rays.PolarizedRadiance()[:, None]
    p, v = rays.Position(), rays.Direction()
    slope = v[:, :2] / v[:, 2:]
    intercept = p[:, :2] - p[:, 2:] * slope
    return (intercept * 1000, slope * 1000, rgb), ids


def CenterLines(reference):
    """Center around the energy centroid at every detector Z and return its line."""
    p, slope, rgb = reference
    energy = rgb.sum(axis=1)
    center = np.average(p, axis=0, weights=energy)
    tilt = np.average(slope, axis=0, weights=energy)
    p -= center
    slope -= tilt
    return center, tilt


def SpectralField(lens, field, distance, targets, wavelengths, weights):
    """Return centered geometric exit lines for a through-focus cell."""
    incident = SpectralSource(field, distance, targets, wavelengths)
    lines, _ = ExitLines(lens.Propagate(incident)[0], weights)
    if lines is not None:
        CenterLines(lines)
    return lines


def ParaxialChiefLine(lens, angle, distance, depth):
    """Unclipped pupil-center ray when no paraxial rays reach the detector."""
    wavelength = lens.ParaxialWavelength()
    matrix = SystemMatrix(lens.surfaces, wavelength, lens.env.RI(wavelength))
    slope = -np.tan(np.radians(angle)) * distance / (distance + depth / 1000)
    height, slope = matrix @ np.array([-depth * slope, slope])
    return (height - lens.totalAxialLength * slope) * 1000, slope * 1000


def IntegrateSpot(xy, rgb, width, pixels=160):
    """Clip to the square detector before binning. The upper edge is exclusive."""
    ix, iy = np.floor((xy / width + .5) * pixels).astype(int).T
    inside = (ix >= 0) & (ix < pixels) & (iy >= 0) & (iy < pixels)
    pixel = iy[inside] * pixels + ix[inside]
    linear = np.column_stack([np.bincount(pixel, weights=c, minlength=pixels ** 2)
                              for c in rgb[inside].T]).reshape(pixels, pixels, 3)
    return gaussian_filter(linear, (.9, .9, 0))


def TraceSpots(lens, fields, focus, distances, samples=16384, detector=Detector()):
    """Trace one point at every field and object distance onto a common detector."""
    targets, wavelengths, weights = SpectralSamples(lens.entrancePupil, samples)
    z = DetectorPlane(lens, focus)

    rows = [[SpectralField(lens, field, d, targets, wavelengths, weights) if d else None
             for d in distances] for field in fields]
    trace = SpotTrace(tuple(distances), z, tuple(fields), samples, rows, AutoWidth(rows, z))
    return ProjectSpots(trace, detector)


def TraceComparison(lens, fields, focus, distance, samples=16384, detector=Detector(), zonal=(0, 1)):
    """Compare corresponding paraxial and geometric rays at one Gaussian detector."""
    targets, wavelengths, weights = SpectralSamples(lens.entrancePupil, samples, zonal)
    z = float(lens.totalAxialLength + lens.ParaxialBFD(focus * 1000))
    matrices = lens.ParaxialSurfaceMatrices()
    rows = []
    comparison = Comparison(tuple(zonal), [])
    for angle in fields:
        if not distance:
            rows.append((None, None))
            comparison.sampleIds.append((np.empty(0, int), np.empty(0, int)))
            continue
        incident = SpectralSource(angle, distance, targets, wavelengths)
        ideal, paraxialIds = ExitLines(lens.PropagateParaxial(incident.Copy(), matrices), weights)
        real, geometricIds = ExitLines(lens.Propagate(incident)[0], weights)
        comparison.sampleIds.append((paraxialIds, geometricIds))
        if ideal is not None:
            center, tilt = CenterLines(ideal)
        elif real is not None:
            center, tilt = ParaxialChiefLine(lens, angle, distance, targets[0, 2])
        if real is not None:
            p, slope, _ = real
            p -= center
            slope -= tilt
        rows.append((ideal, real))
    trace = SpotTrace((distance,), z, tuple(fields), samples, rows, AutoWidth(rows, z),
                      comparison=comparison)
    return ProjectSpots(trace, detector)


def AutoWidth(rows, z):
    """Fit every transmitted spot at the common image plane."""
    width = .01
    for row in rows:
        for bundle in row:
            if bundle is not None:
                p, slope, _ = bundle
                width = max(width, 2.25 * np.max(np.abs(p + z * slope)))
    return width


def ProjectSpots(trace, detector):
    """Move the detector along +Z and rasterize each point's stored exit rays."""
    z = trace.nominalZ + detector.offset / 1000
    width = detector.region or (AutoWidth(trace.rows, z) if detector.offset else trace.nominalWidth)
    pixels = detector.pixels
    # Keep the original exposure reference fixed while refocusing or cropping.
    gain = (pixels * trace.nominalWidth / width) ** 2 * 2 ** detector.exposure
    rms = np.full((len(trace.fields), len(trace.rows[0])), np.nan)
    shift = np.full((len(trace.fields), 2), np.nan) if trace.comparison else None
    images = np.zeros((*rms.shape, pixels, pixels, 3), dtype=np.uint8)
    for i, row in enumerate(trace.rows):
        for j, bundle in enumerate(row):
            if bundle is None:
                continue
            p, slope, rgb = bundle
            energy = rgb.sum(axis=1)
            xy = p + z * slope
            local = xy
            if trace.comparison and j == 1:
                center = np.average(xy, axis=0, weights=energy)
                local = xy - center
                if row[0] is not None:
                    shift[i] = center
            rms[i, j] = np.sqrt(np.average(np.sum(local ** 2, axis=1), weights=energy))
            light = IntegrateSpot(xy, rgb, width, pixels) * gain
            # One exposure and display curve for every field and detector.
            images[i, j] = 255 * (light / (light + .5)) ** (1 / 2.2)
    return SpotGrid(trace.distances, trace.nominalZ, trace.fields, trace.samples, trace.rows,
                    trace.nominalWidth, detector, z, width, rms, images, shift,
                    comparison=trace.comparison)

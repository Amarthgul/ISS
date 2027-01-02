"""Workbench figures, independent of Qt window geometry."""

import numpy as np
from matplotlib import ticker
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from matplotlib.transforms import ScaledTranslation

from Surfaces.Surface import CurvatureType
from Util.Analysis import SurfaceData as SD
from Util.Analysis.SurfaceDataConfigs import SurfaceDataType
from .Optics import Powers, SeidelRows


INK = "#183348"
TEAL = "#00796f"
MUTED = "#536e80"
GRID = "#dce6eb"
BLUE = "#326da4"
ORANGE = "#bb562d"


def Heading(figure, title, caption, ink=INK, muted=MUTED):
    for text, dy, size, weight, color in [(title, .12, 11, "bold", ink),
                                          (caption, .35, 8.5, "normal", muted)]:
        transform = figure.transFigure + ScaledTranslation(0, -dy, figure.dpi_scale_trans)
        figure.text(.045, 1, text, fontsize=size, weight=weight, color=color, va="top",
                    transform=transform)


def Profile(surface):
    z, r = SD._SurfaceProfile(surface)
    if surface.cType == CurvatureType.EvenAspheric:
        z = float(surface.cumulativeThickness) + surface._SagAsphereVec(r)
    return z, r


def LensLayout(ax, lens, pupils, planes, marginal):
    """Meridional section with the actual even-asphere sag and working pupils."""
    height = SD._LayoutHeight(lens)
    for front, rear in SD._LensElements(lens):
        if CurvatureType.EvenAspheric in (front.cType, rear.cType):
            z1, r1 = Profile(front)
            z2, r2 = Profile(rear)
            z, r = np.r_[z1, z2[::-1]], np.r_[r1, r2[::-1]]
        else:
            z, r = SD._ElementPolygon(front, rear)
        ax.fill(z, r, facecolor="#c8e7f2", edgecolor="#375f77", lw=1)
    stop = lens.surfaces[lens.stopIndex]
    ax.vlines(float(stop.cumulativeThickness), float(stop.clearSemiDiameter),
              height * 1.08, color=INK, lw=3)
    focus = SD._LensFocalPoint(lens)
    if marginal:
        points, focus, _ = SD._MarginalRayLayoutData(lens)
        if focus:
            points.append(focus)
        ax.plot(*zip(*points), color=ORANGE, lw=1.35)
    if pupils:
        SD._DrawPupil(ax, lens.entrancePupil, height, False, "EP", "#bb4346")
        SD._DrawPupil(ax, lens.exitPupil, height, False, "XP", TEAL)
    if planes:
        for plane, name, color in [(lens.frontPrincipalPlane, "H", "#8366aa"),
                                   (lens.rearPrincipalPlane, "H′", BLUE)]:
            z = float(plane.GetInnerZ())
            ax.vlines(z, 0, height, color=color, ls="--", lw=1)
            ax.text(z, height * 1.06, name, ha="center", color=color, fontsize=9)
    ax.axhline(0, color=INK, lw=.8)
    ax.set_ylim(-.04 * height, 1.24 * height)
    ax.set_ylabel("Height\nmm")
    ax.set_aspect("equal", adjustable="box")
    return focus


def Lens3D(figure, lens, pupils):
    """Revolve the same meridional profiles in a local, rotatable 3D viewport."""
    figure.subplots_adjust(left=.07, right=.89, top=.87, bottom=.08)
    ax = figure.add_subplot(projection="3d", proj_type="ortho")
    angle = np.linspace(0, 2 * np.pi, 65)
    c, s = np.cos(angle), np.sin(angle)

    def mesh(z, r, color, alpha):
        x, y = np.outer(r, c), np.outer(r, s)
        ax.plot_surface(np.broadcast_to(np.array(z)[:, None], x.shape), x, y,
                        color=color, alpha=alpha, linewidth=0, shade=True)
        ax.plot(np.full_like(c, z[-1]), x[-1], y[-1], color=color, lw=.7)

    for surface in lens.surfaces:
        if not surface.stopOnly:
            mesh(*Profile(surface), BLUE, .23)
    for (z1, r1), (z2, r2) in SD._BoundarySegments(lens.surfaces):
        mesh([z1, z2], [r1, r2], INK, .28)
    stop = lens.surfaces[lens.stopIndex]
    mesh([float(stop.cumulativeThickness)] * 2,
         [float(stop.clearSemiDiameter), SD._LayoutHeight(lens)], INK, .6)
    if pupils:
        for pupil, color in [(lens.entrancePupil, ORANGE), (lens.exitPupil, TEAL)]:
            mesh([float(pupil.vertex[2])] * 2, [0, float(pupil.clearSemiDiameter)], color, .36)
    ax.set_box_aspect([np.ptp(bounds) for bounds in (ax.get_xlim(), ax.get_ylim(), ax.get_zlim())])
    ax.set(xlabel="Z (mm)", ylabel="X (mm)", zlabel="Y (mm)")
    ax.view_init(elev=16, azim=-68)
    ax.tick_params(labelsize=8)


def Tracks(lens, seidel, higher, grouped, mode, keys):
    """Track labels, inclusive surface ranges, values and display colours."""
    surfaces = [(i, i) for i in range(len(lens.surfaces))]
    groups = [(g[0], g[-1]) for g in lens.groups]
    power = Powers(lens, seidel.seidel.paraxial, grouped)
    yield "Group" if grouped else "Surface", "P (D)", groups if grouped else surfaces, power, BLUE

    if higher:
        rows = [c.AsDict() for c in higher.CumulativeWavefrontCoefficients()]
    else:
        rows = SeidelRows(lens, seidel, mode)
    for key in keys:
        color = SD._WavefrontTracks[SurfaceDataType[key]][1]
        yield key, "µm", groups if mode == "Group" else surfaces, [1000 * r[key] for r in rows], color


def Prescription(figure, lens, tracks, pupils, planes, marginal):
    """Shared x coordinates even when resizing a dock changes the layout aspect."""
    vertices = SD._SurfaceVertices(lens)
    axes = figure.subplots(len(tracks) + 1, 1, sharex=True,
                           gridspec_kw={"height_ratios": [2.4] + [1] * len(tracks)})
    figure.subplots_adjust(left=.17, right=.965, hspace=.30)
    focus = LensLayout(axes[0], lens, pupils, planes, marginal)
    left, right = axes[0].dataLim.intervalx
    end = max(right, focus[0] if focus else vertices[-1],
              vertices[-1] + .06 * float(lens.totalAxialLength))
    pad = (end - left) * .025
    ends = vertices[1:] + [end]
    axes[0].set_xlim(left - pad, end + pad)
    for ax, (label, unit, ranges, values, color) in zip(axes[1:], tracks):
        starts = [vertices[a] for a, _ in ranges]
        widths = [(ends[b] if a == b else vertices[b]) - vertices[a] for a, b in ranges]
        ax.bar(starts, values, width=widths, align="edge", color=color, alpha=.77,
               edgecolor="white", linewidth=.5)
        ax.axhline(0, lw=.7, color=MUTED)
        ax.set_ylabel(f"{label}\n{unit}")
        ax.margins(y=.17)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(3, min_n_ticks=2))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, pos: f"{v:.3g}"))
    for ax in axes:
        ax.tick_params(labelsize=7.5, length=0, colors=MUTED)
        ax.yaxis.label.set(color=INK, fontsize=8, rotation=0, ha="right", va="center")
        ax.yaxis.set_label_coords(-.099, .5)
        ax.spines[:].set_visible(False)
        for z in vertices:
            ax.axvline(z, color=GRID, lw=.75, zorder=0)
    labels = []
    previous = -np.inf
    stagger = False
    for i, z in enumerate(vertices):
        stagger = not stagger and z - previous < (end - left) * .035
        labels.append(("\n" if stagger else "") + str(i + 1))
        previous = z
    axes[-1].set_xticks(vertices, labels)
    axes[-1].set_xlabel("Surface at vertex", fontsize=8, color=MUTED)
    SD._AlignTrackWidths(axes)
    return vertices, ends


def Aperture(figure, lens, label):
    """Draw the imaging mask in the nominal pupil frame."""
    diameter = float(lens.entrancePupil.GetMaxPupilSize())
    mask = lens.surfaces[lens.stopIndex].apertureShape
    ratio = float(lens.fNumberNominal / lens.fNumber)
    figure.set_facecolor(INK)
    ax = figure.add_axes([.04, .04, .92, .92], aspect="equal")
    ax.set_axis_off()
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.53, 1.53)
    dark, light = "#0a1926", "#f4fcff"
    if mask is None:
        ax.add_patch(Circle((0, 0), 1, color=dark))
        ax.add_patch(Circle((0, 0), ratio, color=light))
        area = ratio ** 2
    else:
        im = ax.imshow(mask, extent=(-1, 1, -1, 1), origin="upper",
                       cmap=ListedColormap([dark, light]), interpolation="antialiased")
        im.set_clip_path(Circle((0, 0), 1, transform=ax.transData))
        area = mask.mean() * 4 / np.pi
    ax.add_patch(Circle((0, 0), 1, fill=False, edgecolor="#69cfc0", lw=1.3))
    for y, text, size, color in (
            (1.36, f"Entrance pupil   ·   f/{float(lens.fNumber):.3f}", 9, "white"),
            (1.15, label, 8, "#9fe1d7"),
            (-1.16, f"{area:.1%} open", 9, "white"),
            (-1.38, f"Max Ø {diameter:.2f} mm   ·   f/{lens.fNumberNominal:.3f}", 8, "#9fe1d7")):
        ax.text(0, y, text, color=color, ha="center", va="center", fontsize=size)


def Spots(figure, grid, title, focus, iris="", interpolation="bilinear"):
    """Show through-focus columns or paired traces on a single physical scale."""
    figure.set_facecolor("black")
    gray = "#bcc4cc"
    detector = grid.detector
    source = f"Focus {focus:g} m   /   380–780 nm   /   {grid.samples:,} rays per point"
    if grid.comparison:
        inner, outer = grid.comparison.zonal
        iris += f"   /   Zone {inner:g}–{outer:g}"
        source = (f"Gaussian focus {focus:g} m  /  Object {grid.distances[0]:g} m"
                  f"  /  380–780 nm  /  {grid.samples:,} rays")
    caption = (f"{iris}\n{source}\n"
               f"Detector {detector.offset:+g} µm   /   {detector.pixels} × {detector.pixels} px"
               f"   /   {grid.width:.2f} µm wide   /   {detector.exposure:+g} EV")
    Heading(figure, title, caption, "white", gray)
    nrows, ncols = grid.rms.shape
    ax = figure.add_axes([.04, .035, .92, .85])
    ax.set_xlim(-1.06, ncols + 1.06 if grid.comparison else ncols)
    ax.set_ylim(-.52, nrows + .74)
    ax.set_axis_off()
    if grid.comparison:
        for j, label in enumerate(("Paraxial", "Geometric")):
            ax.text(j + .5, nrows + .16, label, ha="center", color="white", fontsize=9)
        ax.text(2.1, nrows + .16, "ΔX →\nΔY ↑ (µm)", color=gray, fontsize=8)
    else:
        ax.text(-.1, nrows + .43, "From lens", ha="right", color=gray, fontsize=8)
        ax.text(-.1, nrows + .13, "Δ focus", ha="right", color=gray, fontsize=8)
        for j, distance in enumerate(grid.distances):
            ax.text(j + .5, nrows + .43, f"{distance:g} m", ha="center", color="white", fontsize=9)
            ax.text(j + .5, nrows + .13, f"{distance - focus:+g} m", ha="center", color=gray, fontsize=8)
    for i, (x, y) in enumerate(grid.fields):
        bottom = nrows - i - 1
        ax.text(-.1, bottom + .5, f"{x:.2f}\n{y:.2f}", ha="right", va="center",
                color=gray, fontsize=8)
        if grid.comparison:
            dx, dy = grid.shift[i]
            label = f"{dx:+.2f}\n{-dy:+.2f}" if np.isfinite(dx) else "—"
            ax.text(2.1, bottom + .5, label, va="center", color=gray, fontsize=8)
        for j, image in enumerate(grid.images[i]):
            # Positive object Y images at negative detector Y. Show it at the top.
            ax.imshow(image, extent=(j, j + 1, bottom, bottom + 1),
                      origin="upper", interpolation=interpolation)
    ax.vlines(range(ncols + 1), 0, nrows, color="#303438", lw=.65)
    ax.hlines(range(nrows + 1), 0, ncols, color="#303438", lw=.65)
    if grid.comparison:
        # Mark the common origin at the cell edges without covering faint rays.
        for x in (.5, 1.5):
            ax.plot([x] * (nrows + 1), range(nrows + 1), "|", color=gray, ms=5)
        for y in np.arange(nrows) + .5:
            ax.plot([0, 1, 2], [y] * 3, "_", color=gray, ms=5)
    ax.plot([0, .5], [-.24, -.24], color="white", lw=1.5)
    ax.text(.58, -.24, f"{grid.width / 2:.2f} µm", va="center", color=gray, fontsize=8)
    ax.text(-.1, -.24, "X°, Y°", ha="right", va="center", color=gray, fontsize=8)
    for label in ax.texts:
        label.set_clip_on(True)


def SaveSpots(path, grid, title, focus, iris=""):
    """One inch per detector at its native pixel density, independent of dock size."""
    rows, columns = grid.rms.shape
    width, height = max(5.5, columns + 1.4), rows + 2.25
    pixels = grid.detector.pixels
    figure = Figure(figsize=(width, height), dpi=pixels, facecolor="black")
    Spots(figure, grid, title, focus, iris, interpolation="none")
    ax = figure.axes[0]
    spanX, spanY = np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim())
    ax.set_position([.5 * (1 - spanX / width), .1 / height, spanX / width, spanY / height])
    figure.savefig(path, dpi=pixels)

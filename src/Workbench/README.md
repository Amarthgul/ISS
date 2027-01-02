# ISS Lens Workbench

Launch from the ISS repository root in the project's Python environment with PyQt5 installed.

```powershell
python src/Workbench
```

This desktop tool uses PyQt5, Matplotlib and the NumPy backend. It opens the Helios-44 wide open with the aberration object at infinity and spot focus at 1.2 m.

## Studying a lens

- Pick a prescription from `resources/Zmx` or use **File → Open lens** (Ctrl+O). **File default** uses the original DISZ values. Numbered entries apply THIC configurations. Loading a lens or switching configurations resets the aperture to the working maximum and regenerates the fields.
- **Fields** lists signed X and Y angles in degrees. Edit the cells directly. Use + to add a field and − to remove the selected row. The default Y values run from the 36 × 24 mm corner half-angle down to zero in four equal steps. Spots follow the table order, including custom fields. The largest Euclidean magnitude of the angle pairs is the reference for all aberrations.
- **Object (m)** sets the aberration conjugate. Zero selects infinity. All tracks use the circular working pupil, the same reference field in ISS angular units and the d line at 587.56 nm. Spot focus does not add detector defocus to these coefficients.
- Use the first selector to switch between surface and group power in dioptres. The second selects cumulative Seidel wavefront coefficients, individual surface contributions, group contributions or cumulative optical-path wavefronts. **Tracks** selects coefficients in µm. Higher orders are available for spherical and plane prescriptions. Cumulative optical-path W uses each partial system's Gaussian reference.
- Hover over a bar to highlight its axial span and read the value. **Layout** controls pupils, principal planes and the marginal ray. **3D** (Ctrl+3) switches to a rotatable view.
- **Analysis → Prescription data** displays `Lens.GetInfo()`. **Analysis → Surface data** displays `Lens.SurfaceReport()`. Both open on request as read-only snapshots. Select the menu item again to refresh the report for the current lens and configuration.
- Drag a panel by its title to dock, float or tab it. **Window** reopens panels and resets the layout. Dock positions persist on close. **Save image** exports the plotted figure to PNG, SVG or PDF. **Copy** puts an image on the clipboard.

## Aperture and blades

Open the **Aperture** tab beside **Lens settings**, or press **Ctrl+D**. Drag its title to keep the preview visible in a separate window.

- **Physical max** is the widest opening supported by the traced prescription. It stays fixed until you load another lens or configuration.
- **Nominal max** starts at the physical limit. Use it to specify the lens's rated maximum aperture, for example f/2 on the Helios-44. **Reset max** restores the physical limit.
- **Working** and **Aperture** in Lens settings control the same f-number. **Wide open** returns to the nominal maximum. When you edit the nominal maximum, an open lens follows it. A stopped-down lens keeps its setting within the new range.
- **Profile** lists the `diaphragm*.svg` files in `resources`. The default is eight blades using `diaphragmL.svg`. Choose **Circular** for a circular stop at any working f-number. The long profile needs at least six blades to close without gaps. The other supplied profiles allow five. Blade positions are repeatable, with manufacturing jitter disabled.

The teal ring marks the nominal opening. The white area shows the light admitted by the pupil. At the nominal maximum the opening is circular. At higher working f-numbers the blades rotate to match the requested area. For example, f/4 with an f/2 nominal maximum opens about 25% of the reference area.

The layout and aberrations use the circular working pupil. **Update spots** (F5) uses the fitted opening for pupil sampling and clipping at the physical stop. You can press F5 while the fit is running. The trace waits for the selected mask. **Save image** and **Copy** in the aperture panel export the preview.

## Through focus

**Spot focus (m)** sets the object distance used to focus one detector for the entire grid. Each column places point sources at a different distance, one per field. **Update spots** (F5) calculates a new grid. Until then the previous plot and its export retain their original labels. Changing **Object (m)** has no effect on spots.

**Columns** edits the number of columns and their offsets from focus. The distance from the first lens vertex is the focus distance plus the offset. The default grid has five fields and five columns for 25 source points.

| Column | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Offset from focus (m) | −0.5 | −0.2 | 0 | +3.8 | +48.8 |
| From lens at 1.2 m focus (m) | 0.7 | 1 | 1.2 | 5 | 50 |

Offsets stay fixed when the focus changes. Zero offset follows focus. A negative distance **from the lens** represents a virtual object with converging incident rays. A distance of zero from the lens leaves the column blank. **Reset to defaults** restores the five offsets above.

**Rays / point** selects 2,048 to 131,072 incident rays per source. Start with 16,384 and increase the count to resolve faint colour fringes. Manual updates run in the background using a snapshot of the lens settings. Hover over any cell to read its energy-weighted RMS radius in µm in the footer.

Each **Update spots** draws a fresh randomized Latin hypercube sample across the open pupil and checks it against the mask. The d-line focus fit uses a separate fixed sample so the detector stays in place across updates.

The white source uses the same `EMISSION_EQUALIZATION` setting as `PointsSource`. The Workbench divides **Rays / point** as evenly as possible among the three `ColorPDF` distributions over 380–780 nm. Each band gets a shuffled, stratified set of wavelengths. Each source traces its own bundle using the same targets and wavelengths for comparison across the grid.

Each transmitted ray contributes to all three overlapping RGB responses. The weights account for how often each wavelength is sampled, preserving the exposure scale while filling dips between bands. The trace also accounts for cosine-fourth falloff and transmitted power.

### Inspecting spots

The highest default field appears at the top. Each spot is flipped vertically from detector coordinates so that positive object Y points upward.

- Scroll over a spot to zoom around the pointer, up to 32×. Drag with the left mouse button to pan.
- Double-click the diagram or click **Fit** to see the full grid.
- Zooming and panning use the existing image. Detector edits and updates retain the view when the grid dimensions stay the same. **Copy** captures the current view. **Save image** always exports the full grid.

### Detector controls

The four controls under **Update spots** immediately reproject the displayed trace. If lens or field settings have changed, press F5 to trace those changes. The plot and its export show the applied detector settings.

| Control | Default | Effect |
|---|---|---|
| Offset (µm) | 0 | Shifts the common detector from its nominal plane. Positive values move away from the lens, negative values toward it. The source points stay fixed. |
| Pixels / side | 160 | Sets the number of detector pixels along each side of every square cell, from 16 to 1,024. Increasing the ray count can reduce noise at higher resolutions. |
| Region (µm) | Auto | Sets the full physical width of each square around its energy centroid. A smaller width magnifies and crops the spot. Enter 0 to fit all spots automatically. |
| Exposure (EV) | 0 | Adds exposure compensation before display compression. +1 doubles linear light and −1 halves it. Fractional stops are supported. |

For focus comparisons, set a fixed region and adjust **Offset** while hovering over the field of interest. For example, a 320 µm region at 160 pixels per side gives 2 µm per pixel. The RMS radius uses all transmitted rays before cropping, smoothing or exposure compensation. Each cell has one energy centroid shared by all colours. Fully vignetted fields remain black.

**Save image** uses **Pixels / side** for each spot independently of the dock size. Including labels and margins, the default grid saves as a 1,024 × 1,160 PNG at 160 pixels per side or 3,276 × 3,712 at 512 pixels per side.

## Spot comparison

Open **Analysis → Spot comparison** (F6). The new dock starts on the column closest to focus. Select a different **Column** to trace that object distance immediately. **Columns…** edits the same offsets as Through focus. Each field in Lens settings gets a row with **Paraxial** on the left and **Geometric** on the right.

Both paths use the Gaussian detector plane at **Spot focus**, as in `DualSystem.RenderParaxial`. The usual Through focus grid uses a geometric best-focus plane. At zero offset with the object at focus, a transmitted paraxial spot is a point. Choose a defocused column to compare the shapes of the two spots.

- Set **Inner height** and **Outer height** between 0 and 1. The default 0–1 uses the whole pupil. A zone of 0.6–0.9 samples between 60% and 90% of the current pupil radius or scaled blade outline. Click **Compare spots** or press F6 after editing the zone, lens, aperture, fields or ray count.
- Each pair starts with identical pupil samples, wavelengths and source weights. The geometric path includes dispersion. The paraxial path uses the lens's reference wavelength for refraction. Each path clips rays independently and retains the original sample indices.
- The edge marks indicate the paraxial energy centroid in both cells. **ΔX** and **ΔY** give the geometric centroid's displacement in µm, positive to the right and up. Hover for the RMS radius about each spot's own centroid. If no paraxial rays survive, the unclipped paraxial pupil-center ray sets the origin and the shift is unavailable.
- **Offset** moves both detectors together and follows the paraxial centroid without retracing. **Region** sets one width for all cells. Auto includes the geometric displacement. The comparison has its own detector settings, zoom, **Copy** and **Save image**.

## Scope and tests

The Workbench targets centered, converging STANDARD and EVENASPH refractive prescriptions supported by ISS. A failed lens load leaves the current study open. Scene rendering is outside this version.

```powershell
python src/Workbench/test_workbench.py -v
```

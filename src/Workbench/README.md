# ISS Lens Workbench

Launch from the ISS repository root in the project's Python environment with PyQt5 installed.

```powershell
python src/Workbench
```

This desktop tool uses PyQt5, Matplotlib and the NumPy backend. It opens the Helios-44 wide open with the aberration object at infinity and spot focus at 15 m.

## Studying a lens

- Pick a prescription from `resources/Zmx` or use **File → Open lens** (Ctrl+O). **File default** uses the original DISZ values. Numbered entries apply THIC configurations. Loading a lens or switching configurations resets the aperture to the working maximum and regenerates the fields.
- **Fields** lists signed X and Y angles in degrees. Edit the cells directly. Use + to add a field and − to remove the selected row. The default Y values run from zero to the 36 × 24 mm corner half-angle in four equal steps. The largest Euclidean magnitude of the angle pairs is the reference for all aberrations.
- **Object (m)** sets the aberration conjugate. Zero selects infinity. All tracks use the circular working pupil, the same reference field in ISS angular units and the d line at 587.56 nm. Spot focus does not add detector defocus to these coefficients.
- Use the first selector to switch between surface and group power in dioptres. The second selects cumulative Seidel wavefront coefficients, individual surface contributions, group contributions or cumulative optical-path wavefronts. **Tracks** selects coefficients in µm. Higher orders are available for spherical and plane prescriptions. Cumulative optical-path W uses each partial system's Gaussian reference.
- Hover over a bar to highlight its axial span and read the value. **Layout** controls pupils, principal planes and the marginal ray. **3D** (Ctrl+3) switches to a rotatable view.
- Drag a panel by its title to dock, float or tab it. **Window** reopens panels and resets the layout. Dock positions persist on close. **Save image** exports the plotted figure to PNG, SVG or PDF. **Copy** puts an image on the clipboard.

## Through focus

**Spot focus (m)** is the physical source distance for all fields. **Update spots** (F5) calculates a new grid. Until then the previous plot and its export retain their original labels. Changing **Object (m)** has no effect on spots.

**Columns** edits the number of detector planes and their signed object conjugates in metres, measured from the first vertex. Defaults follow the focus setting at −10, −5, 0, +5 and +10 m offsets. Changing the count resets the spacing. Custom values stay fixed as focus changes, except that a middle column set to the focus distance follows focus.

For example, at 3 m focus the five conjugates are −7, −2, 3, 8 and 13 m. Negative distances represent virtual axial objects. An incident converging bundle defines each virtual object's best detector position. Zero leaves a blank column.

**Rays / field** selects 2,048 to 131,072 incident rays per field. Start with 16,384 and increase the count to resolve faint colour fringes. Manual updates run in the background using a snapshot of the lens settings. Hover over any cell to read its energy-weighted RMS radius in µm in the footer.

The prescription stays fixed. The ISS d-line axial convergence fit locates the detectors independently of the spectral sample count. Each field uses one repeatable Sobol sequence covering circular pupil area and wavelength (380–780 nm). The same exiting bundle intersects every detector. The white source uses cosine-fourth falloff and transmitted power, weighted by the three ISS `ColorPDF` responses.

### Detector controls

The four controls under **Update spots** immediately reproject the displayed trace. If lens or field settings have changed, press F5 to trace those changes. The plot and its export show the applied detector settings.

| Control | Default | Effect |
|---|---|---|
| Offset (µm) | 0 | Shifts every detector from its own nominal plane. Positive values move away from the lens, negative values toward it. The object conjugates stay fixed. |
| Pixels / side | 160 | Sets the number of detector pixels along each side of every square cell, from 16 to 1,024. Increasing the ray count can reduce noise at higher resolutions. |
| Region (µm) | Auto | Sets the full physical width of each square around its energy centroid. A smaller width magnifies and crops the spot. Enter 0 to fit all spots automatically. |
| Exposure (EV) | 0 | Adds exposure compensation before display compression. +1 doubles linear light and −1 halves it. Fractional stops are supported. |

For focus comparisons, set a fixed region and adjust **Offset** while hovering over the field of interest. For example, a 320 µm region at 160 pixels per side gives 2 µm per pixel. The RMS radius uses all transmitted rays before cropping, smoothing or exposure compensation. Each cell has one energy centroid shared by all colours. Unassigned planes and fully vignetted fields remain black.

## Scope and tests

The Workbench targets centered, converging STANDARD and EVENASPH refractive prescriptions supported by ISS. A failed lens load leaves the current study open. Scene rendering and blade-shaped diaphragms are outside this version.

```powershell
python src/Workbench/test_workbench.py -v
```

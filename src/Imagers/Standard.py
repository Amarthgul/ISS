import enum

import matplotlib.pyplot as plt
from enum import Enum

from Surfaces.Surface import FieldStopType, Surface
from Raytracing.Polarization import TransportCoherency
from Util.Backend import backend as bd
from Util.Backend import backend_name
from Util.PltPlot import Reset2D, DrawPlane
from Util.Globals import INFINITY, ZERO, ONE, TWO, Axis, OUTPUT_TYPE, COLOR_PDF
from Util.ColorWavelength import WavelengthToRGB
from Util.ImageIO import SaveAsEXR
from Util.Misc import PointsInTriangle, NumpyConversion


class AOVSchema(Enum):
    ADD = 0
    AVERAGE = 1


class StdImager(Surface):
    """
    Standard virtual imager with no optical effect. 
    """
    def __init__(self, bfd = 42, w = 36, h = 24, horiPx = 1920):

        # Raduis is infinity, no thickness, clear semi-diameter is infinity
        super().__init__(INFINITY, ZERO, INFINITY)

        self.fType = FieldStopType.Rectangular

        #self.rayBatch = None 
        self.BFD = bfd  # Back focal distance. Sensor distance from last element's vertex 
        
        self.width = bd.array(w)          # Physical size in mm
        self.height = bd.array(h)         # Physical size in mm    

        self.horizontalPx = horiPx  # Unitless int 
        self.verticalPx = None      # Unitless int 

        """Points representing the 4 corners of the rectangular field stop"""
        self.gatePoints = None

        self.rayPath = None 

        self.image = None
        self.Q = None
        self.U = None
        self.AoLP = None
        self.DoLP = None

        """When enabled, grain will be added in the image instead of being an optional pass"""
        self.buildInGrain = False


        self._AOVSchemen = None
        self._AOVAverageCounts = None


        # If gate points are not set, then assume it is flat and perpendicular to the optical axis, then use the 2 following properties to calculate the gate points
        self._lensLength = 0 # Length of the lens in front of the imager
        self._zPos = 0
        self._detectorShift = None

        self._Start()


    def _Start(self):
        if (self.verticalPx is None):
            # If vertical pixel is not set, calculate it from aspect ratio
            self.verticalPx = int((self.height / self.width ) * self.horizontalPx)

        
    def SetLensLength(self, length):
        """
        Set the length of the lens from first vertex to the last vertex, this info is used to calculate the cumulative thickness of the imager z position. 

        :param length: length of the lens. 
        """
        self._lensLength = length

        self.Update()


    def Update(self):
        """
        This should be called last.
        """
        self._zPos = self._lensLength + self.BFD

        if (self.gatePoints is None):
            self.gatePoints = bd.array([
                [self.width / 2, self.height / 2, self._zPos],
                [-self.width / 2, self.height / 2, self._zPos],
                [-self.width / 2, -self.height / 2, self._zPos],
                [self.width / 2, -self.height / 2, self._zPos]])

        self.frontVertex = bd.array([ZERO, ZERO, self._zPos])
        if self._inverseTransform is not None:
            self._CenterTransform()


    def LocalTransform(self, translation=bd.array([0, 0, 0]), rotation=bd.array([0, 0, 0])):
        """Rotate about the detector center in XYZ degrees, then shift in world mm."""
        super().LocalTransform(translation, rotation)
        self._detectorShift = translation.copy()
        self._CenterTransform()


    def _CenterTransform(self):
        # Keep the detector-local plane at z = _zPos as focus changes.
        center = bd.array([ZERO, ZERO, self._zPos])
        rotation = self._forwardTransform[:3, :3]
        offset = self._detectorShift + (center - rotation @ center)
        self._forwardTransform[:3, 3] = offset
        self._inverseTransform[:3, 3] = -rotation.T @ offset


    def SetBFD(self, BFD):
        self.BFD = BFD


    def IntersectRays(self, raybatch):
        """Leave hits in detector coordinates for pixel and polarization integration."""
        if self._inverseTransform is not None:
            raybatch.Transform(self._inverseTransform)
        intersections, _tir, _vig = self.Intersection(raybatch)
        raybatch.Mask(~_vig)
        raybatch.SetPosition(intersections)
        

        return raybatch, _tir, _vig


    def IntegralRays(self, raybatch, baseImg=None, overExpNoiseRemoval=12, polarized=True):
        """Intersect incoming rays with the imager and integrate the resulting hits."""

        return self.IntegralHits(self.DetectorHits(raybatch), baseImg, overExpNoiseRemoval, polarized)


    def DetectorHits(self, raybatch):
        """Return the physical detector hits used for charge deposition."""
        return self.IntersectRays(raybatch)[0]

    def IntersectParaxial(self, raybatch):
        """Intersect the ideal detector plane, using the IntersectRays return convention."""
        return StdImager.IntersectRays(self, raybatch)


    def IntegralPolarization(self, raybatch, calculateDerived=True):
        """Intersect rays and return RGB Stokes I; store Q, U, AoLP and DoLP.

        All maps have shape (horizontalPx, verticalPx, 3). Each call replaces
        the polarization maps. Like IntegralRays, intersection mutates raybatch.
        The ideal detector uses minimal-rotation transport to +Z, preserving
        power and defining Q along detector X/Y and positive U at +45 degrees.
        This is a ray-transport approximation, not an oblique analyzer model.

        AoLP is in radians modulo pi. Dark channels have NaN AoLP/DoLP;
        illuminated channels with zero linear polarization have NaN AoLP.
        Set calculateDerived=False to integrate only I/Q/U and clear AoLP/DoLP
        to None, deferring their calculation until render accumulation ends.
        RGB weights follow COLOR_PDF. Derived maps pass through FilterAoLP
        and FilterDoLP. No outlier pruning, AOV integration, or other sensor
        effects are applied; self.image is unchanged.
        """
        raybatch, _tir, _vig = self.IntersectRays(raybatch)

        pxPitch = self.width / self.horizontalPx
        pxOffset = bd.array([self.horizontalPx / 2, self.verticalPx / 2])
        rayPos = bd.floor(raybatch.Position()[:, :2] / pxPitch + pxOffset).astype(int)
        hit = bd.isclose(raybatch.value[:, 2], self._zPos)
        hit &= ((rayPos[:, 0] >= 0) & (rayPos[:, 0] < self.horizontalPx)
                & (rayPos[:, 1] >= 0) & (rayPos[:, 1] < self.verticalPx))
        rayPos = rayPos[hit]
        direction = raybatch.Direction()[hit]
        detectorDirection = bd.zeros_like(direction)
        detectorDirection[:, 2] = 1
        a, b, c = TransportCoherency(
            raybatch.RadianceTerms()[hit], direction, detectorDirection).T
        stokes = bd.stack((a + c, a - c, 2 * b), axis=1)
        grids = bd.zeros((self.horizontalPx, self.verticalPx, 3, 3))

        if COLOR_PDF:
            channel = raybatch.Channel()[hit].astype(int)
            bd.add.at(grids, (rayPos[:, 0], rayPos[:, 1], channel), stokes)
        else:
            wavelength = raybatch.Wavelength()[hit]
            for value in bd.unique(wavelength):
                selected = bd.isclose(wavelength, value)
                pos = rayPos[selected]
                rgb = bd.asarray(WavelengthToRGB(value))
                weighted = rgb[None, :, None] * stokes[selected, None, :]
                bd.add.at(grids, (pos[:, 0], pos[:, 1]), weighted)

        intensity = grids[:, :, :, 0]
        self.Q = grids[:, :, :, 1]
        self.U = grids[:, :, :, 2]
        if not calculateDerived:
            self.AoLP = None
            self.DoLP = None
            return intensity
        linear = bd.hypot(self.Q, self.U)
        self.DoLP = linear / bd.where(intensity > 0, intensity, bd.nan)
        self.AoLP = bd.where(
            (intensity > 0) & (linear > 0),
            0.5 * bd.arctan2(self.U, self.Q), bd.nan)
        self.AoLP = self.FilterAoLP(self.AoLP)
        self.DoLP = self.FilterDoLP(self.DoLP)
        return intensity


    def FilterAoLP(self, image):
        """Filter the derived AoLP map; the standard imager preserves radians."""
        return image


    def FilterDoLP(self, image):
        """Filter the derived DoLP map; the standard imager preserves fractions."""
        return image


    def DrawSurface(self):
        points = self.gatePoints
        if self._forwardTransform is not None:
            points = points.copy()
            points[:, 2] = self._zPos
            points = points @ self._forwardTransform[:3, :3].T + self._forwardTransform[:3, 3]
        DrawPlane(points, color='black')


    def AcquireEmpty(self, dataType=OUTPUT_TYPE):
        """
        Accquire an empty image array. When converted, this will be a black and blank image. 
        """
        
        imgAry = bd.zeros((self.horizontalPx , self.verticalPx, 3),  dtype=dataType)
    
        return imgAry


    def ImageStats(self, inputImage=None):
        """Return basic statistics about an RGB image.

        Priority: inputImage > self.image

        Returns a dict:
            {
              "backend": backend_name,
              "shape": (...),
              "channels": {
                   "R": {"min":..., "max":..., "mean":..., "std":..., "finite_n":...},
                   "G": {...},
                   "B": {...}
              }
            }

        If no image is available, returns None.
        """

        img = inputImage if inputImage is not None else self.image
        if img is None:
            return None

        img = bd.asarray(img)

        # Accept (H, W) grayscale, (H, W, 1), or (H, W, 3)
        if img.ndim == 2:
            img = img[:, :, None]
        if img.ndim != 3:
            raise ValueError(f"Expect image of shape (H, W, C). Got {img.shape}")

        c = img.shape[-1]
        if c == 1:
            # Treat single channel as all three for reporting consistency
            img = bd.repeat(img, 3, axis=-1)
        elif c < 3:
            raise ValueError(f"Expect at least 3 channels (RGB). Got {img.shape}")

        # Only take first 3 channels (RGB) if more are present
        img = img[:, :, :3]

        def _to_py_scalar(x):
            # Works for numpy/cupy scalars and 0-d arrays
            try:
                x = x.get()
            except Exception:
                pass
            try:
                return float(x)
            except Exception:
                return float(getattr(x, "item", lambda: x)())

        labels = ("R", "G", "B")
        stats = {}
        for i, lab in enumerate(labels):
            ch = img[:, :, i]
            finite = bd.isfinite(ch)
            if bd.any(finite):
                chf = ch[finite]
                stats[lab] = {
                    "min": _to_py_scalar(bd.min(chf)),
                    "max": _to_py_scalar(bd.max(chf)),
                    "mean": _to_py_scalar(bd.mean(chf)),
                    "std": _to_py_scalar(bd.std(chf)),
                    "finite_n": int(_to_py_scalar(bd.sum(finite))),
                }
            else:
                stats[lab] = {"min": None, "max": None, "mean": None, "std": None, "finite_n": 0}

        shape = tuple(int(s) for s in img.shape)

        return {
            "backend": backend_name,
            "\nshape": shape,
            "\nchannels": stats
        }


    def SetAOVSchemen(self, AOVSchemen):
        self._AOVSchemen = AOVSchemen
        self._AOVAverageCounts = None


    def ExchangeWH(self):
        self.width, self.height = self.height , self.width


    def ScaleWH(self, ratio):

        self.width =  bd.array(int(self.width * ratio))
        self.height = bd.array(int(self.height * ratio))


    def LoadAPSCPreset(self):
        self.width = bd.array(25.1)
        self.height = bd.array(16.7)


    def LoadS35Preset(self):
        self.width =  bd.array(24.89)
        self.height = bd.array(18.66)


    def LoadAcademyPreset(self):
        self.width = bd.array(22)
        self.height = bd.array(16)


    def SaveImage(self, fileName, sourceImg=None, scalar=1, extraChannels=()):
        """Scale and save an image using the imager's standard EXR settings.

        If ``sourceImg`` is omitted, ``self.image`` is saved. Extra channels are
        passed as ``(array, name)`` pairs and are not affected by ``scalar``.
        """
        image = self.image if sourceImg is None else sourceImg
        if image is None:
            raise ValueError("StdImager.SaveImage(): no image is available to save.")

        SaveAsEXR(
            bd.asarray(image) * scalar,
            r"resources/Results",
            fileName,
            *extraChannels,
            flipHori=False,
            flipVert=True,
            rotate=True
        )


    # ==================================================================
    """ ====================== Private Methods ===================== """
    # ==================================================================


    def _FieldStopMask(self, intersections):
        """
        Given the intersections, filter out the ones that are outside of the field stop. 
        """
        # If tilt shift is involved, consider using the triangle intersection check 
        heightMask = (intersections[:, Axis.Y.value] > self.height/2 ) |(intersections[:, Axis.Y.value] < -self.height/2)
        widthMask = (intersections[:, Axis.X.value] > self.width/2 ) | (intersections[:, Axis.X.value] < -self.width/2)

        return ~(heightMask | widthMask)


    def IntegralHits(self, intersectRayBatch, baseImg=None, overExpNoiseRemoval=12, polarized=True):
        """Integrate previously intersected hits without tracing the detector again."""
        return self._integralRays(intersectRayBatch, baseImg, overExpNoiseRemoval, polarized)

    def _integralRays(self, intersectRayBatch, baseImg=None, overExpNoiseRemoval=12, polarized=True):
        if COLOR_PDF:
            return self._integralRaysChannelBased(intersectRayBatch, baseImg, overExpNoiseRemoval,polarized)

        else:
            return self._integralRaysFraunhoferLine(intersectRayBatch, baseImg, overExpNoiseRemoval, polarized)


    def _integralRaysFraunhoferLine(self, intersectRayBatch, baseImg=None, overExpNoiseRemoval=12, polarized=True):
        """
        Taking integral over the rays arriving at the image plane. 

        :param bitDepth: image bitdepth.
        :param plotResult: whether to show the resulting plot or not. 
        :param baseImg: if not null, the generated image will be added onto this base image. 
        :param overExpNoiseRemoval: sometimes there are single pixel of value that is way overexposed due to random errors. When overExpNoiseRemoval is set to a number, it will prune the values depending on the std of the values. 
        
        :return: a float array representing an RGB image.  
        """


        #print("Total intersect rays ", intersectRayBatch.value.shape)

        pxPitch = self.width / self.horizontalPx 
        pxOffset = bd.array([self.horizontalPx/2, self.verticalPx/2, 0])

        # Find the rays that arrived at the the image plane 
        rayHitMask = bd.isclose(intersectRayBatch.value[:, 2], self._zPos)

        # Translate the intersections from 3D image space to 2D pixel-based space
        rayPos = intersectRayBatch.Position()[rayHitMask] / pxPitch + pxOffset
        rayWavelength = intersectRayBatch.Wavelength()[rayHitMask]

        # Convert ray position into pixel position 
        rayPos = bd.floor(rayPos).astype(int)[:, :2]
        aovValues = self._ExtractAOVValues(intersectRayBatch, rayHitMask)

        in_bounds_all = (
                (rayPos[:, 0] >= 0) & (rayPos[:, 0] < self.horizontalPx) &
                (rayPos[:, 1] >= 0) & (rayPos[:, 1] < self.verticalPx)
        )
        aovRayPos = rayPos[in_bounds_all]
        if aovValues is not None:
            aovValues = aovValues[in_bounds_all]

        # Create pixel grid 
        radiantGridR = bd.zeros( (self.horizontalPx, self.verticalPx) )
        radiantGridG = bd.zeros( (self.horizontalPx, self.verticalPx) )
        radiantGridB = bd.zeros( (self.horizontalPx, self.verticalPx) )

        # Isolate the rays that arrived at the imager plane 
        rayHitIsolate = bd.isclose(intersectRayBatch.value[:, 2], self._zPos)

        # Find all wavelengths 
        wavelengths = bd.unique(rayWavelength)
        for wavelength in wavelengths:
            RGB = WavelengthToRGB(wavelength)

            # Isolate the wavelength currently dealing with 
            wavelengthIsolate = bd.isclose(intersectRayBatch.Wavelength(), wavelength)

            # Convert the position of the ray hits into an int grid by flooring them 
            rayPosChannel = bd.floor(
                intersectRayBatch.Position()[rayHitIsolate & wavelengthIsolate] / pxPitch + pxOffset).astype(int)[:, :2]
            

            radiantChannel = intersectRayBatch.PolarizedRadiance(polarized)[rayHitIsolate & wavelengthIsolate]

            # Masking out the rays outside of imager area, avoiding the numpy negative index from shifting the rays...
            in_bounds = (
                    (rayPosChannel[:, 0] >= 0) & (rayPosChannel[:, 0] < self.horizontalPx) &
                    (rayPosChannel[:, 1] >= 0) & (rayPosChannel[:, 1] < self.verticalPx)
            )
            rayPosChannel = rayPosChannel[in_bounds]
            radiantChannel = radiantChannel[in_bounds]

            #print("radiantChannel max: ", bd.max(radiantChannel), "\t\t mean", bd.mean(radiantChannel), "\t\t std ", bd.std(radiantChannel))

            # Try to remove the outlier over-exposed pixels (maybe caused by float error?)
            if((overExpNoiseRemoval is not None) and 
               (bd.max(radiantChannel) > bd.mean(radiantChannel))):
                # TODO: add a second condition for automatic check if both mean and max are the same
                radiantChannel = self._PruneHighOutliers(radiantChannel, overExpNoiseRemoval)

            rChannel = radiantChannel * RGB[0]
            gChannel = radiantChannel * RGB[1]
            bChannel = radiantChannel * RGB[2]

            bd.add.at(radiantGridR, (rayPosChannel[:, 0], rayPosChannel[:, 1]), rChannel)
            bd.add.at(radiantGridG, (rayPosChannel[:, 0], rayPosChannel[:, 1]), gChannel)
            bd.add.at(radiantGridB, (rayPosChannel[:, 0], rayPosChannel[:, 1]), bChannel)
        
        # Stack the channels together as a "latent image"
        rgb_image = bd.stack((radiantGridR, radiantGridG, radiantGridB), axis=-1)

        return self._CombineRGBAndAOV(rgb_image, aovRayPos, aovValues, baseImg)


    def _integralRaysChannelBased(self, intersectRayBatch, baseImg=None, overExpNoiseRemoval=12, polarized=True):
        """
        Channel-based integral:
          - Uses rayBatch.Channel() (0=R, 1=G, 2=B) to directly deposit energy
          - Uses PolarizedRadiance(polarized=...) for intensity (same as _integralRays)
          - Optionally prunes over-exposed outliers (same idea as _integralRays)
          - Optionally adds onto baseImg (Monte Carlo accumulation)

        Extension hooks (no-ops in StdImager, override in subclasses):
          - _ApplyIncidentRayEffects: modify per-ray (rayPos/radiant/chan/wavelength) before deposition
          - _ApplyColorPDF: modify per-ray radiance using wavelength/channel (Film-like behavior)
          - _ApplyHalation: image-domain effect needing incident information (e.g. halation bloom)
          - _ApplyGrainAndNoise: image-domain noise/grain effect needing radiance image
        """

        pxPitch = self.width / self.horizontalPx
        pxOffset = bd.array([self.horizontalPx / 2, self.verticalPx / 2, 0])

        # Rays that arrived at the image plane
        rayHitMask = bd.isclose(intersectRayBatch.value[:, 2], self._zPos)

        # Convert hit positions to pixel coords
        rayPos = bd.floor(intersectRayBatch.Position()[rayHitMask] / pxPitch + pxOffset).astype(int)[:, :2]
        aovValues = self._ExtractAOVValues(intersectRayBatch, rayHitMask)

        # Per-ray radiance + channel id + wavelength
        radiant = intersectRayBatch.PolarizedRadiance(polarized)[rayHitMask]
        chan = intersectRayBatch.Channel()[rayHitMask].astype(int)
        wavelength = intersectRayBatch.Wavelength()[rayHitMask]

        # Mask out hits outside the imager area (avoid negative indexing issues)
        in_bounds = (
                (rayPos[:, 0] >= 0) & (rayPos[:, 0] < self.horizontalPx) &
                (rayPos[:, 1] >= 0) & (rayPos[:, 1] < self.verticalPx)
        )
        rayPos = rayPos[in_bounds]
        radiant = radiant[in_bounds]
        chan = chan[in_bounds]
        wavelength = wavelength[in_bounds]
        if aovValues is not None:
            aovValues = aovValues[in_bounds]

        # =================================================================================================
        # Hook: allow subclasses to alter rays before deposition (e.g. CFA shift, lateral scattering, etc.)
        rayPos, radiant, chan, wavelength = self._ApplyIncidentRayEffects(
            intersectRayBatch=intersectRayBatch,
            rayPos=rayPos,
            radiant=radiant,
            chan=chan,
            wavelength=wavelength
        )

        if aovValues is not None and aovValues.shape[0] != rayPos.shape[0]:
            raise RuntimeError(
                "StdImager AOV integration requires _ApplyIncidentRayEffects to preserve ray count."
            )

        # =================================================================================================
        # Hook: spectral / channel weighting (default identity in StdImager)
        radiant = self._ApplyColorPDF(
            intersectRayBatch=intersectRayBatch,
            rayPos=rayPos,
            radiant=radiant,
            wavelength=wavelength,
            chan=chan
        )

        # Create pixel grids
        radiantGridR = bd.zeros((self.horizontalPx, self.verticalPx))
        radiantGridG = bd.zeros((self.horizontalPx, self.verticalPx))
        radiantGridB = bd.zeros((self.horizontalPx, self.verticalPx))

        # Deposit per channel (and prune outliers per-channel, like the wavelength loop did)
        for c, grid in ((0, radiantGridR), (1, radiantGridG), (2, radiantGridB)):
            m = (chan == c)
            if not bd.any(m):
                continue

            pos_c = rayPos[m]
            rad_c = radiant[m]

            # Try to remove the outlier over-exposed rays (same condition style as _integralRays)
            if (overExpNoiseRemoval is not None) and (bd.max(rad_c) > bd.mean(rad_c)):
                # print(self._IncidentStats(intersectRayBatch))
                rad_c = self._PruneHighOutliers(rad_c, overExpNoiseRemoval)

            bd.add.at(grid, (pos_c[:, 0], pos_c[:, 1]), rad_c)

        # Stack to RGB image
        rgb_image = bd.stack((radiantGridR, radiantGridG, radiantGridB), axis=-1)

        return self._CombineRGBAndAOV(rgb_image, rayPos, aovValues, baseImg)


    def _ExtractAOVValues(self, raybatch, rayMask):
        """
        Return AOV columns for the selected rays, or None when no AOVs exist.
        """
        aovs = raybatch.GetAoV()
        if aovs.shape[1] == 0:
            return None

        return aovs[rayMask]


    def _ResolveAOVSchemen(self, aovCount):
        if self._AOVSchemen is None:
            return [AOVSchema.AVERAGE] * aovCount

        if len(self._AOVSchemen) != aovCount:
            raise ValueError(
                f"StdImager._AOVSchemen length {len(self._AOVSchemen)} does not match "
                f"incoming AOV count {aovCount}."
            )

        resolved = []
        for schema in self._AOVSchemen:
            if isinstance(schema, AOVSchema):
                resolved.append(schema)
            elif isinstance(schema, str):
                resolved.append(AOVSchema[schema.upper()])
            else:
                resolved.append(AOVSchema(schema))

        return resolved


    def _BaseRGBAndAOV(self, baseImg):
        if baseImg is None:
            return None, None

        baseImg = bd.asarray(baseImg)
        if baseImg.ndim != 3 or baseImg.shape[-1] < 3:
            raise ValueError(f"StdImager expects baseImg to have shape (H, W, C>=3). Got {baseImg.shape}")

        baseRGB = baseImg[:, :, :3]
        baseAOV = baseImg[:, :, 3:] if baseImg.shape[-1] > 3 else None

        return baseRGB, baseAOV


    def _CombineRGBAndAOV(self, rgbDelta, rayPos, aovValues, baseImg):
        baseRGB, baseAOV = self._BaseRGBAndAOV(baseImg)

        if baseRGB is not None:
            rgbImage = baseRGB + rgbDelta
        else:
            rgbImage = rgbDelta

        if aovValues is None or aovValues.shape[1] == 0:
            if baseAOV is None:
                return rgbImage
            return bd.concatenate([rgbImage, baseAOV], axis=-1)

        if baseAOV is None:
            self._AOVAverageCounts = None

        aovImage = self._IntegrateAOVs(rayPos, aovValues, baseAOV)
        if baseAOV is not None and baseAOV.shape[-1] > aovValues.shape[1]:
            aovImage = bd.concatenate([aovImage, baseAOV[:, :, aovValues.shape[1]:]], axis=-1)

        return bd.concatenate([rgbImage, aovImage], axis=-1)


    def _EnsureAOVAverageCounts(self, aovCount, baseAOV, schemen):
        targetShape = (self.horizontalPx, self.verticalPx, aovCount)
        if (
            self._AOVAverageCounts is None
            or self._AOVAverageCounts.shape != targetShape
        ):
            self._AOVAverageCounts = bd.zeros(targetShape)

            if baseAOV is not None:
                baseCount = min(baseAOV.shape[-1], aovCount)
                for i in range(baseCount):
                    if schemen[i] == AOVSchema.AVERAGE:
                        self._AOVAverageCounts[:, :, i] = 1.0

        return self._AOVAverageCounts


    def _IntegrateAOVs(self, rayPos, aovValues, baseAOV=None):
        aovCount = aovValues.shape[1]
        schemen = self._ResolveAOVSchemen(aovCount)
        averageCounts = self._EnsureAOVAverageCounts(aovCount, baseAOV, schemen)

        integrated = []
        baseCount = 0 if baseAOV is None else baseAOV.shape[-1]

        for i, schema in enumerate(schemen):
            values = aovValues[:, i]
            sumGrid = bd.zeros((self.horizontalPx, self.verticalPx), dtype=values.dtype)
            bd.add.at(sumGrid, (rayPos[:, 0], rayPos[:, 1]), values)

            baseChannel = None
            if baseAOV is not None and i < baseCount:
                baseChannel = baseAOV[:, :, i]

            if schema == AOVSchema.ADD:
                if baseChannel is not None:
                    sumGrid = baseChannel + sumGrid
                integrated.append(sumGrid)
                continue

            if schema != AOVSchema.AVERAGE:
                raise ValueError(f"Unsupported AOV schema: {schema}")

            countGrid = bd.zeros((self.horizontalPx, self.verticalPx), dtype=values.dtype)
            bd.add.at(countGrid, (rayPos[:, 0], rayPos[:, 1]), bd.ones_like(values))

            previousCounts = averageCounts[:, :, i]
            if baseChannel is None:
                baseChannel = bd.zeros((self.horizontalPx, self.verticalPx), dtype=values.dtype)

            totalCounts = previousCounts + countGrid
            totalSum = baseChannel * previousCounts + sumGrid
            safeCounts = bd.where(totalCounts > 0, totalCounts, bd.ones_like(totalCounts))
            avgGrid = bd.where(totalCounts > 0, totalSum / safeCounts, baseChannel)

            averageCounts[:, :, i] = totalCounts
            integrated.append(avgGrid)

        return bd.stack(integrated, axis=-1)


    def _ApplyIncidentRayEffects(self, intersectRayBatch, rayPos, radiant, chan, wavelength):
        """Hook for per-ray manipulations before deposition.

        Use this for effects that need the incident rays, e.g.:
          - CFA-induced spatial color shift / channel mixing
          - lateral scattering / pre-blur approximations
          - per-ray clipping / masking based on direction / angle, etc.

        Must return (rayPos, radiant, chan, wavelength).
        """
        return rayPos, radiant, chan, wavelength


    def _ApplyColorPDF(self, intersectRayBatch, rayPos, radiant, wavelength, chan):
        """Hook for spectral/channel weighting (Film override point).

        Default: identity (no spectral weighting).
        Must return radiant (same shape as input).
        """
        return radiant


    def _ApplyHalation(self, intersectRayBatch, rgb_image):
        """Hook for image-domain halation / bloom-like effects.

        Default: identity.
        Must return rgb_image.
        """
        return rgb_image


    def ApplyGrainAndNoise(self, rgb_image):
        """Hook for image-domain grain/noise.

        Default: identity.
        Must return rgb_image.
        """
        return rgb_image


    def _PruneHighOutliers(self, arr, k=4.0):
        """
        Replace values from an array that are greater than mean + k * std.
        
        :param arr: Input array.
        :param k: Number of standard deviations above the mean to use as threshold.
            
        :return: Array whose outliers are replaced with 0.
        """
        arr = bd.asarray(arr)
        mean = bd.mean(arr)
        std = bd.std(arr)
        threshold = mean + k * std
        arr[arr >= threshold] = 0
        
        return arr


    def _IncidentStats(self, intersectRayBatch):
        """
        Examine whether some rays are disrupted during propagation.

        Reports:
          - basic sanity checks (NaN/Inf) on position, direction, wavelength
          - real coherency coefficient statistics (Cxx, Cyy, Cxy)
          - positive-semidefinite validity; rank-one and zero states are valid
          - total ray power, Cxx + Cyy

        Returns a multi-line string (safe to print).
        """

        rb = intersectRayBatch
        if rb is None or rb.value is None:
            return "[IncidentStats] RayBatch is None."

        val = rb.value
        if val.shape[0] == 0:
            return "[IncidentStats] RayBatch is empty."

        # ---------- helpers ----------
        def _scalar(x):
            return float(x)

        def _istat(arr):
            arr = bd.asarray(arr)
            # Note: avoid errors for all-invalid arrays by masking finite values
            finite = bd.isfinite(arr)
            if not bd.any(finite):
                return {"min": None, "max": None, "mean": None, "std": None, "finite_n": 0}
            a = arr[finite]
            return {
                "min": _scalar(bd.min(a)),
                "max": _scalar(bd.max(a)),
                "mean": _scalar(bd.mean(a)),
                "std": _scalar(bd.std(a)),
                "finite_n": int(_scalar(bd.sum(finite))),
            }

        n = val.shape[0]

        # ---------- core fields ----------
        pos = val[:, 0:3]
        direc = val[:, 3:6]
        wl = val[:, 6]

        # polarization terms: Φ (col 7), i_Φ (col 8), b (col 9)
        Phi = val[:, 7]
        iPhi = val[:, 8]
        b = val[:, 9]

        # channel (optional, but your RayBatch defines it at col 11)
        chan = val[:, 11].astype(int) if val.shape[1] > 11 else None

        # ---------- finiteness checks ----------
        pos_bad = ~bd.isfinite(pos).all(axis=1)
        dir_bad = ~bd.isfinite(direc).all(axis=1)
        wl_bad = ~bd.isfinite(wl)

        pol_bad = ~(bd.isfinite(Phi) & bd.isfinite(iPhi) & bd.isfinite(b))

        bad_any = pos_bad | dir_bad | wl_bad | pol_bad

        # ---------- polarization matrix validity / near-singularity ----------
        # Matrix M = [[a, c],[c, d]] with a=Phi, d=iPhi, c=b
        a = Phi
        d = iPhi
        c = b

        # PSD conditions include zero and fully polarized states.
        det = a * d - c * c

        eps_det = 1e-12
        eps_eig = 1e-12

        neg_diag = (a < 0) | (d < 0)
        bad_det = det < -eps_det * (a + d)**2

        # closed-form eigenvalues for symmetric 2x2
        tr = a + d
        disc = bd.sqrt((a - d) * (a - d) + 4 * c * c)

        # eigenvalues: (tr +/- disc)/2
        eig1 = (tr + disc) / 2
        eig2 = (tr - disc) / 2
        min_eig = bd.minimum(eig1, eig2)

        near_singular = min_eig <= eps_eig

        pol_invalid = pol_bad | neg_diag | bad_det

        # Detector power is the trace, independent of polarization orientation.
        rad_proxy = a + d

        rad_stats = _istat(rad_proxy)
        phi_stats = _istat(Phi)
        iphi_stats = _istat(iPhi)
        b_stats = _istat(b)
        det_stats = _istat(det)
        mineig_stats = _istat(min_eig)

        # ---------- counts ----------
        def _count(mask):
            return int(_scalar(bd.sum(mask)))

        cnt_pos_bad = _count(pos_bad)
        cnt_dir_bad = _count(dir_bad)
        cnt_wl_bad = _count(wl_bad)
        cnt_pol_bad = _count(pol_bad)
        cnt_bad_any = _count(bad_any)

        cnt_neg_diag = _count(neg_diag)
        cnt_bad_det = _count(bad_det)
        cnt_near_sing = _count(near_singular)
        cnt_pol_invalid = _count(pol_invalid)

        # ---------- formatting ----------
        lines = []
        lines.append(f"[IncidentStats] backend={backend_name}, rays={n}")
        lines.append(
            f"  non-finite: pos={cnt_pos_bad}, dir={cnt_dir_bad}, wl={cnt_wl_bad}, pol_terms={cnt_pol_bad}, any={cnt_bad_any}"
        )
        lines.append(
            f"  pol-matrix issues: neg_diag={cnt_neg_diag}, negative_det={cnt_bad_det}, rank_deficient={cnt_near_sing}, invalid_any={cnt_pol_invalid}"
        )

        def _fmt_stat(name, s):
            if s["finite_n"] == 0:
                return f"  {name}: (no finite values)"
            return (f"  {name}: min={s['min']:.6g}, max={s['max']:.6g}, "
                    f"mean={s['mean']:.6g}, std={s['std']:.6g}, finite_n={s['finite_n']}")

        lines.append(_fmt_stat("power", rad_stats))
        lines.append(_fmt_stat("Cxx", phi_stats))
        lines.append(_fmt_stat("Cyy", iphi_stats))
        lines.append(_fmt_stat("Cxy", b_stats))
        lines.append(_fmt_stat("det(C)", det_stats))
        lines.append(_fmt_stat("min_eig", mineig_stats))

        # Optional: per-channel radiance proxy stats (if channel exists)
        if chan is not None:
            for c_id, cname in ((0, "R"), (1, "G"), (2, "B")):
                m = (chan == c_id)
                if bd.any(m):
                    s = _istat(rad_proxy[m])
                    lines.append(_fmt_stat(f"radiance_proxy[{cname}]", s))

        return "\n".join(lines)








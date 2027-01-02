import matplotlib.pyplot as plt
import re

from Util.Backend import constant
from Util.Backend import backend as bd 
from Util.Globals import ZERO, TWO, Axis, LambdaLines, AXIAL_ZERO, PBR, MIRROR, RNG
from Util.Misc import TransversalDistance, RectPath
from Util.SpatialEllipse import SpatialCircle
from Util.Sampling import RandomEllipticalDistribution
from Util.DiaphragmSVG import CircleMask, SingleEndPinnedDiaphragm
from Util.Analysis.PAEFL import LensPartitionFL
from Util.Analysis.Paraxial import GaussianImageDistance, GroupCardinalPoints, SurfaceMatrix, SystemMatrix
from Util.Analysis.SurfaceData import PlotSurfaceData
from Util.Analysis.Seidel import ComputeSeidel, ComputeSeidelCoefficients
from Util.Analysis.HigherOrder import ComputeHigherOrder

from Surfaces.Stop import Stop
from Surfaces.Surface import FieldStopType
from Surfaces.EvenAspheric import EvenAspheric
from Surfaces.Pupil import Pupil
from Surfaces.PrincipalPlane import PrincipalPlane
from Surfaces.ClearBoundary import ClearBoundary
from Surfaces.ClearBoundaryFlat import ClearBoundaryFlat
from Surfaces.MetalBoundary import MetalBoundary

from Material import Material
from Raytracing.RayBatch import RayBatch
from Raytracing.Raypath import RayPath
from Raytracing.Emission import EmitFromObjectSpace, EmitFromPoint, EmitField, EmitFromPointFullFrontal



class Lens:
    def __init__(self, nominalF=None):
        self.fNumber = constant(2.0)
        self.fNumberNominal = nominalF
        self._originalStopSD = None

        """The actual focal length of the lens."""
        self.focalLength = constant(50.0)

        self.focalPoint = None  # Rear focal point
        self.frontFocalPoint = None

        self.surfaces = []
        self.env = Material("AIR") # The environment it is submerged in, air by default

        self.lenses = [] # Every pair of surfaces that form a lens
        self.groups = [] # Cemented lenses become a group 
        self.groupMaxSemi = {}

        self.rayPath = [] # Rays with only position info on each surface 
        
        self.entrancePupil = Pupil()
        self.exitPupil = Pupil()
        self.frontPrincipalPlane = PrincipalPlane()
        self.rearPrincipalPlane = PrincipalPlane()

        self.diaphragm = SingleEndPinnedDiaphragm(RectPath(r"resources/diaphragmL.svg"))

        """Index of stop among the lens surfaces for easier indexing"""
        self.stopIndex = None 

        """Axial direction length of all the surfaces. From front vertex of the first surface to the last surface"""
        self.totalAxialLength = None 

        """Minimum object distance, i.e., min focus distance"""
        self.MOD = None 

        self.isAfocal = False 


        self._hasMirrorElement = False

        self.TestAttr = 0 

        self._lastSurfaceIndex = 0

        self._temp = None # Variable for developing and not to be taken seriously



    def AddSurface(self, inputSurface):
        self.surfaces.append(inputSurface)


    def AddRearGroup(self, rearGroup, rearGroupDistace=None):
        """
        Append a rear group
        """
        if(len(rearGroup) == 0): return

        self.surfaces[len(self.surfaces)-1].thickness =  .2

        for s in rearGroup:
            self.AddSurface(s)


    def AddFrontGroup(self, frontGroup, offsetWholeLens=False):

        if(len(frontGroup) == 0): return

        newGroup = []

        currentT = frontGroup[0].thickness

        for s in frontGroup:
            s.SetCumulative(bd.copy(currentT))
            newGroup.append(s)
            currentT += s.thickness

        for s in self.surfaces:
            newGroup.append(s)

        self.surfaces = newGroup

        # Update should remove the previous thickness settings and makes the first element to sit at the origin
        if offsetWholeLens:
            self.UpdateLens()


    def AddSurfaceDefect(self, intensity = 1):
        """
        Generate dusts at some lens surfaces. If a surface is aspherical, add onion ring effect as well.
        """

        for i in range(len(self.surfaces)):
            if isinstance(self.surfaces[i], EvenAspheric):
                self.surfaces[i].AddOnionRing()

        # Only add dusts to front and rear surfaces of a group. Surfaces that represents a cemented pair should not be touched, dusts don't really happen to them.
        for g in self.groups:
            frontRear = [g[0], g[-1]]
            for i in frontRear:
                if i != 0 and 1 != len(self.surfaces)-1:

                    size = RNG.rand() * 0.02
                    opacity = RNG.rand()
                    count = int(RNG.rand() * 8)
                    pupilDistance = 1 - 1 / bd.abs(i - self.stopIndex)

                    # print("Sizes ", size, " opacity ", opacity, " totalC ", count, " pupilDist ", pupilDistance)

                    self.surfaces[i].AddDust(count, pupilDistance, size, opacity, intensity)


    def FlipElement(self, elementIndex, autoUpdate = True, autoCorrect=False):
        """
        Flip an element in the lens so that its rear surfaces faces front.
        Please note this will make focus quite unstable, entirely manual focus might be needed since aberration correction will likely be annihilated and beam size becomes practically irrelevant.

        :param elementIndex: index of the element to flip, note that this is 0-indexed, instead of starting from 1.
        :param autoUpdate: whether to update the lens after flipping.
        :param autoCorrect: whether to automatically correct the lens position if it ends up colliding with the next or previous surface.
        """

        frontR =  - self.surfaces[self.lenses[elementIndex][1]].radius
        rearR =   - self.surfaces[self.lenses[elementIndex][0]].radius

        frontIndex = self.lenses[elementIndex][0]
        rearIndex = self.lenses[elementIndex][1]

        self.surfaces[frontIndex].radius = frontR
        self.surfaces[rearIndex].radius = rearR


        if autoCorrect:
            minSpace = constant(1e-6)

            # Rebuild temporary cumulative positions from current thickness values,
            # then push downstream surfaces forward whenever two neighboring
            # surfaces overlap in axial extent.
            currentT = constant(0.0)

            for i in range(len(self.surfaces)):
                self.surfaces[i].SetCumulative(bd.copy(currentT))

                # No need to test past the last surface
                if i >= len(self.surfaces) - 1:
                    break

                currentSurface = self.surfaces[i]
                nextSurface = self.surfaces[i + 1]

                c0, c1 = currentSurface.zRange()
                n0, n1 = nextSurface.zRange()

                currentMaxZ = bd.maximum(c0, c1)
                nextMinZ = bd.minimum(n0, n1)

                requiredNextMinZ = currentMaxZ + minSpace

                if nextMinZ < requiredNextMinZ:
                    delta = requiredNextMinZ - nextMinZ
                    self.surfaces[i].thickness = self.surfaces[i].thickness + delta

                    # Recompute the next surface immediately with the corrected spacing
                    nextSurface.SetCumulative(currentSurface.cumulativeThickness + self.surfaces[i].thickness)

                currentT = currentT + self.surfaces[i].thickness


        if autoUpdate:
            self.UpdateLens()


    def UpdateLens(self):
        """
        Iterate throught the elements and update their relative parameters. 
        Separate the surfaces into lenses and groups.
        Create clear boundaries for each surfaces. 
        Trace both pupils, focal points and principal planes for refractive lenses.
        """

        currentT = constant(0.0)

        for i in range(len(self.surfaces)):
            if self.surfaces[i].material.name == MIRROR:
                self._hasMirrorElement = True

            self.surfaces[i].SetCumulative(bd.copy(currentT))

            if(i != len(self.surfaces)-1):
                # The last surface's thickness of a lens is not useful for the lens 
                currentT += self.surfaces[i].thickness

            if isinstance(self.surfaces[i], Stop):
                # For stop, simply mark its index as the lens' stop index, nothing else need to be done for it
                self.stopIndex = i

            self._lastSurfaceIndex = i

        # Total axial length, counting from the first surface vertex to the last  
        self.totalAxialLength = currentT

        if self._originalStopSD is not None:
            self._ClearNominalAperture()
            # Trace the prescribed stop again, including any explicit diameter.
            self.surfaces[self.stopIndex].apertureReferenceSemiDiameter = None

        # Grouping and boundary makes little sense when the lens becomes catadioptric... might as well switching the update to something entirely different
        if self._hasMirrorElement:
            self._UpdateCatadioptric()
            self._ApplyNominalAperture()
            return

        self._PartitionGroups()
        self._CreateClearBoundary()

        # Afocal system does not have a principal plane and the entrance pupil is the first stop 
        if(self.isAfocal):
            self._SetFirstElementPupil()
            return 
        
        self._TracePupils()
        self._TraceFocalPrincipal()
        self.frontFocalPoint = self._TracePrincipalPlane(
            self.exitPupil, self.frontPrincipalPlane, inverted=True)
        self._ApplyNominalAperture()
        
        
    def DrawLens(self):
        """
        Iterate through the surfaces and draw them.
        """
        for i in range(len(self.surfaces)):
            self.surfaces[i].DrawSurface()


    def BFD(self):
        return self.surfaces[self._lastSurfaceIndex].thickness


    @property
    def nominalAperture(self):
        """Designed wide-open f-number, assignable before or after UpdateLens.

        None or a value at or below the traced f-number leaves the opening
        unrestricted. A larger value sets the full-open circle for SetAperture.
        """
        return self.fNumberNominal

    @nominalAperture.setter
    def nominalAperture(self, value):
        self.fNumberNominal = value
        if self.entrancePupil.clearSemiDiameter is None or self.isAfocal:
            return
        if self._originalStopSD is not None:
            self._ClearNominalAperture()
        self._ApplyNominalAperture()


    def SetAperture(self, fNumber, useDiaphragm=True, *, maskOnly=False):
        """
        Set the aperture of the lens.
        A limiting nominal aperture defines the full-open circle for blade rotation.

        :param fNumber: f-number of the lens.
        :param maskOnly: Use a binary diaphragm without cached random points
            for traces that supply their own pupil samples.
        """


        if not bd.isfinite(fNumber) or fNumber <= 0:
            raise ValueError("f-number must be finite and positive")
        nominalOpen = self._originalStopSD is not None and fNumber <= self.nominalAperture
        fullPupilDiameter = self.entrancePupil.GetMaxPupilSize()
        if nominalOpen:
            fNumber = self.nominalAperture
            calculatedPupilDiameter = fullPupilDiameter
        else:
            calculatedPupilDiameter = bd.minimum(self.focalLength / fNumber, fullPupilDiameter)
        self.fNumber = constant(fNumber)
        ratio = calculatedPupilDiameter**2 / fullPupilDiameter**2
        stop = self.surfaces[self.stopIndex]
        if stop.apertureReferenceSemiDiameter is None:
            # Catadioptric/afocal setups may not trace an entrance pupil.
            if bd.isfinite(stop.clearSemiDiameter):
                stop.apertureReferenceSemiDiameter = bd.copy(stop.clearSemiDiameter)
            else:
                neighbors = [self.surfaces[i].clearSemiDiameter
                             for i in (self.stopIndex - 1, self.stopIndex + 1)
                             if 0 <= i < len(self.surfaces)]
                stop.apertureReferenceSemiDiameter = bd.min(bd.asarray(neighbors))
        referenceSD = stop.apertureReferenceSemiDiameter * self.entrancePupil.fullOpenScale
        if useDiaphragm:
            if nominalOpen:
                shape = CircleMask(self.diaphragm.size)
            else:
                self.diaphragm.Reset()
                self.diaphragm.DuplicateAroundCenter()
                if ratio < 1:
                    self.diaphragm.StopDownToRatio(ratio)
                shape = self.diaphragm.OpenMask() if maskOnly else self.diaphragm.toImage()
            # Always map the image to the full-open pupil/stop, including
            # when switching back from a circular aperture.
            self.entrancePupil.SetPupilSize(fullPupilDiameter / TWO)
            self.entrancePupil.SetPupilShape(shape, ratio, cacheSamples=not maskOnly)
            stop.clearSemiDiameter = bd.copy(referenceSD)
            stop.SetApertureShape(shape, referenceSD)
        else:
            self.entrancePupil.SetPupilSize(calculatedPupilDiameter / TWO)
            stop.apertureShape = None
            stop.apertureShapeSemiDiameter = None
            stop.clearSemiDiameter = referenceSD * bd.sqrt(ratio)

        if self.exitPupil.clearSemiDiameter is not None:
            exitSD = self.exitPupil.GetMaxPupilSize() / TWO
            if useDiaphragm:
                self.exitPupil.SetPupilSize(exitSD)
                self.exitPupil.SetPupilShape(shape, ratio, cacheSamples=not maskOnly)
            else:
                self.exitPupil.SetPupilSize(exitSD * bd.sqrt(ratio))


    def Propagate(self, rayBatch, recordPath=False, reflection=False, iteCount=2, surfaceRecorder=None):
        """
        Propagate the raybatch through the lens.

        :param surfaceRecorder: optional callback(index, outgoing rays) for centered refractive tracing. Copy retained data inside the callback.
        :param recordPath: when enabled, all paths of rays will be recorded. For production use, turn this off to avoid unnecessary memory usage.
        :param reflection: when enabled, rays will reflect based on the Fresnel reflectance, non-sequential rays propagation will also be calculated. This defaults to "False" in order to reduce time and memory consumption.
        :param iteCount: number of iterations for calculating non-sequential propagation. Due to reflected rays will also have both refraction and reflection, the number of rays will increase geometrically. Ite Count larger than 3 could potentially stagger the computer.

        :return: primary imaging RB, ray path if recorded, and the reflected RB.
        """

        if self._hasMirrorElement:
            return self._CatadioptricPropagate(rayBatch)

        if(recordPath):
            self.rayPath = RayPath()
            self.rayPath.Append(rayBatch, None, None)

        reflectedRB = RayBatch(bd.copy(rayBatch.value[:0]))

        # This pass of propagation traces the primary imaging components, for photographic application, that is the refractive imaging.

        for i in range(len(self.surfaces)):
            rayBatch, _tir, _vig, _reflectedRB = self.surfaces[i].Trace(
                rayBatch,
                self._FindPreviousRI(i, rayBatch),
                reflection = reflection)

            # The index of main RB is where they are after a surface
            rayBatch.SetIndex(i)
            if surfaceRecorder is not None:
                surfaceRecorder(i, rayBatch)

            # If reflection is enabled, the reflected rays will be created, recorded, and returned during the process.
            if(reflection):
                # For the reflected rays, the surface index means where they are before a surface
                if _reflectedRB is not None and not _reflectedRB.IsNoneType():
                    _reflectedRB.SetIndex(i - 1)
                    _reflectedRB.RadiantKill()
                    reflectedRB.Merge(_reflectedRB)



            if(recordPath):
                self.rayPath.Append(rayBatch, _tir, _vig)


        # DrawRaybatch(reflectedRB, lLength=2, lineColor="r") # =========== Draw call


        if reflection and not reflectedRB.IsNoneType():
            AltMethod = True
            if(AltMethod):
                reflectedRBC = reflectedRB.Copy()
                holderRB = RayBatch(None)

                for _c in range(iteCount):
                    if reflectedRBC.IsNoneType():
                        break

                    outputRB, remainderRB = self._BounceReflectionAlt(reflectedRBC)

                    if not outputRB.IsNoneType():
                        holderRB.Merge(outputRB)

                    reflectedRBC = remainderRB

                if holderRB.IsNoneType():
                    reflectedRB = RayBatch(bd.copy(rayBatch.value[:0]))
                else:
                    reflectedRB = holderRB.GetDirectionalRay()

            else:
                #print(reflectedRB.SurfaceDistributionInfo())
                color = ["r", "b"]
                exitRB = RayBatch(None)

                for _c in range(iteCount):
                    reflectedRB, _ = self._BounceReflection(reflectedRB)
                    exitRB.Merge(reflectedRB.TrimExitRays(self._lastSurfaceIndex))
                # Register the total reflected rays
                reflectedRB.Merge(exitRB)

                reflectedRB = reflectedRB.GetDirectionalRay()
                reflectedRB = self._PropagateReflectedThrough(reflectedRB)

            # print("Reflected size: ", reflectedRB.value.shape)
            # print("Total rad: ", reflectedRB.PolarizedRadiance().sum())

        # print(rayBatch.SurfaceIndex())

        # self.rayPath.DrawPath(40)

        # Return the sequential and non-sequential rays. Note that since this is the first pass of non-sequential propagation, most non-sequential rays are pointing at object space, there needs to be further calculations for them to arrive at the imager.
        return rayBatch, self.rayPath, reflectedRB


    def ParaxialWavelength(self):
        """Reference wavelength in nm for ideal imaging power and focus."""
        return LambdaLines["e"]


    def ParaxialBFD(self, distance):
        """Gaussian back focus in mm for an object distance in mm from the first vertex."""
        wavelength = self.ParaxialWavelength()
        matrix = SystemMatrix(self.surfaces, wavelength, self.env.RI(wavelength))
        return GaussianImageDistance(matrix, distance)


    def ParaxialSurfaceMatrices(self):
        """Prepare refractions for the current centered, rotationally symmetric prescription."""
        wavelength = self.ParaxialWavelength()
        previousRI = self.env.RI(wavelength)
        matrices = []
        for surface in self.surfaces:
            matrix, previousRI = SurfaceMatrix(surface, previousRI, wavelength)
            matrices.append(matrix)
        return matrices


    def PropagateParaxial(self, rayBatch, matrices=None, surfaceRecorder=None):
        """Return transmitted primary rays at the last vertex of a centered refractive lens.

        Input rays travel toward +Z from object space. Matrices can be reused for
        successive batches at the same prescription and reference wavelength.
        Wavelength, channel and auxiliary columns travel with each surviving ray.
        surfaceRecorder(index, outgoing rays) observes every surface, including
        empty stages. The callback must copy any data it retains.
        """
        if matrices is None:
            matrices = self.ParaxialSurfaceMatrices()
        for index, (surface, matrix) in enumerate(zip(self.surfaces, matrices)):
            if not rayBatch.IsNoneType():
                rayBatch = surface.TraceParaxial(rayBatch, matrix)
                rayBatch.SetIndex(index)
            if surfaceRecorder is not None:
                surfaceRecorder(index, rayBatch)
            elif rayBatch.IsNoneType():
                return rayBatch
        return rayBatch


    def BestFocusBFD(self, distance):
        """
        Calculate the best back focal distance given an object distance.
        Please note that this is achieved by finding the smallest RMS spot position in the exit rays without considering the density/radiance distribution. So quite often for wide open lenses, the smallest RMS might actually be slightly out of focus.

        :param distance: distance of the source in millimeters.
        """
        
        if(self.isAfocal):
            return self.totalAxialLength + .1


        focusRB = EmitField(0, 0, distance, self.entrancePupil.GetEvenSamplePoints())

        focusRP = RayPath()

        focusRP.Append(focusRB, None, None)

        if (self._hasMirrorElement):
            for i in range(len(self.surfaces)):
                previousRI, isAfterMirror = self._FindPreviousRICata(i, focusRB)
                focusRB, _tir, _vig = self.surfaces[i].NaiveTrace(
                    focusRB,
                    previousRI)
                focusRP.Append(focusRB, _tir, _vig)

        else:
            for i in range(len(self.surfaces)):
                focusRB, _tir, _vig = self.surfaces[i].NaiveTrace(
                    focusRB, self._FindPreviousRI(i, focusRB))

                focusRP.Append(focusRB, _tir, _vig)

        # Accquring the position and direction of the exiting rays 
        lastIndex = len(focusRP.position) - 1
        lastPos = focusRP.position[lastIndex]
        lastDir = focusRP.direction[lastIndex]

        print("Calculate point pos", focusRP.FindConvergingPoint(lastPos, lastDir)[Axis.Z.value])

        # Subtract the z position of the best focus with the axial length of the lens, yielding the back focal length for best focus 
        return focusRP.FindConvergingPoint(lastPos, lastDir)[Axis.Z.value] - self.totalAxialLength


    def GetFirstElementSamples(self, sampleCount=512):
        """
        Randomly sample points from the 1st surface of the lens. The z position of the samples are determined by the z position of the first surface edge. 
        """
        firstElementDepth = self.surfaces[0].sdCumulative

        return RandomEllipticalDistribution(
            major_axis=self.surfaces[0].clearSemiDiameter,
            minor_axis=self.surfaces[0].clearSemiDiameter,
            zDepth=firstElementDepth,
            samplePoints=sampleCount,
            groupByPoint=True)


    def GetInfo(self):
        """Report lens properties and d-line paraxial data for each side of the stop.

        Full-lens planes use the first vertex as origin. Half-lens planes use
        the stop as origin, with positive distances toward image space.
        """

        FLP = 2

        info = "- Lens Info: \n" +\
            str(len(self.lenses)) + " lenses arranged in " + str(len(self.groups)) + " groups"
        
        if(not self.isAfocal):
            epp = self.entrancePupil.vertex[2]
            info +=  "\nFocal Length:   \t" + str(self.focalLength) +"\n" +\
            "Max working N:  \tf/" + str(self.focalLength / self.entrancePupil.GetMaxPupilSize())
            info += "\nEntrance pupil Z:\t" + str(epp)

        info += "\n" +\
            "Max pupil dia:  \t" + str(self.entrancePupil.GetMaxPupilSize()) + "\n" +\
            "Axial length:   \t" + str(self.totalAxialLength)
        
        if(not self.isAfocal):
            if not self._hasMirrorElement:
                info += f"\nExit pupil Z:\t{self.exitPupil.vertex[2]}"
                info += f"\nMax exit pupil dia:\t{self.exitPupil.GetMaxPupilSize()}"
                info += f"\nFront principal plane:\t{self.frontPrincipalPlane.GetInnerZ()}"
                info += f"\nFront focal point:\t{self.frontFocalPoint[2]}"
            info += f"\nRear principal plane:\t{self.rearPrincipalPlane.GetInnerZ()}"
            info += f"\nRear focal point:\t{self.focalPoint[2]}\n"

            groupFocalLengths = LensPartitionFL(self, "d")
            groupFocalLengthInfo = "  ".join(
                f"{float(fl):.{FLP}f}" for fl in groupFocalLengths
            )
            info += "Per group FF:    \t" + groupFocalLengthInfo

        stopZ = float(self.surfaces[self.stopIndex].cumulativeThickness)
        # Principal planes positions calculated as to the stop
        for side, half, surfaces in (("before", "Front", self.surfaces[:self.stopIndex]),
                                     ("after", "Rear", self.surfaces[self.stopIndex + 1:])):
            efl, frontZ, rearZ = GroupCardinalPoints(surfaces)
            info += f"\nEFL {side} stop:\t{efl:.{FLP}f} mm"
            if not self._hasMirrorElement:
                info += f"\n{half} principal planes (H, H'):\t"
                if frontZ is None:
                    info += "undefined (afocal)"
                else:
                    info += f"{frontZ - stopZ:+.{FLP}f} mm, {rearZ - stopZ:+.{FLP}f} mm"

        return info + "\n"


    def GetAoV(self, useNominal=None, unitInDegrees=True, halfAngle=True, w=36.0, h=24.0):
        """
        Acquire the angle of view of the lens on a given imager. By default, the imager is assumed to be the standard 135 format still photography dimension, i.e., 36mmx24mm.

        :param useNominal: a nominal focal length, when provided, this will be used instead of the actual physical focal length.
        :param unitInDegrees: whether to use units in degrees.
        :param w: width of the imager.
        :param h: height of the imager.

        :return:  angle of view of the lens on the given imager.
        """

        if useNominal is not None:
            f = useNominal
        else:
            f = self.focalLength

        full_frame_diag = bd.hypot(w, h)

        # Angle of view formula: 2 * arctan(sensor_diag / (2 * focal_length))
        diag_rad = 2.0 * bd.arctan(full_frame_diag / (2.0 * f))
        w_rad =  2.0 * bd.arctan(w / (2.0 * f))
        h_rad = 2.0 * bd.arctan(h / (2.0 * f))

        mult = 0.5 if halfAngle else 1.0

        if unitInDegrees:
            return bd.rad2deg(bd.array([w_rad, h_rad, diag_rad])) * mult
        else:
            return bd.array([w_rad, h_rad, diag_rad]) * mult


    def SurfaceReport(self):
        info = "- Surface Info: \n"
        index = 1
        for i in self.surfaces:
            if(isinstance(i, Stop)):
                info += ("STOP" +
                         " \t{:.4f}".format(i.radius) +
                         " \t{:.3f}".format(i.thickness) +
                         "  \t\t\t\t" + str(i.material.name)+"\n")
            else:
                info += ("  " + str(index) + ":" +
                         " \t" +  "{:.4f}".format(i.radius) +
                         " \t\t" + "{:.3f}".format(i.thickness) +
                         "   \t" + str(i.material.category) +
                         " \t\t"  + str(i.material.name) + "\n")

            index += 1

        info = re.sub(r'(?<=\s)inf(?=\s)', 'INFINITY', info)

        return info


    def ComputeSeidel(self, fieldAngle=1.0, wavelength=LambdaLines["d"],
                      objectDistance=float("inf"), objectHeight=0.0,
                      pupilSemiDiameter=None, stopSemiDiameter=None, focusDistance=None):
        """Compute five monochromatic Seidel sums and per-surface contributions.

        Field angle is degrees, wavelength nm, and all lengths mm. At finite
        objectDistance use objectHeight instead of fieldAngle. The aperture
        defaults to the current entrance-pupil radius; stopSemiDiameter can
        instead explicitly normalize the marginal ray at the stop.
        objectHeight=None uses angular field at finite conjugates. focusDistance
        (mm, None matches objectDistance) defines a paraxial sensor reference;
        its defocus is excluded and the current prescription is held fixed.
        """
        return ComputeSeidel(self, fieldAngle, wavelength, objectDistance=objectDistance,
                             objectHeight=objectHeight, pupilSemiDiameter=pupilSemiDiameter, stopSemiDiameter=stopSemiDiameter,
                             focusDistance=focusDistance)


    def ComputeSeidelCoefficients(self, referenceField=1.0,
                                  wavelength=LambdaLines["d"],
                                  objectDistance=float("inf"),
                                  pupilSemiDiameter=None, stopSemiDiameter=None,
                                  focusDistance=None, referenceFieldUnits="degrees"):
        """Return field-independent wavefront coefficients at each surface.

        referenceField is nonzero: degrees at infinity or object height in mm
        at finite conjugates. The result retains reference-field Seidel sums
        and supports cumulative coefficients and selected-field evaluation.
        Use referenceFieldUnits="degrees" to preserve angular field across
        finite/infinite object distances. focusDistance (mm) defaults to the
        object distance; its paraxial defocus is excluded from the five terms.
        Configure focusing elements beforehand: this method does not move them.
        """
        return ComputeSeidelCoefficients(self, referenceField, wavelength,
                                         objectDistance, pupilSemiDiameter,
                                         stopSemiDiameter, focusDistance,
                                         referenceFieldUnits)


    def ComputeHigherOrder(self, maxOrder=7, referenceField=1.0,
                           wavelength=LambdaLines["d"], objectDistance=float("inf"),
                           pupilSemiDiameter=None, stopSemiDiameter=None,
                           referenceFieldUnits=None):
        """Spherical-lens Taylor ray contributions and system wavefront.

        Orders 3, 5 and 7; mm coefficients, nm wavelength. See
        Util.Analysis.HigherOrder.ComputeHigherOrder for pupil/field conventions.
        No lens update, clipping or sensor refocus is performed.
        """
        return ComputeHigherOrder(self, maxOrder, referenceField, wavelength,
                                  objectDistance, pupilSemiDiameter,
                                  stopSemiDiameter, referenceFieldUnits)


    def PlotSurfaceData(
            self,
            maxPower=None,
            PlotTrackLength=None,
            PlotAllPupilPoints=False,
            PlotTrackHeight=None,
            DisplayConfig=None,
            SeidelReferenceField=1.0,
            SeidelObjectDistance=float("inf"),
            SeidelFocusDistance=float("inf"),
            DataTrackHeight=None,
            LeftPadding=0.0,
            RightPadding=0.0,
    ):

        return PlotSurfaceData(
            self,
            maxPower=maxPower,
            PlotTrackLength=PlotTrackLength,
            PlotTrackHeight=PlotTrackHeight,
            PlotAllPupilPoints=PlotAllPupilPoints,
            DisplayConfig=DisplayConfig,
            SeidelReferenceField=SeidelReferenceField,
            SeidelObjectDistance=SeidelObjectDistance,
            SeidelFocusDistance=SeidelFocusDistance,
            DataTrackHeight=DataTrackHeight,
            LeftPadding=LeftPadding,
            RightPadding=RightPadding,
        )


    # ==================================================================
    """ ====================== Private Methods ===================== """
    # ==================================================================


    def _CatadioptricPropagate(self, rayBatch):

        propagatingForward = True

        for i in range(len(self.surfaces)):
            previousRI, isAfterMirror = self._FindPreviousRICata(i, rayBatch)

            rayBatch, _tir, _vig, _reflectedRB = self.surfaces[i].Trace(
                rayBatch,
                previousRI)

            if (self.surfaces[i].material.name == MIRROR):
                # Invert direction whenever encountering a mirror surface
                propagatingForward = not propagatingForward

            # The index of main RB is where they are after a surface
            rayBatch.SetIndex(i)

        return rayBatch, self.rayPath, None


    def _SetFirstElementPupil(self):
        """
        This method is for updating an afocal lens, which does not have a focal length. 
        """
        firstSD = 0

        # Set first element semi diameter to be whatever the first non-stop element has
        for i in range(len(self.surfaces)):
            if (not isinstance(self.surfaces[i], Stop)):
                firstSD = self.surfaces[i].clearSemiDiameter
                break 

        self.surfaces[self.stopIndex].EnforceSemiDiameter(firstSD)
        self.entrancePupil.SetFirstElementSD(firstSD)

        pupilPoint = bd.array([
            [ZERO,      ZERO,          self.surfaces[0].cumulativeThickness], 
            [firstSD,   ZERO,          self.surfaces[0].cumulativeThickness]
        ])

        self.entrancePupil.SetSamplePoints(pupilPoint)


    def _UpdateCatadioptric(self):
        self._SetFirstElementPupil()
        self._TraceFocalPrincipal()


    def _PartitionGroups(self):
        """
        Iterate through the surfaces, part them into lenses and groups. 
        """

        # Clear the previous record, if any 
        self.lenses = []
        self.groups = []
        self.groupMaxSemi = {}

        # ===================== Count the lenses =======================
        lens = []
        for i in range(len(self.surfaces)):
            if not isinstance(self.surfaces[i], Stop):
                if(not self.surfaces[i].IsAirMaterial()):
                    lens.append(i)
                    lens.append(i+1)
                    self.lenses.append(lens)
                    lens = []


        # ===================== Count the groups =======================
        currentInGroup = False
        currentGroup = []

        for i in range(len(self.surfaces)):
            if not isinstance(self.surfaces[i], Stop):
                if( not currentInGroup and not self.surfaces[i].IsAirMaterial()):
                    # The first surface of a group 
                    currentInGroup = True
                    currentGroup.append(i)
                    self.surfaces[i].isGroupTerminal = True

                elif(currentInGroup and self.surfaces[i].IsAirMaterial()):
                    # The last surface of a group 
                    currentInGroup = False
                    currentGroup.append(i)
                    self.surfaces[i].isGroupTerminal = True
                    self.groups.append(currentGroup)
                    currentGroup = []

                else:
                    currentGroup.append(i)

        self._PropagateRectangularFieldStops()
                
        largestR = 0 

        # ======= Find the largest semi diameter in each group ========
        for g in range(len(self.groups)):
            for s in self.groups[g]:
                if (largestR < self.surfaces[s].clearSemiDiameter):
                    largestR = self.surfaces[s].clearSemiDiameter
            self.groupMaxSemi.update({g: largestR})
            largestR = 0 

        # print(self.groupMaxSemi)


    def _PropagateRectangularFieldStops(self):
        """
        If any surface in a cemented group uses a rectangular field stop, the
        full group must use rectangular stops so the aperture and side walls
        stay consistent through the element.
        """

        for group in self.groups:
            hasRectangular = any(
                self.surfaces[s].fieldStop == FieldStopType.Rectangular
                for s in group
            )

            if hasRectangular:
                for s in group:
                    self.surfaces[s].fieldStop = FieldStopType.Rectangular


    def _DirectConnectPrevious(self, _index, sType=PBR.GLASS):

        if (sType == PBR.GLASS):
            boundary = ClearBoundary
        elif (sType == PBR.METAL):
            boundary = MetalBoundary


        # Remove the Longitudinal clear boundary
        self.surfaces[_index].clearBoundaryL = None
        self.surfaces[_index].clearBoundaryT = None
        previousSurfaceIndex = self._PreviousSurfaceIndex(_index)

        _C1 = SpatialCircle(self.surfaces[previousSurfaceIndex].sdCumulative, self.surfaces[previousSurfaceIndex].clearSemiDiameter)
        _C2 = SpatialCircle(self.surfaces[_index].sdCumulative, self.surfaces[_index].clearSemiDiameter)

        self.surfaces[_index].clearBoundaryT = boundary(_C1, _C2)


    def _BevelTowardsImageSpace(self, _index, _maxGroupSD, caller=1, sType=PBR.GLASS):
        """Requires given indexed surface to have a smaller SD than the surface in front of it

        :param _index: index of the surface in lens surface list.
        :param _maxGroupSD: maximum semi diameter of the current croup.
        :param caller: When caller is 1, it means caller sits at the positive side of the Z axis compare to the other surface. Since this method is intended for the last surface of a group, caller is defaulted at 1.
        """

        if(sType == PBR.GLASS):
            boundary = ClearBoundary
        elif(sType == PBR.METAL):
            boundary = MetalBoundary

        _imageSideIndex = _index if (caller == 1) else self._NextSurfaceIndex(_index)
        _objectSideIndex = _index if (caller == -1) else self._PreviousSurfaceIndex(_imageSideIndex)

        _C3 = SpatialCircle(self.surfaces[_imageSideIndex].sdCumulative,
                            self.surfaces[_imageSideIndex].clearSemiDiameter)
        _C1 = SpatialCircle(self.surfaces[_objectSideIndex].sdCumulative, _maxGroupSD)

        sdDifference = _maxGroupSD - self.surfaces[_imageSideIndex].clearSemiDiameter
        sdzDifference = self.surfaces[_imageSideIndex].sdCumulative - self.surfaces[_objectSideIndex].sdCumulative

        if (sdzDifference > sdDifference):
            _C2 = SpatialCircle(
                self.surfaces[_imageSideIndex].sdCumulative - sdDifference, _maxGroupSD)
        else:
            _C2 = SpatialCircle(
                self.surfaces[_imageSideIndex].sdCumulative,
                self.surfaces[_objectSideIndex].clearSemiDiameter - sdzDifference
            )

        # Last surface might already have boundaries created when processing previous surfaces, but the coverage may not be correct.
        if (self.surfaces[_imageSideIndex].clearBoundaryT is None) or (
                self.surfaces[_imageSideIndex].clearBoundaryL is None):
            self.surfaces[_imageSideIndex].clearBoundaryL = boundary(_C1, _C2)
            self.surfaces[_imageSideIndex].clearBoundaryT = boundary(_C2, _C3)


    def _BevelTowardsObjectSpace(self, _index, _maxGroupSD, caller=-1, sType=PBR.GLASS):
        """Requires given indexed surface to have a larger SD than the surface in front of it.

        :param _index: index of the surface in lens surface list.
        :param _maxGroupSD: maximum semi diameter of the current croup.
        :param caller: When caller is 1, it means caller sits at the positive side of the Z axis compare to the other surface. Since this method is intended for the first surface of a group, caller is defaulted at -1.
        """

        if (sType == PBR.GLASS):
            boundary = ClearBoundary
        elif (sType == PBR.METAL):
            boundary = MetalBoundary

        _objectSideIndex = _index if (caller == -1) else self._PreviousSurfaceIndex(_index)
        _imageSideIndex = _index if (caller == 1) else self._NextSurfaceIndex(_objectSideIndex)

        _C1 = SpatialCircle(self.surfaces[_objectSideIndex].sdCumulative,
                            self.surfaces[_objectSideIndex].clearSemiDiameter)

        # There must be a border at the next surface's SD z position
        _C3 = SpatialCircle(self.surfaces[_imageSideIndex].sdCumulative, _maxGroupSD)

        sdDifference = _maxGroupSD - self.surfaces[_objectSideIndex].clearSemiDiameter
        sdzDifference = self.surfaces[_imageSideIndex].sdCumulative - self.surfaces[_objectSideIndex].sdCumulative

        if (sdzDifference > sdDifference):
            _C2 = SpatialCircle(
                self.surfaces[_objectSideIndex].sdCumulative + sdDifference, _maxGroupSD)
        else:
            _C2 = SpatialCircle(
                self.surfaces[_objectSideIndex].sdCumulative,
                self.surfaces[_imageSideIndex].clearSemiDiameter - sdzDifference
            )

        self.surfaces[_imageSideIndex].clearBoundaryT = boundary(_C1, _C2)
        self.surfaces[_imageSideIndex].clearBoundaryL = boundary(_C2, _C3)


    def _CreateClearBoundary(self, createOuterBound=False) -> None:
        """Create clear boundaries for the lens. This includes the boundaries that connects surfaces and make each element sealed solids, and also mechanical parts lying in between the lens elements."""

        for surface in self.surfaces:
            surface.clearBoundaryL = None
            surface.clearBoundaryT = None
            surface.clearBoundaries = []

        self._CreateClearBoundaryInnerGroup()

        if createOuterBound:
            self._CreateClearBoundaryOuterGroup()


    def _CreateClearBoundaryInnerGroup(self) -> None:
        """Connect each surface to its predecessor within the same glass group."""

        for groupIndex, group in enumerate(self.groups):
            if self._GroupHasRectangularFieldStop(groupIndex):
                self._CreateRectangularClearBoundaryInnerGroup(groupIndex)
                continue

            for previousIndex, currentIndex in zip(group, group[1:]):
                previousSurface = self.surfaces[previousIndex]
                currentSurface = self.surfaces[currentIndex]

                if currentSurface.disableBoundaryL:
                    self._DirectConnectPrevious(currentIndex)
                elif currentSurface.clearSemiDiameter < previousSurface.clearSemiDiameter:
                    self._BevelTowardsImageSpace(currentIndex, previousSurface.clearSemiDiameter)
                elif currentSurface.clearSemiDiameter > previousSurface.clearSemiDiameter:
                    self._BevelTowardsObjectSpace(currentIndex, currentSurface.clearSemiDiameter, caller=1)
                else:
                    C1 = SpatialCircle(previousSurface.sdCumulative, previousSurface.clearSemiDiameter)
                    C2 = SpatialCircle(currentSurface.sdCumulative, currentSurface.clearSemiDiameter)
                    currentSurface.clearBoundaryL = ClearBoundary(C1, C2)


    def _CreateRectangularClearBoundaryInnerGroup(self, groupIndex) -> None:
        """
        Create four flat side boundaries between each adjacent pair of surfaces
        in a rectangular-aperture group.
        """

        group = self.groups[groupIndex]
        for s in group:
            self.surfaces[s].clearBoundaryL = None
            self.surfaces[s].clearBoundaryT = None
            self.surfaces[s].clearBoundaries = []

        for i in range(1, len(group)):
            previousIndex = group[i - 1]
            currentIndex = group[i]
            self.surfaces[currentIndex].clearBoundaries = \
                self._RectangularFlatBoundaryList(previousIndex, currentIndex)


    def _RectangularFlatBoundaryList(self, previousIndex, currentIndex):
        previousSurface = self.surfaces[previousIndex]
        currentSurface = self.surfaces[currentIndex]

        previousHalfX, previousHalfY = self._RectangularHalfSize(previousSurface)
        currentHalfX, currentHalfY = self._RectangularHalfSize(currentSurface)

        previousZ = self._RectangularFrontSurfaceBoundaryZ(previousSurface)
        currentZ = self._RectangularCurrentSurfaceBoundaryZ(currentSurface)

        return [
            ClearBoundaryFlat(bd.array([
                [ previousHalfX, -previousHalfY, previousZ],
                [ previousHalfX,  previousHalfY, previousZ],
                [ currentHalfX,   currentHalfY,  currentZ],
                [ currentHalfX,  -currentHalfY,  currentZ],
            ])),
            ClearBoundaryFlat(bd.array([
                [-previousHalfX,  previousHalfY, previousZ],
                [-previousHalfX, -previousHalfY, previousZ],
                [-currentHalfX,  -currentHalfY,  currentZ],
                [-currentHalfX,   currentHalfY,  currentZ],
            ])),
            ClearBoundaryFlat(bd.array([
                [-previousHalfX,  previousHalfY, previousZ],
                [ previousHalfX,  previousHalfY, previousZ],
                [ currentHalfX,   currentHalfY,  currentZ],
                [-currentHalfX,   currentHalfY,  currentZ],
            ])),
            ClearBoundaryFlat(bd.array([
                [ previousHalfX, -previousHalfY, previousZ],
                [-previousHalfX, -previousHalfY, previousZ],
                [-currentHalfX,  -currentHalfY,  currentZ],
                [ currentHalfX,  -currentHalfY,  currentZ],
            ])),
        ]


    def _RectangularCurrentSurfaceBoundaryZ(self, surface):
        _zMin, zMax = self._RectangularApertureZRange(surface)
        return zMax


    def _RectangularFrontSurfaceBoundaryZ(self, surface):
        zMin, _zMax = self._RectangularApertureZRange(surface)
        return zMin


    def _RectangularApertureZRange(self, surface):
        if hasattr(surface, "RectangularApertureZRange"):
            return surface.RectangularApertureZRange()

        sdZ = surface.sdCumulative
        vertexZ = surface.cumulativeThickness

        if sdZ is None:
            return vertexZ, vertexZ

        return bd.minimum(sdZ, vertexZ), bd.maximum(sdZ, vertexZ)


    def _RectangularHalfSize(self, surface):
        if hasattr(surface, "ySemi"):
            return surface.clearSemiDiameter, surface.ySemi

        halfSize = surface.clearSemiDiameter
        return halfSize, halfSize


    def _GroupHasRectangularFieldStop(self, groupIndex):
        return any(
            self.surfaces[s].fieldStop == FieldStopType.Rectangular
            for s in self.groups[groupIndex]
        )


    def _CreateClearBoundaryOuterGroup(self) -> None:
        """Create metalic clear boundaries that lay in between lens groups.
        These boundaries represent the lens barrel and other mechanical constructs."""


        for i in range(len(self.groups) - 1):

            currentGroupLastIndex = self.groups[i][-1]
            nextGroupFirstIndex = self.groups[i + 1][0]

            currentSurface = self.surfaces[currentGroupLastIndex]
            nextSurface = self.surfaces[nextGroupFirstIndex]

            C1 = SpatialCircle(currentSurface.sdCumulative, currentSurface.clearSemiDiameter)
            C2 = SpatialCircle(nextSurface.sdCumulative, nextSurface.clearSemiDiameter)

            # This happens when the current surface "encapsulates" the next one, in which case a metal boundary is not very useful to have, thus might as well just skip it.
            if (currentSurface.sdCumulative > nextSurface.sdCumulative):
                continue

            if(currentSurface.clearSemiDiameter > nextSurface.clearSemiDiameter):
                self._BevelTowardsImageSpace(nextGroupFirstIndex, currentSurface.clearSemiDiameter, caller=1, sType=PBR.METAL)

            elif(nextSurface.clearSemiDiameter > currentSurface.clearSemiDiameter):
                self._BevelTowardsObjectSpace(nextGroupFirstIndex, nextSurface.clearSemiDiameter, caller=1, sType=PBR.METAL)

            else:
                self.surfaces[nextGroupFirstIndex].clearBoundaryT = MetalBoundary(C1, C2)


    def _TracePupils(self, sampleCount=8, wavelength=LambdaLines['d']):
        """Image the same full-open stop through each side of the lens."""
        stop = self.surfaces[self.stopIndex]
        priorSD = self.surfaces[self.stopIndex - 1].clearSemiDiameter
        postSD = self.surfaces[self.stopIndex + 1].clearSemiDiameter
        stopSD = bd.minimum(priorSD, postSD) - AXIAL_ZERO
        if bd.isfinite(stop.clearSemiDiameter) and stop.apertureReferenceSemiDiameter is None:
            stopSD = bd.minimum(stopSD, stop.clearSemiDiameter)
        stop.apertureReferenceSemiDiameter = bd.copy(stopSD)
        heights = bd.linspace(ZERO, stopSD, sampleCount)

        self._TracePupil(self.entrancePupil, heights, wavelength, -1)
        self._TracePupil(self.exitPupil, heights, wavelength, 1)


    def _TracePupil(self, pupil, heights, wavelength, step):
        """Trace stop fans toward object space (-1) or image space (+1)."""
        stop = self.surfaces[self.stopIndex]
        adjacent = self.surfaces[self.stopIndex + step]
        inverted = step < 0
        indices = range(self.stopIndex + step, -1 if inverted else len(self.surfaces), step)
        pupil.SetFirstElementSD(self.surfaces[indices[-1]].clearSemiDiameter)
        pupil.sampleWavelength = wavelength
        coplanar = bd.isclose(stop.cumulativeThickness, adjacent.cumulativeThickness)
        upper = bd.array([ZERO, adjacent.clearSemiDiameter, adjacent.sdCumulative])
        lower = bd.array([ZERO, -adjacent.clearSemiDiameter, adjacent.sdCumulative])

        path = RayPath()
        intersections = []
        for height in heights:
            source = stop.frontVertex + bd.array([ZERO, height, ZERO])
            if coplanar:
                rays = EmitFromPointFullFrontal(source, wavelength=wavelength)
                if not inverted:
                    rays.value[:, 5] *= -1
            else:
                rays = EmitFromPoint(source, upper, lower, wavelength=wavelength)

            for i in indices:
                rays, _, _ = self.surfaces[i].NaiveTrace(
                    rays, self._FindPreviousRI(i, rays), inverted)
                if rays.IsNoneType():
                    break
            if rays.IsNoneType() or len(rays.value) < 2:
                break  # A fully clipped fan cannot define a pupil point.
            intersections.append(path.FindConvergingPoint(rays.Position(), -rays.Direction()))

        pupil.SetSamplePoints(bd.array(intersections))


    def _TraceFocalPrincipal(self):
        """Use the rear focus and principal plane for the working focal length."""
        self.focalPoint = self._TracePrincipalPlane(self.entrancePupil, self.rearPrincipalPlane)
        self.focalLength = self.focalPoint[Axis.Z.value] - self.rearPrincipalPlane.GetInnerZ()


    def _TracePrincipalPlane(self, pupil, plane, inverted=False, wavelength=LambdaLines['d']):
        """Intersect collimated incident rays with their emergent lines and fit the focus."""
        plane.sampleWavelength = wavelength
        rays = EmitFromObjectSpace(pupil.GetMaxPupilSize() / TWO, numRays=15,
                                   wavelength=wavelength, halfSide=True)
        indices = range(len(self.surfaces))
        if inverted:
            rays.value[:, 2] = self.totalAxialLength - rays.value[:, 2]
            rays.value[:, 5] *= -1
            indices = reversed(indices)

        path = RayPath()
        path.Append(rays)
        for i in indices:
            if self._hasMirrorElement:
                previousRI, _ = self._FindPreviousRICata(i, rays)
            else:
                previousRI = self._FindPreviousRI(i, rays)
            rays, tir, vig = self.surfaces[i].NaiveTrace(rays, previousRI, inverted)
            path.Append(rays, tir, vig)

        path = path.PruneAll()
        position, direction = path.ExitingPairs()
        mirror = bd.array([1, -1, 1])
        focus = path.FindConvergingPoint(bd.vstack([position, position * mirror]),
                                         bd.vstack([direction, direction * mirror]))

        intersections = path.EndToEndIntersection()
        intersections = intersections[~bd.any(bd.isnan(intersections), axis=1)]
        # The axial ray is undeviated. Use the nearest off-axis intersection for its depth.
        inner = intersections[bd.argmin(TransversalDistance(intersections))]
        axial = bd.array([ZERO, ZERO, inner[Axis.Z.value]])
        plane.SetSamplePoints(bd.vstack([intersections, axial]))
        return focus


    def _FindPreviousRI(self, index, raybatch):
        """
        Find the refractive index of the previous surface. 
        """

        if (index == 0 or isinstance(self.surfaces[index-1], Stop)):
            # Initial surface or immediately after the STOP
            return self.env.RI(raybatch.Wavelength())

        else:
            previousIndex = self._PreviousSurfaceIndex(index)


            return self.surfaces[previousIndex].RI(raybatch.Wavelength())


    def _FindPreviousRICata(self, index, raybatch):
        """
        Find the refractive index of the previous surface. This method is specifically for catadioptric optics, which has a mirror material that requires a repetition of the surface in front of it.
        """


        if (index == 0):
            # Initial surface returns environment material
            return self.env.RI(raybatch.Wavelength()), False
        else:
            previousIndex = self._PreviousSurfaceIndex(index)
            if self.surfaces[previousIndex].material.name == MIRROR:
                # print("    RI lookup: Last surface is mirror")
                # if last surface is a mirror, get the one before it
                pPrevious = self._PreviousSurfaceIndex(previousIndex)
                return self.surfaces[pPrevious].RI(raybatch.Wavelength()), True
            else:
                return self.surfaces[previousIndex].RI(raybatch.Wavelength()), False


    def _PreviousSurfaceIndex(self, index):

        if(index == 0):
            return 0

        else:
            if(isinstance(self.surfaces[index-1], Stop) and (not self._hasMirrorElement)):
                return self._PreviousSurfaceIndex(index - 1)
            else:
                return index-1


    def _NextSurfaceIndex(self, index):

        if(index == len(self.surfaces)-1):
            return index

        else:
            if (isinstance(self.surfaces[index+1], Stop)):
                return self._NextSurfaceIndex(index + 1)
            else:
                return index+1


    def _ZeroCondition(self, index):
        """In some cases, a previous surface may have 0 thickness, i.e., it is directly on top of the current surface. This method tries to detect this condition"""

        if(self.surfaces[index-1].thickness==0 and not isinstance(self.surfaces[index-1], Stop)):
            # Check if the previous surface is not a Stop and has a 0 thickness
            return index-1, index

        elif(self.surfaces[index-1].thickness==0 and
             isinstance(self.surfaces[index - 1], Stop) and
             self.surfaces[index-2].thickness==0):
            # It is reasonable to assume there's only 1 Stop
            return True

        return False


    def _BounceReflection(self, reflectedRB):
        """
        Iterate through each surface, calculate the reflection inside the surface, including the clear boundaries.
        """
        returnRB = RayBatch(None)
        holderRB = RayBatch(None)

        # For the reflected lights at the first surface (i=0), they are just gone and there is no point in trying to deal with them, thus starting at index 1
        for i in range(1, len(self.surfaces)):

            # Placeholder to avoid scope error
            _reflectedRB = RayBatch(None)

            """========================================================================="""
            # Find the rays that are in the current surface space
            inSurfaceRB = reflectedRB.GetRaysAt(i-1)

            _surfaceRB, _tir, _vig, _reflectedRB = self.surfaces[i].Trace(
                inSurfaceRB,
                self._FindPreviousRI(i, inSurfaceRB),
                reflection = True,
                useClearBoundary = True)

            # _surfaceRB would be the ones that entered surface i
            _surfaceRB.SetIndex(i)

            returnRB.Merge(_surfaceRB)

            """========================================================================="""

            # Reset inSurfaceRB and append the reflected rays if previous step generated any
            inSurfaceRB = reflectedRB.GetRaysAt(i - 1)
            if _reflectedRB is not None: inSurfaceRB.Merge(_reflectedRB)

            # Try to find the ones that will interact with the previous surface
            _surfaceRB, _tir, _vig, _reflectedRB = self.surfaces[i - 1].Trace(
                inSurfaceRB,
                self._FindPreviousRI(i - 1, inSurfaceRB),
                inverted = True,
                reflection = True,
                useClearBoundary = False)

            # _surfaceRB are rays that are refracted into the next space
            _surfaceRB.SetIndex(i - 2)
            if _reflectedRB is not None and not _reflectedRB.IsNoneType():
                _reflectedRB.SetIndex(i - 1)

            returnRB.Merge(_surfaceRB)
            returnRB.Merge(_reflectedRB)


        return returnRB, None


    def _BounceReflectionAlt(self, reflectedRB):
        """Iterate through each surface, calculate both reflection and refractions."""

        if reflectedRB is None or reflectedRB.IsNoneType():
            return RayBatch(None), RayBatch(None)

        holderRB = RayBatch(None)

        # Use this as a holder RB for iterations. I hate how things have to be this complicated and how Cupy likely will make a mess out of this variable due to their memory management...
        iterRB = RayBatch(None)

        """======================= Propagate backwards ======================="""
        # From last surface back toward the first, carrying each surface's backward reflection into the previous surface's space by refraction.
        for i in range(len(self.surfaces) - 1, 0, -1):


            # Reflected rays are indexed by the space before surface i, which is i - 1.
            # Get only the rays facing backward and merge them into the backward propagation RB.
            iterRB.Merge(reflectedRB.GetRaysAt(i - 1).GetDirectionalRay(False))

            if iterRB.IsNoneType():
                continue

            previousSurfaceIndex = i - 1

            # Trace these rays at the previous surface, i.e., send them backward.
            iterRB, _tir, _vig, _reflectedRB = self.surfaces[previousSurfaceIndex].Trace(
                iterRB,
                self._FindPreviousRI(previousSurfaceIndex, iterRB),
                inverted=True,
                reflection=True,
                useClearBoundary=False
            )

            #print("Reflected in ", i ,"th surface: ", _reflectedRB.PolarizedRadiance().sum())

            # The iterRB should now be in the previous surface space
            iterRB.SetIndex(previousSurfaceIndex - 1)
            if _reflectedRB is not None and not _reflectedRB.IsNoneType():
                _reflectedRB.SetIndex(previousSurfaceIndex)

            # Append the reflected rays in this surface into the return RB for record. During the backward propagation, holder is only used to hold the scatter reflections in each surface tracing.
            holderRB.Merge(_reflectedRB)

            if not holderRB.IsNoneType():
                holderRB.RadiantKill()

        # After the backward tracing is done, append the iterRB into the holder as well. holder now should have both the scattered reflections in each surface and the refracted rays that reached the first surface from the last.
        holderRB.Merge(iterRB)

        #print("Total rad forward: ", holderRB.GetDirectionalRay().PolarizedRadiance().sum())
        #print("Total rad backward: ", holderRB.GetDirectionalRay(False).PolarizedRadiance().sum())

        # Since iterRB is already appended into the main holder, it's safe to reset it for next iteration.
        iterRB = RayBatch(None)

        #print("Inside alt method: \n" + holderRB.SurfaceDistributionInfo())
        #print(holderRB.value.shape)

        #self.DrawLens() #Drawcall ========================================================================
        #SetUnifScale(50)  # Drawcall ========================================================================
        #AddXYZ()  # Drawcall ========================================================================
        #RemoveBG()  # Drawcall ========================================================================

        remainRB = RayBatch(None)
        """======================= Propagate forwards ======================="""
        # Starting from the first physical surface, carry the backward-reflected rays forward through the stack, together with any forward-facing content already present in reflectedRB at each surface.
        for i in range(1, len(self.surfaces)):


            # Get rays in the currently surface space that are also facing to the image side, then merge these rays into the iterRB
            if not holderRB.IsNoneType():
                iterRB.Merge(holderRB.GetRaysAt(i - 1).GetDirectionalRay())
            iterRB.Merge(reflectedRB.GetRaysAt(i - 1).GetDirectionalRay())

            if iterRB.IsNoneType():
                continue

            #print("=== Rad at ", i, " before forward prop size ", iterRB.GetRaysAt(i-1).value.shape, " with rad",  iterRB.GetRaysAt(i-1).PolarizedRadiance().sum())
            #print("At surface index ", i)


            #DrawRaybatch(iterRB.GetRaysAt(i-1), lLength=1)#Drawcall ========================================================================

            # Send the iterRB forward (towards image direction)
            iterRB, _tir, _vig, _reflectedRB = self.surfaces[i].Trace(
                iterRB,
                self._FindPreviousRI(i, iterRB),
                reflection=True,
                useClearBoundary=True
            )

            iterRB.SetIndex(i)
            if _reflectedRB is not None and not _reflectedRB.IsNoneType():
                _reflectedRB.SetIndex(i - 1)

            # Put the unused rays into remainRB
            remainRB.Merge(_reflectedRB)

            if not remainRB.IsNoneType():
                remainRB.RadiantKill()

            #DrawRaybatch(iterRB.GetRaysAt(i), lLength=1)#Drawcall ========================================================================
            #plt.draw()#Drawcall ========================================================================
            #plt.pause(10)#Drawcall ========================================================================

            #print("    Rad at ", i, " after forward prop ", iterRB.GetRaysAt(i).value.shape, " with rad", iterRB.GetRaysAt(i).PolarizedRadiance().sum())

        return iterRB, remainRB


    def _PropagateReflectedThrough(self, reflectedRB):
        """
        Propagate the rays in reflectedRB in each surface through the lens.
        """
        returnRB = RayBatch(None)

        for i in range(1, len(self.surfaces)):


            # Find the rays that are in the current surface space.
            # Since the index means "which surface is the ray located after", a minus one is needed.
            inSurfaceRB = reflectedRB.GetRaysAt(i-1)
            returnRB.Merge(inSurfaceRB)

            if returnRB.IsNoneType():
                continue

            # Explicitly disable the reflection
            returnRB, _tir, _vig, _reflectedRB = self.surfaces[i].Trace(
                    returnRB,
                    self._FindPreviousRI(i, returnRB),
                    reflection = False)

            returnRB.SetIndex(i)
            returnRB.RadiantKill()

        return returnRB


    def IsPhysicalSurface(self, index):
        """
        Quick check whether the given surface index corresponds to a physical surface.
        """

        givenSurface = self.surfaces[index]

        return not isinstance(givenSurface, Stop)


    def IsMirrorSurface(self, index):
        return self.surfaces[index].material.name == "MIRROR"


    def _ClearNominalAperture(self):
        """Restore the prescription before changing the limit or tracing again."""
        stop = self.surfaces[self.stopIndex]
        stop.clearSemiDiameter = self._originalStopSD
        self._originalStopSD = None
        stop.apertureShape = None
        stop.apertureShapeSemiDiameter = None
        for pupil in (self.entrancePupil, self.exitPupil):
            pupil.fullOpenScale = 1.0
            if pupil.clearSemiDiameter is not None:
                pupil.SetPupilSize(pupil.GetMaxPupilSize() / TWO)
        self.fNumber = self.focalLength / self.entrancePupil.GetMaxPupilSize()


    def _ApplyNominalAperture(self):
        if self.nominalAperture is None:
            return
        tracedNumber = self.focalLength / self.entrancePupil.GetMaxPupilSize()
        if self.nominalAperture > tracedNumber:
            stop = self.surfaces[self.stopIndex]
            self._originalStopSD = stop.clearSemiDiameter
            if stop.apertureReferenceSemiDiameter is not None:
                # SetAperture may already have stopped the lens down.
                self._originalStopSD = bd.maximum(self._originalStopSD, stop.apertureReferenceSemiDiameter)
            scale = tracedNumber / self.nominalAperture
            self.entrancePupil.fullOpenScale = scale
            self.exitPupil.fullOpenScale = scale
            self.SetAperture(self.nominalAperture)





if __name__ == "__main__":
    pass

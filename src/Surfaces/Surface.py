

from enum import Enum
import matplotlib.pyplot as plt

from Util.Backend import backend as bd 
from Util.Backend import constant, USE_JIT
from Util.Sampling import CircularDistribution, RandomEllipticalDistribution
from Util.Misc import Magnitude, ArrayMagnitude, Normalized, ArrayNormalized, PointsInTriangle
from Util.Globals import ORIGIN, OBJ_FACING, ZERO, ONE, TWO, INFINITY, Axis, SURFACE_COLOR, BOUNDARY_COLOR, MIRROR
from Util.PltPlot import DrawSpherical, DrawSphericalRectangular, DrawPoints, DrawDirection, DrawNormal, DrawRaybatch, SetUnifScale, RemoveBG, AddXYZ, DrawEllipse, DrawClearBoundary, DrawSphericalInner
from Raytracing.Refraction import Refract
from Raytracing.Reflection import Reflect
from Raytracing.Polarization import DielectricCoherency, InterfaceCoherency
from Raytracing.RayBatch import RayBatch 
from Raytracing.Raypath import RayPath
from Raytracing.Emission import EmitField
from Material import Material 

from .SurfaceModulator import Dust
from .OnionRing import OnionRing

if USE_JIT:
    from Kernels.Intersections import PlaneIntersection, SphericalIntersection
    from Kernels.Transmission import Transmit

class CurvatureType(Enum):
    Standard = 0      # Spherical element
    EvenAspheric = 1  # Common ASPH 
    Cylindrical = 2   # For Anamorphic
    Parabolic = 3     # Mostly for reflective optics 


# Field stop constrains the rays to a certain area, out of area rays are vignetted.
# This is also used to define the boundary of each surface. A typicaly spherical surface has a circular boundary, thus circular field stop. Some surfaces, such as anaomorphics, have rectangular field stops. Additionally, the imager typically also has a rectangular field stop.
class FieldStopType(Enum):
    Circular = 0
    Rectangular = 1


# ==================================================================
""" ============================================================ """
# ==================================================================


"""
All the methods that calculate raybatch related results should return 3 parts:
-  Refraction rays (or direct resul). 
-  Reflection rays (or secondary result). 
-  Vignetted rays. 
"""



class Surface:
    """
    Standard spherical surface. 
    """
    def __init__(self, r, t, sd, m = "AIR", disableL=False):
        self.radius = constant(r)
        self.thickness = constant(t)
        self.clearSemiDiameter = constant(sd)
        self.material = Material(m)

        """Longitudinal-direction clear boundary. This has a higher priority than the tangential direction, i.e., it may happen that the surface has only this longitudinal direction and no tangential direction."""
        self.clearBoundaryL = None 
        # This could be assigned during lens update, if needed 


        """Tangential-direction clear boundary. While it is called tangential, it may not be entirely perpendicular to the optical axis, it could also be chamfered."""
        self.clearBoundaryT = None 
        # This could be assigned during lens update, if needed 


        """List of four plane clear boundaries along the four directions for rectangular shaped surface."""
        self.clearBoundaries = []


        """This flag makes the surface clear boundary to directly connects to the previous one's semi diameter edge. Effectively removing Longitudinal CB abd leaving only the Tangential one"""
        self.disableBoundaryL = disableL


        """When flagged, this surface will only act as a stop and no longer alters the direction of the incident rays """
        self.stopOnly = False

        """Some surfaces might have a hole in the middle, minAperture is reserved for that case. It is effective the inner semi-clear-diameter"""
        self.minAperture = None

        """Whether this surface share the same optical axis as the lens"""
        self.IsOnAxis = True
        # By default, the surface is treated to have the same optical axis as the lens

        """Position of the center of the surface in world space, vector (x, y, z)"""
        self.frontVertex = None 

        """Distance from front vertex to the origin, scaler t_z""" 
        self.cumulativeThickness = None 

        """Position of the center of radius, vector (x, y, z)"""
        self.radiusCenter = None 
        
        """Thickness or z location of the clear semi diameter edge, scaler t_sd"""
        self.sdCumulative = None

        """Whether this surface is the starting or ending surface of a group"""
        self.isGroupTerminal = False

        """Local optical axis of the surface, normalized vector (x, y, z)"""
        self._axis = OBJ_FACING
        # By default, it is parallel to Z and facing object side

        """Vector pointing from radius center to the front vertex"""
        self._radiusDirection = None

        """Inverse transform matrix to offset the incident when the surface is off axis"""
        self._inverseTransform = None
        self._forwardTransform = None
        # Assumes X-Y-Z rotation order, gimbal lock is possible at extreme cases

        """Type of the curvature. By default it is standard spherical surface"""
        self.cType = CurvatureType.Standard


        self.coating = None

        self.dusts = None
        self.onionRing = None


        """Master strength switch for haze effect. If 0, skip entirely."""
        self.hazeSigma = 0

        """Wider lateral cone 0 <-> 1 tighter forward haze"""
        self.hazeForwardBias = 0

        """Scalar loss in [0, 1], where 0 means no loss and 1 means full loss."""
        self.hazeTransmissionLoss = 0


        self.fieldStop = FieldStopType.Circular

        
    # ==============================================================
    """ ====================== Setting up ====================== """
    # ==============================================================


    def SetCumulative(self, cumulativeT):
        """
        Given the cumulative thickness, calculate the vertices. This is for when the surface share the same optical axis with the lens. 
        """
        cumulativeT = bd.array(cumulativeT)

        # The local optical axis remains the same as OBJ FACING 
        self.cumulativeThickness = cumulativeT
        self.frontVertex = bd.array([ZERO, ZERO, cumulativeT])
        self.radiusCenter = bd.array([ZERO, ZERO, cumulativeT + self.radius])  
        self._radiusDirection = self.frontVertex - self.radiusCenter

        if(self.radius == INFINITY):
            # When r=inf, the cumulative thickness at the edge is the same as the cumulative thickness of the vertex. 
            self.sdCumulative = cumulativeT
        else:
            self.sdCumulative = cumulativeT + self.radius + bd.sqrt(self.radius**TWO - self.clearSemiDiameter**TWO) * bd.sign(-self.radius)


    def SetVertices(self, frontVtx, radiusVtx):
        """
        Given the front vertex and center of radius, calculate the cumulative thickness and the local optical axis. This is for when the surface is not on the optical axis of the lens. 
        """

        # If this is called, it is sufficient to believe that 
        # the surface is not on the same optical axis with the lens. 
        self.IsOnAxis = False 

        self.frontVertex = frontVtx
        self.radiusCenter = radiusVtx
        self._radiusDirection = self.frontVertex - self.radiusCenter

        self.cumulativeThickness = Magnitude(self.frontVertex - ORIGIN)
        self._axis = Normalized(self.frontVertex - self.radiusCenter)

        # This semi diameter thickness might be inaccurate, due to potnetial transformation of the surface.
        self.sdThickness = self.cumulativeThickness + self.radius + bd.sqrt(self.radius**TWO - self.clearSemiDiameter**TWO) * bd.sign(-self.radius)
        


    def LocalTransform(self, translation=bd.array([0, 0, 0]), rotation=bd.array([0, 0, 0])):
        """
        Set up a local transform of the surface. This transform affects mostly the imaging result and is generally skipped during initial prescription data calculation. In a way, it is more like random manufacturing error.

        :param translation: Translation array (x, y, z) in millimeter.
        :param rotation: Rotation array (x, y, z) in degrees.
        """

        # Degrees -> radians
        rx, ry, rz = rotation * (bd.pi / 180.0)

        cx, sx = bd.cos(rx), bd.sin(rx)
        cy, sy = bd.cos(ry), bd.sin(ry)
        cz, sz = bd.cos(rz), bd.sin(rz)

        # Standard axis rotation matrices
        Rx = bd.identity(3)
        Rx[1, 1], Rx[1, 2] = cx, -sx
        Rx[2, 1], Rx[2, 2] = sx, cx

        Ry = bd.identity(3)
        Ry[0, 0], Ry[0, 2] = cy, sy
        Ry[2, 0], Ry[2, 2] = -sy, cy

        Rz = bd.identity(3)
        Rz[0, 0], Rz[0, 1] = cz, -sz
        Rz[1, 0], Rz[1, 1] = sz, cz

        # Forward local-to-world rotation:
        # first X, then Y, then Z
        R = Rz @ Ry @ Rx

        # Since _inverseTransform is used to transform incident rays into
        # the surface-local frame, store the inverse rigid transform:
        #
        # X_world = R * X_local + t
        # X_local = R^T * (X_world - t)
        #
        R_inv = R.T
        t_inv = -R_inv @ translation

        M = bd.identity(4)
        M[:3, :3] = R_inv
        M[:3, 3] = t_inv

        self._inverseTransform = M
        self._forwardTransform = bd.identity(4)
        self._forwardTransform[:3, :3] = R
        self._forwardTransform[:3, 3] = translation


    def AddDust(self, dustCount=2, pupilDist=0.2, maxSize=.01, maxOpacity=1, primaryEffect=1):
        self.dusts = Dust(dustCount, pupilDist)
        self.dusts.maxSize = maxSize
        self.dusts.maxOpacity = maxOpacity
        self.dusts.frontVertex = self.frontVertex
        self.dusts.semiDiameter = self.clearSemiDiameter
        self.dusts.primaryEffect = primaryEffect
        self.dusts.Generate()


    def AddOnionRing(self):
        self.onionRing = OnionRing()
        self.onionRing.frontVertex = self.frontVertex
        self.onionRing.semiDiameter = self.clearSemiDiameter
        self.onionRing.Generate()


    # ==============================================================
    """ ===================== Calculations ===================== """
    # ==============================================================


    def RI(self, wavelength):
        return self.material.RI(wavelength)


    def ParaxialGeometry(self):
        """Return vertex curvature and r^4 sag coefficient in mm units."""
        curvature = 1.0 / float(self.radius)
        return curvature, curvature**3 / 8.0


    def SampleParaxialAperture(self, sampleCount):
        """Sample the finite front aperture at the vertex plane for ideal rendering."""
        return RandomEllipticalDistribution(self.clearSemiDiameter, self.clearSemiDiameter,
                                            sampleCount, self.frontVertex[2], groupByPoint=True)


    def TraceParaxial(self, rayBatch, matrix):
        """Clip forward rays at this centered vertex plane and apply its refraction matrix."""
        position = rayBatch.Position()
        direction = rayBatch.Direction()
        forward = direction[:, 2] > 0
        slope = direction[:, :2] / bd.where(forward, direction[:, 2], 1.0)[:, None]
        vertexZ = self.frontVertex[2]
        distance = vertexZ - position[:, 2]
        position[:, :2] += distance[:, None] * slope
        position[:, 2] = vertexZ
        clear = forward & (distance >= 0) & self._ApertureMask(position)
        outgoing = RayBatch(rayBatch.value[clear])
        position = position[clear]
        outgoing.SetPosition(position)
        c, d = matrix[1]
        if c != 0.0 or d != 1.0:
            direction = direction[clear]
            direction[:, :2] = c * position[:, :2] + d * slope[clear]
            direction[:, 2] = 1.0
            outgoing.SetDirection(ArrayNormalized(direction))
        return outgoing


    def DrawSurface(self, DrawBoundary=True):

        if self.fieldStop == FieldStopType.Rectangular:
            DrawSphericalRectangular(
                self.radius,
                self.clearSemiDiameter*2,
                self.clearSemiDiameter*2,
                self.cumulativeThickness,
                minAperture=self.minAperture,
                surfaceColor=SURFACE_COLOR,
            )
        elif self.minAperture is None:
            DrawSpherical(
                self.radius,
                self.clearSemiDiameter,
                self.cumulativeThickness,
                surfaceColor=SURFACE_COLOR,
                )
        else:
            DrawSphericalInner(
                self.radius,
                self.clearSemiDiameter,
                self.minAperture,
                self.cumulativeThickness,
                surfaceColor=SURFACE_COLOR,
            )
        
        if(DrawBoundary and self.clearBoundaryL is not None):
            self.clearBoundaryL.DrawSurface()

        if(DrawBoundary and self.clearBoundaryT is not None):
            self.clearBoundaryT.DrawSurface()

        if(DrawBoundary and len(self.clearBoundaries) > 0):
            for boundary in self.clearBoundaries:
                boundary.DrawSurface()


    def zRange(self):
        """
        Return the range of the surface on the optical axis, presume the surface is on the optical axis. If the surface is off axis, the return result may be undefined. 

        :return: the vertex z and the edge z value of the surface. 
        """

        vertexZ = self.frontVertex[Axis.Z.value]

        if(self.radius is INFINITY):
            return vertexZ, vertexZ # edge z will be the same as vertex z when r is infinity 

        # Only calculate edge z when r is not inf
        edgeZ = bd.sqrt(self.radius**2 - self.clearSemiDiameter**2)

        if(self.radius > 0):
            edgeZ = vertexZ - edgeZ
        elif(self.radius < 0):
            edgeZ = vertexZ + edgeZ

        return vertexZ, edgeZ
        

    def IsAirMaterial(self):
        """
        If this surface is followed by air as material. 
        """
        return self.material.name == "AIR"

        
    def Intersection(self, incidentRaybatch):
        """
        Given a raybatch, calculate the intersection of these rays on this surface and return the intersection coordinates. 

        :param incidentRaybatch: RayBatch that will be tested for intersection.

        :return: An array of intersections, a bull secondary array, the bool array of vignetted.
        """

        if(self.radius == INFINITY):
            return self._PlaneIntersection(incidentRaybatch)
        else:
            return self._SphericalIntersection(incidentRaybatch)
        

    def Normal(self, intersections):
        """
        Given the intersections, calculate the normal direction on these intersection points. 
        The intersections must be on the surface, otherwise the result may be undefined. 

        :param intersections: points on the surface. 

        :return: Normalized normals of the intersection points on this surface. 
        """
        # TODO: consider adding the raybatch as an argument and use it to calculate the right normal direction 
        if(self.radius == INFINITY):
            copied = bd.array([ZERO, ZERO, -ONE])
            return bd.tile(copied, (intersections.shape[0], 1))
        else:
            return ArrayNormalized(intersections - self.radiusCenter)


    def SampleFromClearAperture(self, sampleCount=32):
        """
        Sample points uniformly over the circular clear aperture (radius = clearSemiDiameter), all lying on the plane z = self.sdCumulative.
        This method would be useful for either single surface testing or when the surface itself is treated as the pupil and sampled by the emission source.

        :param sampleCount: number of points to sample
        :return: (N, 3) array of 3D points on the semi-diameter plane
        """

        # Radius of the circular clear aperture
        R = self.clearSemiDiameter

        # Draw uniform samples over the unit disk via polar coordinates
        # Use sqrt for r to make density uniform over area
        u = bd.random.random(sampleCount)
        v = bd.random.random(sampleCount)
        r = R * bd.sqrt(u)
        theta = constant(2.0 * bd.pi) * v

        x = r * bd.cos(theta)
        y = r * bd.sin(theta)

        # All points lie on the semi-diameter z plane
        z = bd.full(sampleCount, self.sdCumulative)

        # Assemble (N, 3)
        samples = bd.stack((x, y, z), axis=1)

        # TODO: add self._inverseTransform and field stop support

        return samples


    def CrossSection(self, planeOrientation):
        """
        Given a plane, return the expression of the surface on this plane.
        Mostly for initial setup of the lens. 
        """

        pass 


    def NaiveTrace(self, incidentRaybatch, previousRI, inverted=False):
        """
        Given a raybatch, deal with the primary reaction this surface has. For an refractive element, only calculate the refractions, vingette and TIR are returned but not calculated. 
        """

        if (self.material.name == "MIRROR"):
            rayBatch, _tir, _vig, _reflectedRB = self.TraceMirror(incidentRaybatch, previousRI, inverted, False)
            return rayBatch, _tir, _vig


        # 1) Geometric intersection and vignetting
        intersections, _temp, boolVig = self.Intersection(incidentRaybatch)

        # If everything is vignetted, just return an empty RayBatch
        if intersections.shape[0] == 0:
            emptyRB = RayBatch(None)
            # No non-vignetted rays => TIR mask length 0
            TIR = bd.zeros(0, dtype=bd.bool_)
            return emptyRB, TIR, boolVig

        # 2) Orient normals against the incident rays.
        normals = self.Normal(intersections)
        normals[bd.sum(incidentRaybatch.Direction()[~boolVig] * normals, axis=1) > 0] *= -1

        # DrawNormal(intersections, normals) # Draw call ======================

        # 3) Restrict to non-vignetted rays
        directions = incidentRaybatch.Direction()[~boolVig]
        currentRI = self.material.RI(incidentRaybatch.Wavelength()[~boolVig])
        previousRI = previousRI[~boolVig]

        # Swap indices if rays hit from the back side
        if inverted:
            # print("    Is inverted")
            currentRI, previousRI = previousRI, currentRI

        # print("    RI comparison current: ", currentRI[0], " previous: ", previousRI[0])

        # 4) Snell refraction for non-vignetted rays
        refracted, TIR, _temp = Refract(directions, normals, previousRI, currentRI)
        # TIR has shape (M,) where M = number of non-vignetted rays

        # 5) Additional "vignetting": drop rays whose refracted z-component
        #    flips sign relative to the incoming propagation direction.
        incoming_sign_z = bd.sign(directions[~TIR][:, 2])
        refracted_sign_z = bd.sign(refracted[:, 2])
        flipped = incoming_sign_z != refracted_sign_z

        # Treat flipped rays as "bad" just like TIR
        bad = TIR[~TIR] | flipped
        good = ~bad

        # 6) Build the outgoing ray batch from the good rays only
        out_values = bd.copy(incidentRaybatch.value[~boolVig][~TIR][good])
        outRB = RayBatch(out_values)
        outRB.SetPosition(intersections[~TIR][good])
        outRB.SetDirection(refracted[good], transport=False)
        outRB.SetRadianceTerms(DielectricCoherency(
            incidentRaybatch.RadianceTerms()[~boolVig][~TIR][good],
            directions[~TIR][good], normals[~TIR][good], refracted[good],
            previousRI[~TIR][good], currentRI[~TIR][good]))

        # 7) Return:
        #    - RayBatch for rays that refract forward and are not vignetted or TIR
        #    - TIR-like mask for non-vignetted rays (now also marks flipped rays)
        #    - geometric vignette mask for all incoming rays (unchanged length N)
        rejected = TIR.copy()
        rejected[~TIR] |= flipped
        return outRB, rejected, boolVig


    def Trace(self, incidentRaybatch, previousRI, inverted=False, reflection=False, useClearBoundary=False):
        """
        Deal with all the reactions the rays have upon reaching the surface. This includes: 
        - Refraction. The main contributor to image formation. 
        - Reflection. Including both mirror, specular, and diffuse reflection, also consider the polarization based on the Fresnel equation. 
        - Vignette. Rays that are vignetted from the main imaging surface may enter the lens barrel and absorbed, or reflected again by the clear boundaries. 
        This is the main method that should be called when tracing rays through the lens to acquire an image.

        :param incidentRaybatch: main raybatch at question. 
        :param previousRI: array representing the RI of the surface before that, i.e., the RI of the medium the rays are currently in. 
        :param inverted: bool for whether the rays are aiming from behind.
        :param reflection: bool for whether to calculate reflections.
        :param useClearBoundary: bool for whether to consider clear boundaries in tracing.

        :return: a raybatch of primary imaging rays (typically refracted), a bool array indicating TIR, a bool array indicating vignetted, and a raybatch that contains all the stray rays
        """

        if self._inverseTransform is None or incidentRaybatch.value is None:
            return self._TraceLocal(incidentRaybatch, previousRI, inverted, reflection, useClearBoundary)

        localRB = RayBatch(incidentRaybatch.value.copy()).Transform(self._inverseTransform)
        mainRB, tir, vignetted, strayRB = self._TraceLocal(localRB, previousRI, inverted, reflection, useClearBoundary)
        if mainRB.value is not None:
            mainRB.Transform(self._forwardTransform)
        if strayRB is not None and strayRB.value is not None:
            strayRB.Transform(self._forwardTransform)
        return mainRB, tir, vignetted, strayRB

    def _TraceLocal(self, incidentRaybatch, previousRI, inverted=False, reflection=False, useClearBoundary=False):
        if (self.material.name == MIRROR):
            return self.TraceMirror(incidentRaybatch, previousRI, inverted, reflection)



        # First find the intersections 
        intersections, _temp, boolVig = self.Intersection(incidentRaybatch)


        if(self.stopOnly):
            incidentRaybatch = incidentRaybatch.Mask(~boolVig)
            TIR = bd.zeros_like(incidentRaybatch.Wavelength()).astype(bool)
            return incidentRaybatch, TIR, boolVig, None

        normals = self.Normal(intersections)
        clear = ~boolVig
        # Boolean indexing gives transmission its own writable copy of the rays.
        incoming = incidentRaybatch.value[clear]
        n1 = self.material.RI(incoming[:, 6])
        n2 = previousRI[clear]
        # If the ray hits from the behind, RI needs to be swapped 
        if(inverted):
            n1, n2 = n2, n1

        if USE_JIT and not reflection and self.onionRing is None:
            transmitted, TIR = Transmit(incoming, intersections, normals, n2, n1)
            mainRB = RayBatch(transmitted)
        else:
            directions = incoming[:, 3:6]
            normals[bd.sum(directions * normals, axis=1) > 0] *= -1
            if self.onionRing is not None:
                normals = self.onionRing.NormalBlend(normals, intersections)

            refracted, TIR, _temp = Refract(directions, normals, n2, n1)
            mainRB = RayBatch(incoming[~TIR])
            mainRB.SetPosition(intersections[~TIR])
            mainRB.SetDirection(refracted, transport=False)
            mainRB.SetRadianceTerms(DielectricCoherency(
                mainRB.RadianceTerms(), directions[~TIR], normals[~TIR], refracted,
                n2[~TIR], n1[~TIR]))

        strayRB = None


        if(reflection):
            # These reflected are the reflected component form the refracted due to fresnel
            reflected = Reflect(directions, normals)

            strayRB = RayBatch(incoming[~TIR])
            strayRB.SetPosition(intersections[~TIR])
            strayRB.SetDirection(reflected[~TIR], transport=False)
            strayRB.SetRadianceTerms(DielectricCoherency(
                strayRB.RadianceTerms(),
                directions[~TIR], normals[~TIR], reflected[~TIR],
                n2[~TIR], n1[~TIR], reflection=True))


            # TIR are the reverted selection
            tirRB = RayBatch(incoming[TIR])
            tirRB.SetPosition(intersections[TIR])
            tirRB.SetDirection(reflected[TIR], transport=False)
            tirRB.SetRadianceTerms(DielectricCoherency(
                tirRB.RadianceTerms(),
                directions[TIR], normals[TIR], reflected[TIR],
                n2[TIR], n1[TIR], reflection=True))


            if self.coating is not None:
                strayRB = self.coating.ReflectionModulate(strayRB)


            # Copy the vignetted rays to prepare for clear boundary check 
            vigRB = RayBatch(bd.copy(incidentRaybatch.value[boolVig]))


            if (useClearBoundary and
                    self.fieldStop == FieldStopType.Rectangular and
                    len(self.clearBoundaries) > 0 and
                    self._ScalarBool(bd.any(boolVig)) and
                    (not inverted)):

                vigReflRB = self._TraceRectangularClearBoundaries(vigRB, previousRI[boolVig])
                strayRB = self._MergeRayBatches(strayRB, vigReflRB)

            elif( useClearBoundary and
                    (self.clearBoundaryL is not None) and
                    self._ScalarBool(bd.any(boolVig)) and
                    (not inverted)):

                vigReflRBL, _NonInterMask = self.clearBoundaryL.Trace(vigRB, previousRI[boolVig])
                if(self.clearBoundaryT is not None and self._ScalarBool(bd.any(_NonInterMask))):
                    # Theoeretically, if there is a tansverse boundary, then the vignetted rays that are not intersected with the longitudinal boundary should intersect with the transverse boundary. 
                    # Create an RB using the rays that did not intersect L boundary
                    vigReflRBT = vigRB.Mask(~_NonInterMask)
                    vigReflRBT, _ = self.clearBoundaryT.Trace(vigReflRBT, previousRI[boolVig][~_NonInterMask])

                    vigReflRBL = vigReflRBL.Merge(vigReflRBT)

                # These clear boundary reflections may also contain their own TIR
                strayRB = strayRB.Merge(vigReflRBL)
                
            strayRB = strayRB.Merge(tirRB)


        mainRB = self._HazePass(mainRB)
        # if self.onionRing is not None:
        #     mainRB = self.onionRing.Modulate(mainRB)
        if self.dusts is not None:
           mainRB = self.dusts.Modulate(mainRB)

        return mainRB, TIR, boolVig, strayRB


    def TraceMirror(self, incidentRaybatch, previousRI, inverted=False, reflection=False, useClearBoundary=False):
        """
        Simple mirror trace:
        - Find intersections
        - Mask rays outside clear semi-diameter (handled by Intersection -> _FieldStopMask)
        - Reflect valid rays and return
        """

        intersections, _temp, boolVig = self.Intersection(incidentRaybatch)

        normals = self.Normal(intersections)

        directions = incidentRaybatch.Direction()[~boolVig]

        reflected = Reflect(directions, normals)

        out_values = bd.copy(incidentRaybatch.value[~boolVig])
        mainRB = RayBatch(out_values)
        mainRB.SetPosition(intersections)
        mainRB.SetDirection(reflected, transport=False)
        # Ideal conductor convention: r_s=-1, r_p=+1 in the local s/p frames.
        mainRB.SetRadianceTerms(InterfaceCoherency(
            incidentRaybatch.RadianceTerms()[~boolVig], directions, normals,
            reflected, -1.0, 1.0))

        # No TIR when surface is literally a mirror
        TIR = bd.zeros(mainRB.Wavelength().shape[0], dtype=bd.bool_)

        return mainRB, TIR, boolVig, None


    def GetInfo(self):
        """
        Get the information of this surface.
        """

        info = "Spherical surface " +\
            "\nRadius: " + str(self.radius) +\
            "\nThickness: " + str(self.thickness) +\
            "\nSemi-diameter: " + str(self.clearSemiDiameter)

        return info


    # ==================================================================
    """ ====================== Private Methods ===================== """
    # ==================================================================

    def _HazePass(self, raybatch, wavelengthScale=True):
        """
        Cheap stochastic haze model.

        No consideration of the uneven distribution of the haze on the surface. Optically local haze or fungus spots tend to disappear on the final image, their effects are only obvious when diffraction and interference is included, which the current framework does not perform in the propagation stage.
        """

        # Behavior:
        # - Some rays are always left completely unchanged
        # - Affected rays receive a small forward-scatter perturbation
        # - The angular distribution is center-peaked ("upside-down droplet"): most perturbed rays stay close to the ordinary refracted direction, while stronger haze mainly broadens the outer base rather than shifting the whole bundle.

        if (self.hazeSigma == 0):
            return raybatch

        dirs = raybatch.Direction()
        rayCount = dirs.shape[0]
        if rayCount == 0:
            return raybatch

        eps = 1e-12

        #sigma = bd.abs(self.hazeSigma)
        #forwardBias = bd.clip(self.hazeForwardBias, ZERO, ONE)
        #transmissionLoss = bd.clip(self.hazeTransmissionLoss, ZERO, ONE)

        # Decide which rays are affected at all.
        # Keep a true untouched population even when sigma > 0. This prevents the entire image from being uniformly "defocused".
        # pScatter rises with sigma but never reaches 1.0 unless sigma becomes extremely large.
        pScatter = self.hazeSigma / (self.hazeSigma + 1.0)

        affectMask = bd.random.random(rayCount) < pScatter

        # Early out if no rays happened to scatter this pass
        if not bd.any(affectMask):
            return raybatch

        # Build a unit perturbation direction perpendicular to the ray.
        noise = bd.random.normal(0.0, 1.0, dirs.shape)

        # Remove axial component so perturbation is angular, not longitudinal
        noise -= bd.sum(noise * dirs, axis=1, keepdims=True) * dirs

        noiseNorm = bd.linalg.norm(noise, axis=1, keepdims=True)
        noiseNorm = bd.maximum(noiseNorm, eps)
        noise = noise / noiseNorm

        # Bias toward forward direction if desired
        perturbDir = (ONE - self.hazeForwardBias) * noise + self.hazeForwardBias * dirs
        perturbDir = ArrayNormalized(perturbDir)

        # Center-peaked radial law.
        # Use radius = sigma * U^k, with k > 1 so the PDF is highest near 0 and tapers outward.
        # This makes the "droplet" peak remain at the ordinary direction, while larger sigma mostly spreads the base.
        u = bd.random.random((rayCount, 1))

        # Higher exponent -> more center-peaked.
        # Tie it mildly to forwardBias so stronger forward bias stays tighter.
        peakExp = 2.0 + 4.0 * self.hazeForwardBias

        radius = self.hazeSigma * (u ** peakExp)

        # Optional mild wavelength dependence
        if wavelengthScale:
            wl = raybatch.Wavelength().reshape(-1, 1)
            wl = bd.maximum(wl, 1.0)
            wlScale = bd.sqrt(550.0 / wl)
            radius *= wlScale

        # Zero out untouched rays exactly
        radius *= affectMask.reshape(-1, 1)

        # Apply perturbation and re-normalize.
        newDirs = dirs + radius * perturbDir
        newDirs = ArrayNormalized(newDirs)

        raybatch.SetDirection(newDirs)

        # Optional transmission loss only for rays that actually scatter. Untouched rays remain fully untouched.
        if self.hazeTransmissionLoss > 0:
            throughput = ONE - self.hazeTransmissionLoss
            aff = affectMask.astype(raybatch.value.dtype)
            raybatch.RadianceChange(ONE - aff + aff * throughput)

        return raybatch


    def _PlaneIntersection(self, incomingRaybatch):
        """
        Given a plane, calculate the intersection of the rays on the plane.
        """
        if USE_JIT:
            return PlaneIntersection(incomingRaybatch.value, self.frontVertex, self._axis, self._ApertureMask)

        position = incomingRaybatch.Position()
        direction = incomingRaybatch.Direction()

        # 1) Ray–plane denominator (one per ray)
        denom = bd.dot(direction, self._axis)

        # 2) Parallel (or numerically near-parallel) rays cannot hit
        parallel_mask = bd.isclose(denom, 0)

        # 3) Solve for parameter t along the ray
        t = bd.dot((self.frontVertex - position), self._axis) / bd.where(parallel_mask, 1, denom)

        # 4) Valid “forward” hits must have t >= 0 and not be parallel
        forward_mask = (~parallel_mask) & (t >= 0)

        # 5) Compute all intersection points (some may be invalid)
        intersections_all = position + t[:, bd.newaxis] * direction

        # 6) Field-stop test at the geometric hit points
        fsMask = self._ApertureMask(intersections_all)

        # 7) Final validity = forward & inside field stop
        valid = forward_mask & fsMask

        # 8) Return intersections for valid rays; vignette mask for all rays
        #    (TIR mask is unused by callers; keep a sane shape anyway)
        intersections = intersections_all[valid]
        tir_mask = bd.zeros(intersections.shape[0]).astype(bd.bool_)  # unused placeholder
        vig_mask = ~valid

        return intersections, tir_mask, vig_mask


    def _SphericalIntersection(self, incomingRaybatch):
        """
        Given a spherical surface, calculate the intersection of the rays on the surface.
        """
        if USE_JIT:
            return SphericalIntersection(incomingRaybatch.value, self.radiusCenter, self.radius, self._ApertureMask)

        position = incomingRaybatch.Position()
        direction = incomingRaybatch.Direction()


        # Translate to sphere's local space
        oc = position - self.radiusCenter
        
        # Match the asphere proxies and JIT path at large object distances.
        a = bd.sum(direction * direction, axis=1)
        projection = bd.sum(oc * direction, axis=1)
        cross = bd.cross(oc, direction)
        discriminant = a * self.radius * self.radius - bd.sum(cross * cross, axis=1)
    
        # Some rays are not going to interset with the sphere at all, select only the ones that will have an intersection with the sphere  
        intersetIndices = discriminant > 0

        # print("theoretical inter: ", bd.sum(intersetIndices))

        # Calculate t values
        offset = bd.sqrt(bd.maximum(discriminant, 0.0))
        t1 = (-offset - projection) / a
        t2 = (offset - projection) / a

        # This t value is to determine which side of the spherical surface is the right intersection 
        t = t1 
        mask = bd.sign(self.radius) != bd.sign(direction[:, 2])
        t[mask] = t2[mask]

        # Intersection points
        p = position[intersetIndices] + t[intersetIndices][:, bd.newaxis] * direction[intersetIndices]

        #DrawPoints(p)

        # Among the spherical intersections, some will be outside of this surface, select only the ones that do land on the surface based on the clear semi diameter 
        clear = self._ApertureMask(p)

        # Vector and line are different, it might happen that the line intersect with the sphere but the vector does not. Here t1 and t2 are used to judge if the vector itself actually does not intersect 
        clear &= ~((t1[intersetIndices]<0) & (t2[intersetIndices]<0))

        intersetIndices[intersetIndices] = clear

        # print("Actual intersection ", bd.sum(intersetIndices))

        return p[clear], \
            bd.zeros(p.shape[0]).astype(bd.bool_), \
            ~intersetIndices


    def _ApertureMask(self, intersections):
        """
        Given the intersections, filter out the ones that are outside the clear aperture. If there is an inner aperture then add that into the calculation as well.
        """
        # TODO: add tilt shift handling here
        if self.fieldStop == FieldStopType.Rectangular:
            halfWidth = self.clearSemiDiameter / TWO
            halfHeight = self.clearSemiDiameter / TWO
            result = (bd.abs(intersections[:, Axis.X.value]) < halfWidth) & \
                (bd.abs(intersections[:, Axis.Y.value]) < halfHeight)
        else:
            result = bd.sqrt(intersections[:, 0]**TWO + intersections[:, 1]**TWO) < self.clearSemiDiameter

        if self.minAperture is not None:
            result &= bd.sqrt(intersections[:, 0]**TWO + intersections[:, 1]**TWO) > self.minAperture

        return result


    def _TraceRectangularClearBoundaries(self, incidentRaybatch, previousRI):
        boundaries = self._RectangularClearBoundaryList()

        if len(boundaries) == 0 or incidentRaybatch.value.shape[0] == 0:
            return RayBatch(bd.copy(incidentRaybatch.value[:0]))

        remainingRB = RayBatch(bd.copy(incidentRaybatch.value))
        remainingRI = bd.copy(previousRI)
        reflectedRB = RayBatch(None)

        for boundary in boundaries:
            if remainingRB.value is None or remainingRB.value.shape[0] == 0:
                break

            boundaryRB, hitMask = boundary.Trace(remainingRB, remainingRI)
            reflectedRB = self._MergeRayBatches(reflectedRB, boundaryRB)

            if not self._ScalarBool(bd.any(~hitMask)):
                break

            remainingRB = RayBatch(bd.copy(remainingRB.value[~hitMask]))
            remainingRI = remainingRI[~hitMask]

        return reflectedRB


    def _RectangularClearBoundaryList(self):
        if len(self.clearBoundaries) > 0:
            return [boundary for boundary in self.clearBoundaries if boundary is not None]

        return [
            boundary for boundary in (self.clearBoundaryL, self.clearBoundaryT)
            if boundary is not None
        ]


    def _MergeRayBatches(self, baseRB, addRB):
        if addRB is None or addRB.value is None or addRB.value.shape[0] == 0:
            return baseRB

        if baseRB is None or baseRB.value is None or baseRB.value.shape[0] == 0:
            return addRB

        return baseRB.Merge(addRB)


    def _ScalarBool(self, value):
        if hasattr(value, "get"):
            return bool(value.get())

        return bool(value)



def main():

    testRP = RayPath()

    sampleTar = CircularDistribution(zDepth=3) * bd.array([22, 22, 1])
    testRB = EmitField(30, 0, distance=50, sampleTargets=sampleTar)
    testRP.Append(testRB, None, None)
    airMaterial = Material()

    testSurface1 = Surface(45, 1, 22, "E-KZFH1")
    testSurface1.SetCumulative(3)
    testSurface2 = Surface(-50, 1, 22)
    testSurface2.SetCumulative(17)

    testRB, _tir, _vig, reflectedRB = testSurface1.Trace(testRB, airMaterial.RI(testRB.Wavelength()))
    # DrawDirection(reflectedRB.Position(), reflectedRB.Direction(), lineColor="purple", lineLength=2)# ============ Draw call
    # print(reflectedRB.PolarizedRadiance())
    testRB.SetIndex(0)
    testRP.Append(testRB, _tir, _vig)

    testRB, _tir, _vig, reflectedRB = testSurface2.Trace(testRB, testSurface1.RI(testRB.Wavelength()))
    # DrawDirection(reflectedRB.Position(), reflectedRB.Direction(), lineColor="purple", lineLength=2)# ============ Draw call
    # print(reflectedRB.PolarizedRadiance())
    testRB.SetIndex(1)
    testRP.Append(testRB, _tir, _vig)

    testSurface1.DrawSurface()
    testSurface2.DrawSurface()
    testRP.DrawPath(omitIncident=False)
    #DrawRaybatch(testRB, lLength=53, arrowRatio=0)
    SetUnifScale(50)
    #AddXYZ()
    RemoveBG()
    plt.show()


if __name__ == "__main__":
    main()

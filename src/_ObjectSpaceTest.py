

import time
import matplotlib.pyplot as plt

from Util.Backend import backend as bd
from Util.Backend import backend_name
from Util.ImageIO import ImageConversion, SaveAsEXR
from Util.PltPlot import DrawRaybatch, AddXYZ, SetUnifScale, DrawPoints, RemoveBG, DrawNormal
from Util.Misc import ProgressBar
from Util.DiaphragmSVG import SingleEndPinnedDiaphragm
from src.Util.ColorPDF import ColorPDF
from src.ZmxReader import LensFromZmx
from Util.SpatialEllipse import SpatialCircle
from Util.Misc import RectPath

from Imagers.Standard import StdImager
from ObjectSpace.Image2DFlat import Image2DFlat
from ObjectSpace.ImageVariDepth import Image2DVariDepth
from ObjectSpace.Attenuator import  DepthVisualizer
from ObjectSpace.Fog import FogAttenuator
from ExampleLenses import Biotar50mmf14, CanonEF50mmf12L
from src.Surfaces.EvenAspheric import EvenAspheric
from src.Util.Globals import INFINITY
from Raytracing.Emission import EmitField
from Surfaces.MetalBoundary import MetalBoundary
from Surfaces.Surface import Surface


def FocusFalloffLenSelect(lensPath, renderTime = 20*60, focusDistance=5000, filename = r"NewPDF", aperture=None, realTimeUpdate = False):

    from ObjectSpace.ImageVariDepth import  Image2DVariDepth
    from Imagers.Film import Film
    from Util.ColorPDF import ColorPDF

    print("Currently using ", backend_name)

    imSource = Image2DVariDepth()
    imSource.LoadFromEXR(RectPath(r"resources/FocusFalloffGrid.exr"))

    lens = LensFromZmx(RectPath(lensPath)).GetLens()
    lens.UpdateLens()
    if aperture is not None:
        lens.SetAperture(aperture)

    #sr = ColorPDF()
    #sr.normGainB = 1.25
    #imager = Film(sr, lens.BestFocusBFD(focusDistance))
    imager = StdImager(lens.BestFocusBFD(focusDistance))
    imager.SetLensLength(lens.totalAxialLength)
    image = imager.AcquireEmpty()

    iterationCount = 0
    start = time.time()
    if (realTimeUpdate):
        plt.ion()  # Turn on interactive mode
        fig, ax = plt.subplots()
        im = ax.imshow(ImageConversion(image, flipH=True))


    while (True):
        recorder = time.time()
        mainRB = imSource.EmitSamplesToward(lens.entrancePupil.GetSamplePoints(512), 20480)
        # mainRB = fog.Attenuate(mainRB)
        # mainRB = att.ColorizeDepthZones(mainRB, 5000, 20000)
        #mainRBZ = att.Attenuate(mainRB)
        print("Creating RB took ", time.time() - recorder)
        recorder = time.time()

        mainRB, mainRP, reflectedRB = lens.Propagate(mainRB, reflection=False)
        print("Propagating RB took ", time.time() - recorder)
        recorder = time.time()

        #mainRBZ, mainRP, reflectedRB = lens.Propagate(mainRBZ, reflection=False)
        #print(mainRB.ToString(30))

        image = imager.IntegralRays(mainRB, baseImg=image, polarized=False)
        #imageZ = imager.IntegralRays(mainRBZ, baseImg=image, polarized=False)
        print("Integral image took ", time.time() - recorder)
        recorder = time.time()

        if (realTimeUpdate):
            print("Max value ", bd.max(image))
            im.set_data(ImageConversion(image, flipV=True, maxModifier=0.1))
            plt.draw()
            plt.pause(0.01)

            # print(source.sampleRecord)
        elapsed = time.time() - start
        ProgressBar(elapsed / renderTime, 100)
        iterationCount += 1

        print("House keep took ", time.time() - recorder)


        if (elapsed > renderTime):
            image /= 100
            global FrameCount
            fn = filename
            SaveAsEXR(image, r"resources/Results", fn+str(focusDistance))
            #SaveAsEXR(imageZ, r"resources/Results", fn+"Z")

            break

        recorder = time.time()


def ElementShiftTarget():
    from ImagingSystem import ImagingSystem
    from Imagers.PDA import PDA
    from Imagers.Standard import StdImager
    from ObjectSpace.Image2DFlat import Image2DFlat

    lensC1 = LensFromZmx(RectPath(r"resources/Zmx/Helios-44.zmx")).GetLens()
    lensC1.AddSurfaceDefect(0.2)
    lensC2 = LensFromZmx(RectPath(r"resources/Zmx/Helios-44.zmx")).GetLens()
    lensC2.AddSurfaceDefect(0.2)
    lensC2.surfaces[2].LocalTransform(bd.array([0.8, 0, 0]))
    lensC2.surfaces[3].LocalTransform(bd.array([0.8, 0, 0]))
    lensC2.surfaces[4].LocalTransform(bd.array([0.8, 0, 0]))

    objectIm = Image2DFlat()
    objectIm.distance = 13500
    objectIm.LoadFrom8BitPNG(RectPath(r"resources/Target.png"))

    D1 = PDA(horiPx=2560)
    D2 = PDA(horiPx=2560)

    IS1 = ImagingSystem(lensC1, D1)
    IS1.object = objectIm
    IS2 = ImagingSystem(lensC2, D2)
    IS2.object = objectIm

    #IS1.Render(focusDistance=1350, renderTime=8 * 60, fileName="Target")
    IS2.Render(focusDistance=1350, renderTime=12 * 60, fileName="TargetT")


def SoftFocusSim():
    from ObjectSpace.ImageStack import ExampleStackSpotGrid
    from ImagingSystem import ImagingSystem
    from Imagers.PDA import PDA
    from Imagers.Standard import StdImager

    lensC1 = LensFromZmx(RectPath(r"resources/Zmx/CanonFD85f2.8SoftFocus.zmx")).GetLens(configuration=1)
    lensC1.AddSurfaceDefect(0.2)
    lensC2 = LensFromZmx(RectPath(r"resources/Zmx/CanonFD85f2.8SoftFocus.zmx")).GetLens(configuration=2)
    lensC2.AddSurfaceDefect(0.2)

    print(lensC2.GetInfo())
    print(lensC2.BestFocusBFD(1390))

    D1 = PDA(horiPx=2560)
    D2 = PDA(horiPx=2560)

    IS1 = ImagingSystem(lensC1, D1)
    IS1.object = ExampleStackSpotGrid(horizontalAoV=lensC1.GetAoV()[0]*2)

    IS2 = ImagingSystem(lensC2, D2)
    IS2.object = ExampleStackSpotGrid(horizontalAoV=lensC2.GetAoV()[0]*2)

    # IS1.Render(focusDistance=1890, renderTime=32 * 60, fileName="Canon85")
    IS2.Render(focusDistance=1300, renderTime=36 * 60, fileName="Canon85SFT")


def LensPolarization():
    from ImagingSystem import ImagingSystem
    from Imagers.PDA import PDA
    from Imagers.Standard import StdImager
    from Imagers.PolSensor import PolSensor
    from ObjectSpace.ImageStack import ExampleStackSpotGrid
    from Util.Globals import RefreshRNG
    import time

    lens = LensFromZmx(RectPath(r"resources/Zmx/Elmarit28f2.8.zmx")).GetLens()  # SonnarOptonContax50f1.5 CanonNFD50f1.4 Hologon15f8

    lens.AddSurfaceDefect(0.2)

    imager = PolSensor(horiPx=540,  w = 36, h = 27)
    PolIS = ImagingSystem(lens, imager)
    PolIS.sourcePerSample = 7000

    PolIS.T_Polarization(objectDistance=13500, focusDistance=1350,  renderTime=32 * 60, fileName="PolTest")
    # PolIS.ISO12233(objectDistance=13500, focusDistance=1350, renderTime=16 * 60, fileName="temp")


def ZonalRender():
    from ImagingSystem import ImagingSystem
    from Imagers.PDA import PDA
    from Imagers.Standard import StdImager
    Sonnar = LensFromZmx(
        RectPath(r"resources/Zmx/CanonNFD50f1.4.zmx")).GetLens()  # SonnarOptonContax50f1.5 CanonNFD50f1.4
    Sonnar.AddSurfaceDefect(0.2)

    imager = StdImager(horiPx=6000)
    SonnarIS = ImagingSystem(Sonnar, imager)
    # SonnarIS.object = ExampleStackSpotGrid(36, gridRatio=0.9)
    SonnarIS.SpotGridParaxial( objectDistance=13500, focusDistance=1500, renderTime=4* 60, zonal=[0.8, 0.9], ratio=0.9, fileName="DoubleGaussPa0.9")
    SonnarIS.SpotGrid(objectDistance=13500, focusDistance=1500, renderTime=8 * 60, zonal=[0.8, 0.9], ratio=0.9,fileName="DoubleGauss0.9")

    for i in range(10):
        lower = i / 10
        upper = (i + 1) / 10
        # SonnarIS.SpotGridParaxial(objectDistance=13500, focusDistance=1500, renderTime=4 * 60, zonal=[lower, upper], ratio=0.9,fileName="SonnarZPara" + str(lower))
        #SonnarIS.SpotGrid(objectDistance=13500, focusDistance=1500, renderTime=8 * 60, zonal=[lower, upper], ratio=0.9, fileName="SonnarZ"+str(lower))


def ZonalAssembly():
    from src.Util.SpotImgCropping import RunSpotCropping

    outputs = RunSpotCropping(
        focalLength=49.97645,
        ratio=0.9,
        direction="diagonal",
        layout="horizontal",
        boxSize=(3.0, 3.0),
        padding=0.25,
    )


def SingleImgRens():
    from ImagingSystem import ImagingSystem
    from ObjectSpace.ImageStack import ImageStack, ExampleStack3D
    from Util.Globals import RefreshRNG

    lens = LensFromZmx(RectPath(r"resources/Zmx/Elmarit90f2.8.zmx")).GetLens()
    print(lens.GetInfo())
    imager = StdImager(horiPx=1920)
    IS = ImagingSystem(lens, imager)

    FG = Image2DVariDepth()
    FG.horizontalAoV = lens.GetAoV(halfAngle=False)[0]
    FG.LoadFromEXR(r"resources/LeicaFG.exr")
    IS.singleObject = FG

    RefreshRNG(435789)
    IS.SingleLayerAlpha(focusDistance=1500, renderTime=2 * 60, fileName="leicaSingleEXRSaveTest", flareGlare=False)


def ISAnamorphicTest():
    from ImagingSystem import ImagingSystem
    from ObjectSpace.ImageStack import ImageStack, ExampleStack3D
    from Util.Globals import RefreshRNG
    from ExampleLenses import Cooke_i_S35_40mm_NaiveCoating


    # Create or load a lens
    # lens = LensFromZmx(RectPath(r"resources/Zmx/Elmarit90f2.8.zmx")).GetLens()
    #lens = LensFromZmx(RectPath(r"resources/Zmx/CanonEF50f1.2L.zmx")).GetLens()
    lens = LensFromZmx(RectPath(r"resources/Zmx/iS35_2x_40mm.zmx")).GetLens(exchangeAxis=True)
    lens.AddSurfaceDefect()
    lens = Cooke_i_S35_40mm_NaiveCoating()

    # Instantiate an imager, adjust its attributes
    imager = StdImager(horiPx=1920)
    imager.LoadS35Preset()
    imager.ScaleWH(0.9)

    # Read input images
    # FG = Image2DVariDepth()
    # Pass in the lens angle of view to establish the scene size
    # FG.horizontalAoV = lens.GetAoV(halfAngle=False)[0]
    # FG.LoadFromEXR(r"resources/LeicaFG.exr")
    # BG = Image2DVariDepth()
    # BG.horizontalAoV = lens.GetAoV(halfAngle=False)[0]
    # BG.LoadFromEXR(r"resources/LeicaBG.exr")

    # Load images into a stack, more efficient this way
    # exampleStack = ImageStack()
    # exampleStack.AddImage(BG, "BG")
    # exampleStack.AddImage(FG, "FG")


    # Assemble an imaging system
    IS = ImagingSystem(lens, imager)
    # Set the scene
    IS.object = ExampleStack3D(28)
    # Aside from a stack, many other classes in ObjectSpace can also be passed in here

    RefreshRNG(3452345)
    # Render the scene into an image
    IS.Render(focusDistance=1000, renderTime=4*60, fileName="EvennessTest4MinNewExp", realTimeUpdate=False, flareGlare=False)
    # IS.RenderFlareOnly(focusDistance=1000, renderTime= 40 * 60, fileName="AnamorphicBlueShort", realTimeUpdate=False, flareGlare=True)


def ISSphericalTest():
    from ImagingSystem import ImagingSystem
    from ObjectSpace.ImageStack import ImageStack, ExampleStack3D, ExampleStackSpotGrid
    from ObjectSpace.Points import PointsSource
    from ExampleLenses import ZeissHologon15mmf8
    from Util.Globals import RefreshRNG
    from Imagers.PDA import PDA

    lens = LensFromZmx(RectPath(r"resources/Zmx/RetinaHeligon35f5.6.zmx")).GetLens() # Batis85f1.8 Helios-44 Vivitar28mmf2Pt
    # lens = ZeissHologon15mmf8()
    lens.AddSurfaceDefect()

    # S1 = Surface(bd.inf, 3, 22, "UVIR")
    # S2 = Surface(bd.inf, 0.1, 22 )
    # lens.AddRearGroup([S1, S2])
    # lens.UpdateLens()


    # imager = PDA(horiPx=2560, w = 56, h = 56)
    imager = PDA(horiPx=2560)
    imager.tUVIR = 1.5
    # imager.lensModel = "Xenon 80mm f/4"
    imager.ISO = 100
    # imager.gain = 64
    # imager.focalLength = 58
    # imager.aperture = 2
    # imager = StdImager(horiPx=2560)

    xAngle = 32 / 2 # 0.9 * lens.GetAoV()[0]  # Horizontal
    yAngle = 32 / 2 # 0.9 * lens.GetAoV()[1]  # Vertical
    gridPointSource = PointsSource()
    gridPointSource.isCartesian = False
    gridPointSource.GenerateGridSpots(xAngle, yAngle, dist=20000, sampleField=9)

    IS = ImagingSystem(lens, imager)
    # IS.object = gridPointSource
    # IS.object = ExampleStack3D()
    IS.object = ExampleStackSpotGrid(lens.GetAoV(halfAngle=False)[0], gridRatio=0.9)
    # IS.object.Resize(450)

    RefreshRNG(3452345)
    # Render the scene into an image
    IS.Render(focusDistance=880, renderTime=48*60, fileName="RetinaRod35_48min", realTimeUpdate=False, flareGlare=False)
    # IS.SpotGrid(objectDistance=1500, focusDistance=1500, renderTime=4*60, fileName="SummicronNewPDF")
    # IS.T_Lightfield(maxRayCount=300000, fileName="docs/LightFieldJupiter.lfb")
    # IS.RenderFlareOnly(focusDistance=1000, renderTime= 40 * 60, fileName="AnamorphicBlueShort", realTimeUpdate=False, flareGlare=True)


def HeliosComparison():
    from ImagingSystem import ImagingSystem
    from Imagers.PDA import PDA
    from Imagers.Standard import StdImager
    from ObjectSpace.ImageStack import ExampleStackSpotGrid
    from Util.Globals import RefreshRNG
    import time

    Sonnar =  LensFromZmx(RectPath(r"resources/Zmx/SonnarOptonContax50f1.5.zmx")).GetLens() #SonnarOptonContax50f1.5 CanonNFD50f1.4
    Sonnar.AddSurfaceDefect(0.2)

    imager = StdImager(horiPx=6000)
    SonnarIS = ImagingSystem(Sonnar, imager)
    # SonnarIS.object = ExampleStackSpotGrid(36, gridRatio=0.9)
    # SonnarIS.Render( focusDistance=1350, renderTime=4 * 60, fileName="SonnarNewGrid", realTimeUpdate=False)

    SonnarIS.SpotGrid(objectDistance=13500, focusDistance=1500, renderTime=8 * 60, zonal=[0, 0.15], ratio=0.9, fileName="SonnarZ100p")

    return
    # Create or load a lens
    Helios = LensFromZmx(RectPath(r"resources/Zmx/Helios-44.zmx")).GetLens()
    Helios.AddSurfaceDefect(0.2)

    Biotar = LensFromZmx(RectPath(r"resources/Zmx/Biotar58mmf2.zmx")).GetLens()
    Biotar.AddSurfaceDefect(0.2)

    imager = PDA(horiPx=2560)
    imager.tUVIR = 2.5

    BiotarIS = ImagingSystem(Biotar, imager)
    BiotarIS.object = ExampleStackSpotGrid(36, gridRatio=0.89)

    HeliosIS = ImagingSystem(Helios, imager)
    HeliosIS.object = ExampleStackSpotGrid(36, gridRatio=0.89)

    RefreshRNG(25353)
    print("\nScene rendering example for Biotar")
    BiotarIS.Render(focusDistance=1350, renderTime=4 * 60 * 60, fileName="BiotarSceneGrid", realTimeUpdate=False, flareGlare=False)
    print("\nScene rendering example for Helios")
    HeliosIS.Render(focusDistance=1350, renderTime=4 * 60 * 60, fileName="HeliosSceneGrid", realTimeUpdate=False, flareGlare=False)


def DualSystemTest():
    from DualSystem import DualSystem
    from ImagingSystem import ImagingSystem
    from Imagers.PDA import PDA
    from Imagers.Standard import StdImager

    DG = LensFromZmx(RectPath(r"resources/Zmx/SonnarOptonContax50f1.5.zmx")).GetLens()  # SonnarOptonContax50f1.5 CanonNFD50f1.4
    #DG.AddSurfaceDefect(0.2)
    imager = StdImager(horiPx=3000, w=24, h=48)

    DGIS = ImagingSystem(DG, imager)


    DS = DualSystem(systemOne=DGIS)
    DS.pupilSampleCount = 720
    DS.fieldAngles = [0, 22]
    # DS.RenderParaxial(fileName="DualSystem")
    pngs, gif, records = DS.RenderParaxialPerSurface(
        "SurfaceComparison", fps=2, gifDPI=300, loop=0
    )


def FlareTest():
    from ImagingSystem import ImagingSystem
    from Imagers.PDA import PDA
    from Imagers.Standard import StdImager
    from ObjectSpace.ImageStack import ExampleStackSpotGrid
    from Util.Globals import RefreshRNG
    from ObjectSpace.Points import PointsSource

    Helios = LensFromZmx(RectPath(r"resources/Zmx/SonnarOptonContax50f1.5.zmx")).GetLens()
    Helios.AddSurfaceDefect(0.2)

    imager = StdImager(horiPx=6000)
    HeliosIS = ImagingSystem(Helios, imager)
    pt = PointsSource()
    pt.isCartesian = False
    pt.SetPoints(bd.array([[16, 10, -1000, 1, 1, 1]]))
    HeliosIS.object = pt

    HeliosIS.RenderFlareOnly(focusDistance=1350, fNumber=4, renderTime=2 * 60, fileName="Helios", realTimeUpdate=False)


def main():

    from Util.Backend import backend_name
    print("Currently using ", backend_name)

    # from ObjectSpace.ImageStack import ImageStack, ExampleStack2D, ExampleStack2DNoGain
    # StackTest2D(ExampleStack2DNoGain(), renderTime=6*60*60, filename=r"Stack2DNoRecon")
    # StackTest2D(ExampleStack2D(), renderTime=6*60*60, filename=r"Stack2DHighlightRecon")
    # return

    # 21 entries
    distance = bd.array([1, 1.25, 1.55, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 8, 10, 13, 16, 20, 30, 50, 70, 100, 200])* 1000.0
    renderTime = 3 * 60 * 60  # For Hayes Forum testing it is 3 hours, file name HayesFocusRacking
    aperture = [None,   None, None,  1.8,     2.8,      4]
    # 11h = 39600s, 7 images, 5657 per image

    i = 7


    ISSphericalTest()


    # FocusFalloffLenSelect(r"resources/Zmx/SpeedMaster50f0.95.zmx", renderTime, 1350, "FalloffTestSpeedMaster", realTimeUpdate=False)
    # StackTestDigital(5*60, distance[0], "newPDFSeriesFilm", realTimeUpdate=False)
    #StackTestFilmBalance(1.5*60*60, distance[i], "HayesWhiteBalance", realTimeUpdate=False)

    return



if __name__ == "__main__":
    main()


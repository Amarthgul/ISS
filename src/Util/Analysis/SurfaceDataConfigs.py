
from enum import Enum


class SurfaceDataType(Enum):
    RayHeight = 0
    OpticalPower = 1
    RefractiveIndex = 2
    AbbeNumber = 3
    RearPrincipalPlane = 4
    FrontPrincipalPlane = 5
    EntrancePupil = 6
    ExitPupil = 7
    W040 = 8
    W131 = 9
    W222 = 10
    W220 = 11
    W311 = 12
    SeidelW040C = 13
    SeidelW131C = 14
    SeidelW222C = 15
    SeidelW220C = 16
    SeidelW311C = 17
    SeidelSigned = 18

    W060 = 19
    W151 = 20
    W240 = 21
    W242 = 22
    W331 = 23
    W333 = 24
    W420 = 25
    W422 = 26
    W511 = 27

    W080 = 28
    W171 = 29
    W260 = 30
    W262 = 31
    W351 = 32
    W353 = 33
    W440 = 34
    W442 = 35
    W444 = 36
    W531 = 37
    W533 = 38
    W620 = 39
    W622 = 40
    W711 = 41

    # Explicit Seidel sums remain separate from combined optical-path W tracks.
    SeidelW040 = 42
    SeidelW131 = 43
    SeidelW222 = 44
    SeidelW220 = 45
    SeidelW311 = 46


_LayoutReferences = (
    SurfaceDataType.RearPrincipalPlane,
    SurfaceDataType.FrontPrincipalPlane,
    SurfaceDataType.EntrancePupil,
    SurfaceDataType.ExitPupil,
)


displayConfig = [
    SurfaceDataType.RayHeight,
    SurfaceDataType.OpticalPower,
    SurfaceDataType.RefractiveIndex,
    SurfaceDataType.AbbeNumber,
    *_LayoutReferences,
]

displayConfigAberrations = [
    SurfaceDataType.RayHeight,
    *_LayoutReferences,
    SurfaceDataType.W040,
    SurfaceDataType.W131,
    SurfaceDataType.W222,
    SurfaceDataType.W220,
    SurfaceDataType.W311,
    SurfaceDataType.W060,
    SurfaceDataType.W151,
    SurfaceDataType.W240,
    SurfaceDataType.W242,
    SurfaceDataType.W080,
]




displayConfigAberrations4thOrder = [
    SurfaceDataType.RayHeight,
    *_LayoutReferences,
    SurfaceDataType.W040,
    SurfaceDataType.W131,
    SurfaceDataType.W222,
    SurfaceDataType.W220,
    SurfaceDataType.W311,
]

displayConfigAberrations6thOrder = [
    SurfaceDataType.RayHeight,
    *_LayoutReferences,
    SurfaceDataType.W060,
    SurfaceDataType.W151,
    SurfaceDataType.W240,
    SurfaceDataType.W242,
    SurfaceDataType.W331,
    SurfaceDataType.W333,
    SurfaceDataType.W420,
    SurfaceDataType.W422,
    SurfaceDataType.W511,
]

displayConfigAberrations8thOrder = [
    SurfaceDataType.RayHeight,
    *_LayoutReferences,
    SurfaceDataType.W080,
    SurfaceDataType.W171,
    SurfaceDataType.W260,
    SurfaceDataType.W262,
    SurfaceDataType.W351,
    SurfaceDataType.W353,
    SurfaceDataType.W440,
    SurfaceDataType.W442,
    SurfaceDataType.W444,
    SurfaceDataType.W531,
    SurfaceDataType.W533,
    SurfaceDataType.W620,
    SurfaceDataType.W622,
    SurfaceDataType.W711,
]

displayConfigSeidelC = [
    SurfaceDataType.RayHeight,
    *_LayoutReferences,
    SurfaceDataType.SeidelW131C,
    SurfaceDataType.SeidelSigned
]

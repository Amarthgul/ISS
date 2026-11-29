
from enum import Enum


class SurfaceDataType(Enum):
    RayHeight = 0
    OpticalPower = 1
    RefractiveIndex = 2
    AbbeNumber = 3
    PrincipalPlane = 4
    EntrancePupil = 5
    W040 = 6
    W131 = 7
    W222 = 8
    W220 = 9
    W311 = 10
    SeidelW040C = 11
    SeidelW131C = 12
    SeidelW222C = 13
    SeidelW220C = 14
    SeidelW311C = 15
    SeidelSigned = 16

    W060 = 17
    W151 = 18
    W240 = 19
    W242 = 20
    W331 = 21
    W333 = 22
    W420 = 23
    W422 = 24
    W511 = 25

    W080 = 26
    W171 = 27
    W260 = 28
    W262 = 29
    W351 = 30
    W353 = 31
    W440 = 32
    W442 = 33
    W444 = 34
    W531 = 35
    W533 = 36
    W620 = 37
    W622 = 38
    W711 = 39

    # Explicit Seidel sums remain separate from combined optical-path W tracks.
    SeidelW040 = 40
    SeidelW131 = 41
    SeidelW222 = 42
    SeidelW220 = 43
    SeidelW311 = 44


displayConfig = [
    SurfaceDataType.RayHeight,
    SurfaceDataType.OpticalPower,
    SurfaceDataType.RefractiveIndex,
    SurfaceDataType.AbbeNumber,
    SurfaceDataType.PrincipalPlane,
    SurfaceDataType.EntrancePupil,
]

displayConfigAberrations = [
    SurfaceDataType.RayHeight,
    SurfaceDataType.PrincipalPlane,
    SurfaceDataType.EntrancePupil,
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
    SurfaceDataType.PrincipalPlane,
    SurfaceDataType.EntrancePupil,
    SurfaceDataType.W040,
    SurfaceDataType.W131,
    SurfaceDataType.W222,
    SurfaceDataType.W220,
    SurfaceDataType.W311,
]

displayConfigAberrations6thOrder = [
    SurfaceDataType.RayHeight,
    SurfaceDataType.PrincipalPlane,
    SurfaceDataType.EntrancePupil,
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
    SurfaceDataType.PrincipalPlane,
    SurfaceDataType.EntrancePupil,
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
    SurfaceDataType.PrincipalPlane,
    SurfaceDataType.EntrancePupil,
    SurfaceDataType.SeidelW131C,
    SurfaceDataType.SeidelSigned
]

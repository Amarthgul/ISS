# ISS - Imaging System Simulation

This repo is the proof of concept implementation of [my](https://www.amarthchen.com/nerdy-stuff/imaging-system-simulation) [thesis](http://rave.ohiolink.edu/etdc/view?acc_num=osu1776026221196068) title **A Framework for Imaging System Simulation**, which seeks to create a framework capable of simulating an imaging system consists of at least:

- An **object space** from which lights are emitted. 
- A **lens** that bends the incoming lights.
- various **attachments and modifiers** that affect how the lights travel.
- An **imager** to capture the lights and convert them into an image. 

The goal is to help animators and CG artists such that: 

- CGI sequences can be better blended with live action footage's shot with a lot of deliberately introduced optical artifacts.

- accurate optical effects can be easily added into computer generated animations, 2D and 3D alike, while keeping the effects art-directable. 

Additionally, it could also:

- help computer vision and AI researchers to generate "ground truth" image results without having to acquire the physical instruments. 

- help lens and optics enthusiasts to gain more insights of photographic objectives by offering them a way to perform 100% repeatable and reproducible experiments. 

The novelty of the thesis is that, unlike most rendering applications, **_the core concept here is based on relay imaging of a lightfield_** instead of a pure first imaging process like a 3D renderer, or a pure second imaging process like am AfterEffect edits. 

This allows the framework to be used for both direct 3D renderers as "in-camera effect" or the 2D post-production composition stage. The framework also showed that a well-designed application of the imaging equation can reproduce optical effects accurately and easily without requiring a drastic change of the media production workflow. Additionally, before a full electromagnetic radiation-based explicit scene representation becomes the new norm, the ray structure devised in this thesis can be a decent bridging piece that connects the modern computer graphics scene representation with most of the optical effects. 

Further, it is also proposed that instead of an image, future CGI productions should be aiming for a hologram, or in a simplified case: a lightfield. An example lightfield can be found [here](https://amarthgul.github.io/ISS/). Unlike the typical post-composite steps, here the focusing effect is a given and also has much higher optical accuracy. 

This repo can be viewed as an abridged and open-source version of [FRED](https://photonengr.com/) with additional specializations in media production compatibility. It is suggested to **not use this thing directly in production**. If you are a production studio, reference the documentations linked below, use your technical team and AI to rewrite it in a way that fits your software packages and pipeline.

- [1 - General Background](docs/Doc1.md)

- [2 - Algorithm Core](docs/Doc2.md)

  - [2.1 - Optical Material](docs/Doc2.1.md)

  - [2.2 - Refraction, Reflection, and Polarization](docs/Doc2.2.md)

  - [2.3 - Surface](docs/Doc2.3.md)

  - [2.4 - Tracing Over the Lens](docs/Doc2.4.md)

  - [2.5 - Object Space](docs/Doc2.5.md)

  - [2.6 - Imager](docs/Doc2.6.md)

  - [2.7 - Imaging System](docs/Doc2.7.md)


## Features 

### Diret sequential propagation 

The most fundamental way of imaging. The image below is formed by reading several EXR images with depth and alpha channel, then reconstructing the scene and populating the scene through the imaging system. The system consists of an ideal imager and a Canon EF 50mm f/1.2 L lens. 

<p align="center">
	<img src="resources/ReadmeImg/FocusRacking.gif" width="640">
</p>

If deem needed, small artifacts can also be added to the surfaces. For example, some dust specks are large enough to affect the propagation of rays, and when they sit next to the pupil plane, their shape will be made even more obvious. Another common surface artifact is the groves left from manufacturing aspheric surfaces. These tiny groves are generally not visible to the naked eye, but they may form concentric circles in de-focused spots, which is commonly referred to as the _onion rings_. The image below shows the de-focus spot of the same EF 50mm f/1.2 lens with onion rings on its ASPH element and some dusts distributed along the lens (effect is intentionally exaggerated). 


<p align="center">
	<img src="resources/ReadmeImg/ArtifactBokeh.png" width="720">
</p>

In practice, these effects are often way less obvious. On one hand, there might not be as many dusts and as strong of an onion ring. On the other hand, the light source tend to be larger than an ideal point, so these artifacts can overlap and "cancel out" each other, creating a more even bokeh at the end. 

### Non-sequential propagation 

The framework could also simulate how rays bounce between each surface, the lens edge, or the interior barrel of the lens, creating flares and glares.

<p align="center">
	<img src="resources/ReadmeImg/FlareGlare.gif" width="480">
</p>

This also allows the recreation of the iconic anamorphic strake flares. The image below is the flare result from Cooke i/ S35 40mm, which utilizes both horizontal and vertical conic surfaces, resulting in flares along both directions. 

<p align="center">
	<img src="resources/ReadmeImg/AnamorphicRenderFlareOnly.jpg" width="640">
</p>

These flares are from the same demo scene. Their creation are simply exploiting the definition of stray ray in a refractive imaging system by marking any ray that deviated from the sequential path and trace over them. 


### Diaphragm blade and aperture control 

The framework models individual blades in the diaphragm, including their shape and how they rotate as the aperture stops down. This makes it possible to simulate the changing bokeh shape as aperture stops down. 

<p align="center">
	<img src="resources/ReadmeImg/StoppingDown.gif" width="640">
</p>

Notice how as the aperture stops down, the depth of field increases and vignette decreases. Both of these effects are not explicitly coded, they are the natural results of following the physical rules. 

<p align="center">
	<img src="resources/ReadmeImg/BokehBlade.gif" width="480">
</p>

The image above compares the center bokeh/spot (top right) and the higher field bokeh (bottom left). Notice how, as the aperture stops down, the higher field bokeh first loses its "edge" before starting to reflect the aperture shape. The lens being used here is a Canon EF 50mm f/1.2 L, and is a prime example of how Double Gauss formula tends to quickly reduces spherical aberration as the pupil height decreases. 

### Wavelength emission and spectral response 

Current implementation of dispersion in 3D software can be classified into two types:

- Assign each RGB channel a wavelength, optionally interpolate between them
- Use Cauchy formula to approximate dispersion. 

They may look okay for generic entertainment purposes, but neither will ever deliver an accurate result. 

This framework treats color differently. The RGB inputs are mapped into three sets of probability density functions. With the default skewed Gaussian and in a Monte Carlo setup, this could deliver near continuous wavelengths. Alternatively it can also approximate certain LED emissions that peaks near several wavelengths. More crucially, the framework obeys the real dispersion formula of over three thousands optical materials, ensuing the dispersion characteristic is as accurate as it can be (more on this in doc 2.1). 

Additionally, the framework also has imagers whose spectral response can be customized. The image below shows the scene (default balanced emission) rendered onto an imager that has a spectral response that favors the shorter wavelength, mimicking a tungsten balanced film.

<p align="center">
	<img src="resources/ReadmeImg/TungstenBalance.jpg" width="640">
</p>

### Film emulsions 

Since the framework already propagates rays at the scale of hundreds of millions or billions, another several million would not hurt. The framework also models the film grain with their individual densities, making color negative film possible.

<p align="center">
	<img src="resources/ReadmeImg/DemoNeg.jpg" width="640">
</p>

The framework could also model how rays bounce back from the film plate and create halation, shown in the image below. 

<p align="center">
	<img src="resources/ReadmeImg/DemoHalation.jpg" width="640">
</p>

### Digital Sensor Effects 

Aside from film, the framework could also simulate digital sensor, which primarily concerns UVIR glass, Microlens Array (MLA), and Color Filtering Array (CFA). 

When CFA is considered, ordinary RBG image becomes rather "unviewable". The image below shows the direct result of seeing the color data of an image behind a Bayer pattern CFA: 

<p align="center">
	<img src="resources/ReadmeImg/BayerExample.png" width="380">
</p>

As such, for digital sensor type, the framework support setting the output format as the commonly used raw photo format: Digital Negative (DNG).  

UVIR, MLA, and CFA also allows the framework to recreate a common phenomena in adapting vintage lenses: corner deterioration. 

<p align="center">
	<img src="resources/ReadmeImg/15mmComparison.png" width="720">
</p>

The image pair above shows the simulated result of the Zeiss Hologon 15mm f/8 on both ideal imager (left) and digital sensor (right). The UVIR glass added field curvature that "blurs" the corner, whereas the MLA failed to converge the light, causing rays passing through a color filter only to fall into a neighboring photowell and registered as a different color. This is then interpreted as a color shift around the corner. 


### Additional aperture

Cine rigs contain many things that would affect the final image but are seldom noticed. For example, the matte box is a contraption in front of the lens used to hold filters/gels and provide barn doors to block unwanted lights. However, matte box also restrains the path of light, consequently affects out-of-focus highlights (which by definition makes them apertures of the system). Observe how in the image below on the left, the bokeh look as if they are cut from two sides. 

<p align="center">
	<img src="resources/ReadmeImg/MatteBoxCut.jpg" width="640">
</p>

### 2D highlight reconstruction

2D animation is also starting to incorporate more optical effects, but the low bit-depth makes many highlights disappear once out of focus. This is due to the energy that should theoretically be in there being clipped thanks to the low bit depth. 

This framework provides a way to recreate the highlights and make the editing process feel more like 32-bit EXR rather than 8-bit TGA.


<p align="center">
	<img src="resources/ReadmeImg/HighlightComparasion.png" width="480">
</p>

The concept behind is very simple. Photographically and empirically, for light sources of the same size and same distance from the camera, the brighter the light, the larger it appears on the image due to the combined factor of sensor response and lens effects. It also happens that the value around the highlight is not a step function, but a gradual increase. As such, it is possible to fit a Gaussian or a polynomial around it and recreate the radiance that is being clipped by the bit depth of the file. 

<p align="center">
	<img src="resources/ReadmeImg/HighlightReconG.png" width="360">
</p>


### Forward scattering 

Vintage lens often accumulates small dusts, oils, or balsam separations. These factors introduce more scattering inside the lens and creates a foggy image. The framework models this forward scattering process and thus allows a more natural mist effect to be created. 

<p align="center">
	<img src="resources/ReadmeImg/HazeComparasion.jpg" width="640">
</p>


### Lens element transform 

Some production or enthusiasts modify the lens by editing how each glass element is placed. The framework is also capable of replicating this effect. For example, the image below shows the scene shot on a Helios-44 normally (top) and when the first element is reversed (bottom). 

<p align="center">
	<img src="resources/ReadmeImg/DirectionReversion.jpg" width="640">
</p>

Small manufacturing errors, such as misalignment and rotation, can also be replicated by transforming the surface. 

### Other features: 

- **Polarization**. 

  Rays radiance is recorded in a polarization ellipse. Thus allowing Fresnel reflectance to be accurately calculated on every surface. 

- **Through focus distortion**. 

  Exploiting the fast sequential spot calculation to estimate the defocused distortion using the energy distribution of the spot. 

- **Floating Lens Element** 

  Allowing internal groups or elements to move individually when focusing at different distances. 

- **Sun stars**. 

  Treating the diaphragm shape as a diffraction grating, and use Fraunhofer diffraction to calculate sun stars of the lens. 

- **Automatic optical material matching**.

  Given the index of refraction, the Abbe number, and a selected Fraunhofer line, automatically locate the materials with the closet stat. 

- **Zemax OpticStudio file read**. 

  Directly read `zmx` files to skip manually code the lens (I also have [another repo](https://github.com/Amarthgul/ZemaxSims) that holds a bunch of lens files). 

- **Lens analysis and replication assists**

  A set of tools for visualize a lens or system data for education or analysis purposes, such as showing $n$, $V$ per element and optical power distribution. It also supports creating Zemax operands that clamps parameters within a range to better facilitate lens replication. 

- **Help you to become a better photography YouTuber** 

  By giving you a quick title generator and force everyone death scrolling to stop and watch your obnoxiously titled video. 
  This small app is also hosted directly on [my page](https://www.amarthchen.com/blogs/photography-title-generator). 

### Expected use 

This repo is, again, merely a proof of concept for the theoretical framework. It is recommended for production studios to adapt it depending on their own pipeline. Since creating the ray used here only requires the position of the ray source in camera space and a given wavelength, it can be directly put into the renderer as an additional calculation pass. It can also be coded as a shader effect. Alternatively, since ray source is inversely calculable in post-production as well by using the z-depth channel, it can also be implemented as a node or effect layer. The following example mimics a node operation in post composite. 


#### Demo code für direkt use:

Traditionally, camera effects are added in post after the 1st imaging process, such as through a DoF node in Nuke or similar applications. This is also where the framework is primarily designed to situate. The following snippet shows an example of constructing an image system and feeding inputs through it to acquire an image. 


```python
    # Create or load a lens
    lens = LensFromZmx(RectPath(r"resources/Zmx/Elmarit90f2.8.zmx")).GetLens()

    # Instantiate an imager, adjust its attributes
    imager = StdImager(horiPx=2160)

    # Read input images
    FG = Image2DVariDepth()
    # Pass in the lens angle of view to establish the scene size
    FG.horizontalAoV = lens.GetAoV(halfAngle=False)[0]
    FG.LoadFromEXR(r"resources/LeicaFG.exr")
    BG = Image2DVariDepth()
    BG.horizontalAoV = lens.GetAoV(halfAngle=False)[0]
    BG.LoadFromEXR(r"resources/LeicaBG.exr")

    # Load images into a stack, more efficient this way 
    exampleStack = ImageStack()
    exampleStack.AddImage(BG, "BG")
    exampleStack.AddImage(FG, "FG")
    

    # Assemble an imaging system
    IS = ImagingSystem(lens, imager)
    # Set the scene 
    IS.object = exampleStack
    # Aside from a stack, many other classes in ObjectSpace can also be passed in here 

    # Render the scene into an image
    IS.Render(focusDistance=1500, renderTime=6*60*60, fileName="LeicaTest", flareGlare=True)
```
Result: 

<p align="center">
	<img src="resources/ReadmeImg/LeicaTest.jpg" width="480">
</p>

It is also possible to include a pass of flare rendering using the same lens. For refractive objective it is easy to distinguish which rays are becoming stray rays and separate them into a different image output, then overlay it on top. The image below shows the image with flare from the same uncoated Leica Elmarit: 

<p align="center">
	<img src="resources/ReadmeImg/LeicaTestFlare.jpg" width="480">
</p>

The concept of alpha and opacity no longer makes sense in physics, but it is possible to view it as a ratio between foreground and background occupancy. In this way, a single layer image rendering can also be acquired with opacity: 

<p align="center">
	<img src="resources/ReadmeImg/Alpha.png" width="480">
</p>

(Using opacity in optics is a huge pain in the ass, more about this can be seen in 2.5.2.3 of the documentation)

## Coding Conventions

See [the project-wide coding style rules](AGENTS.md) for the design-contract,
direct-access, validation, and exception-handling requirements for new and modified code.

I must admit that there are a lot of inconsistencies in the coding convention here. 
For example, likely due to my prior habit with `C++` and `C#`, I started the project defaulting to my normal `UpperCaseCamel` naming paradigm, but later I learned that that Python is supposed to be using the `under_score_format`... 
Through the IDE (thanks, PyCharm) I also learned that Python `if` statement does not necessarily need the parenthesis; and that function notes have more than one standard and `:param NAME:` is not to be taken as universal. 

As a result, there are quite a lot of variations of method/variable names and commenting styles. 

## TODO: 

Most of these are either a subset or an extension of existing features... 

- Add a pure brute force ASPH solver. 

- Add propagation based film grain. 

- Add transform for gamma corrected inputs.

- Finish coatings. 

## AI 

The core lens construction and ray propagation are AI-free, not because of some moral standard, but because AI was not good enough when I wrote them. Later modules have seen much more use of AI, mostly in a "design by contract" style, as AI is asked to complete a method that has arguments and return already defined, which they perform quite well. 


## Known issues 

<p align="center">
	<img src="resources/ReadmeImg/118803856.gif" width="128">
</p>

- Close focus (relative close focus with respect to effective focal length) may result in edge ray rejections and small artifacts. This is likely caused by the implementation currently calculating the location of the scene from first vertex instead of the principal point. 

- The proxy surface method for solving even ASPH surface is only accurate when the surface still follows a general spherical sag. If there are multiple ASPH surfaces with very aggressive coefficients, the tracing would have higher bias as the proxies becoming too wide. 

- Sample counts are currently static, with the value set based on my own machine, which is almost guaranteed to be over or under-utilizing the hardware when other people run it. 

- Not all real lenses are rectilinear, but the virtual cameras in other renderers are almost exclusively modelled as having a perfect rectilinear projection. this may cause some scene to be rendered with seams, especially when rendered with ultra-wide angle lenses. 


## Future work

This repo is still largely based on geometric optics, with the primary improvement being a comprehensive representation of the entire imaging system and the virtue of a spectral tracer. 

The consequence of not embracing full physical optics is that effects like diffraction and interference do not naturally occur. Consequently, image phenomena like the sun star cannot be easily recreated. 

The next step apparently is to devise a way to perform full image simulation based on physical optics. Technically this is already possible, but the computational cost is several orders of magnitude higher than this framework, plus the same production-incompatibility issue and lack of comprehensiveness. The bulk of research work would then be about how to represent the wavefront so that it is cheap to calculate while still being accurate by rigorous optics standards. 

Computer graphics as a field has long been doing emulative work, that is, as long as the result looks convincing, how to get there is of less importance. This philosophy of computer graphics has, to some degree, dug its own grave. As AI is now doing exactly that, but faster and often better. So, naturally, computer graphics in the future will branch into the two directions, one being AI and other implicit approaches, the other is more explicit and physically accurate methods. 

For the AI branch, there would then be a more crucial question: if the 3D intermediate is meant to create 2D images **eventually**, what are those 2D images **eventually** for?  Daß alle unsere Erkenntnis mit der Erfahrung anfange, if the goal of all these audiovisual experiences is to invoke a certain feeling or acquiring certain recognition, it would be much more effective to directly manipulate the subjective perception via biological interventions, such as neurochemistry injection, than to painstakingly recreate a representation of some part of the objective world. It would seem that, from this perspective, the AI end-to-end generative creation philosophy at its fullest is a direct and complete denial of lived experience, replaced with… drugs?  

Regardless, it is not that likely that the next computational breakthrough is based still on the electric transistors. Even if it is, the sheer amount of computational needed to accurately back propagate tens of millions of wavefronts (same logic as backward ray tracing) may still be too large to handle. A full renderer using physical optics is more likely to be based on quantum computing or photonic computing, not because they are fast, but because they may offer a way to bypass the software layer and use some lower abstract level infrastructure to directly yield the result.   

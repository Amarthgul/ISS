
"""
Probability Density Function for color-wavelength conversion.

"""


from Util.Backend import backend as bd
from Util.Globals import RNG, NEAR_ZERO, ZERO, ONE, LambdaLines, Channels
from Util.MathFunctions import SkewNormPDF


LAM_MIN = 380.0
LAM_MAX = 780.0


def sample_skew_normal(mu, sigma, alpha, shape):
    # Sampling helper method

    # Fast path: plain Gaussian
    if alpha == 0:
        lam = bd.array(mu) + bd.array(sigma) * RNG.randn(*shape)
        return bd.clip(lam, LAM_MIN, LAM_MAX)

    # Azzalini skew-normal sampling:
    # mu + sigma*(delta*|z0| + sqrt(1-delta^2)*z1)
    z0 = RNG.randn(*shape)
    z1 = RNG.randn(*shape)

    a = bd.array(alpha)
    delta = a / bd.sqrt(ONE + a * a)

    w = delta * bd.abs(z0) + bd.sqrt(ONE - delta * delta) * z1
    lam = bd.array(mu) + bd.array(sigma) * w
    return bd.clip(lam, LAM_MIN, LAM_MAX)



class ColorPDF:

    def __init__(self, equalizationPower: float = 0.0):
        # 0 leaves the channel PDFs alone. 1 flattens their sum before
        # edge tapering and per-channel normalization.
        self.equalizationPower = equalizationPower

        # These Fraunhofer lines are also the mu of the Gaussian distribution
        self.lineR = "r"
        self.lineG = "e"
        self.lineB = "h"

        # Sigma parameter for the three Gaussian respectively
        self.sigmaR = 55
        self.sigmaG = 36
        self.sigmaB = 50

        # Alpha set is for skewed Gaussian, when set to 0 they're just standard Gaussian
        self.alphaR = -2
        self.alphaG = 0
        self.alphaB = 2

        # Gain for each distribution
        # This is not used in wavelength to color conversion, since it is almost always the case that the input image is white balanced at a neutral color
        self.gainR = 1
        self.gainG = 1
        self.gainB = 1

        self.fastGaussian = False

        # Floor-lift control for the channel PDFs:
        # lifted = 1 - (1 - normalized_raw) ** floorLiftPower.
        # 1.0 preserves the original PDF; values > 1.0 flatten peaks and enrich the tails.
        self.floorLiftPower = 2
        self.floorLiftSamples = 2048

        self.normGainR = 1
        self.normGainG = 1
        self.normGainB = 1

        # Gaussian distribution at the given wavelengths tend to reduce the max value to around 0.13-0.2, which may disrupt the existing radiance expectations, so a global scalar multiple is applied for spectral response.
        self._unitScalar = 60.

        self._updateKey = None

        self._Update()


    def ColorToWavelength(self, colors, perChannelSample=4):
        """
        Convert many colors into a batch of wavelengths.

        :param colors: array of RGB colors in shape (m, 3), values in range [0, inf]
        :param perChannelSample: number of samples per color channel.

        :return: array of wavelengths in shape (k, 2), with:
                 col 0 = wavelength (nm)
                 col 1 = channel index (0=R, 1=G, 2=B)
        """
        self._Update()

        m = colors.shape[0]

        # 1) Normalize colors row-wise into [0,1]
        row_max = bd.max(colors, axis=1, keepdims=True)
        denom = bd.maximum(row_max, ONE)
        colors_n = bd.clip(colors / denom, ZERO, ONE)

        # ------------------------------------------------------------------
        #    Keep probability includes normalized gain:
        #    lower gain => more pruning (fewer emitted wavelengths in that channel)
        # ------------------------------------------------------------------
        pR = bd.clip(colors_n[:, 0] * bd.array(self.normGainR), ZERO, ONE)
        pG = bd.clip(colors_n[:, 1] * bd.array(self.normGainG), ZERO, ONE)
        pB = bd.clip(colors_n[:, 2] * bd.array(self.normGainB), ZERO, ONE)

        lamR = self.SampleChannel(Channels.R, (m, perChannelSample))
        lamG = self.SampleChannel(Channels.G, (m, perChannelSample))
        lamB = self.SampleChannel(Channels.B, (m, perChannelSample))

        # Broadcast keep probability across the sample dimension
        keepR = RNG.rand(m, perChannelSample) < pR[:, bd.newaxis]
        keepG = RNG.rand(m, perChannelSample) < pG[:, bd.newaxis]
        keepB = RNG.rand(m, perChannelSample) < pB[:, bd.newaxis]

        selR = lamR[keepR]
        selG = lamG[keepG]
        selB = lamB[keepB]

        def pack(lams_1d, ch_idx):
            if lams_1d.size == 0:
                return None
            ch = bd.full((lams_1d.shape[0],), bd.array(ch_idx), dtype=lams_1d.dtype)
            return bd.stack([lams_1d, ch], axis=1)

        arrR = pack(selR, 0.0)
        arrG = pack(selG, 1.0)
        arrB = pack(selB, 2.0)

        parts = [a for a in (arrR, arrG, arrB) if a is not None]
        if len(parts) == 0:
            return bd.zeros((0, 2), dtype=bd.float64)

        return bd.concatenate(parts, axis=0)


    def SampleChannel(self, channel: Channels | int, shape):
        """
        Sample wavelengths for one RGB channel using this PDF instance's current settings.

        fastGaussian ignores skew before applying floor lift and equalization.
        """
        self._Update()

        channel = Channels(channel).value

        if self.floorLiftPower <= 1.0 and self.equalizationPower == 0:
            return sample_skew_normal(self._mu[channel], self._sigma[channel], self._alpha[channel], shape)

        return bd.interp(RNG.rand(*shape), self._cdf[channel], self._sampleGrid)


    def SampleStratified(self, channel: Channels, source, counts):
        """Draw one jittered quantile per accepted target, grouped by source.

        source contains the row indices from nonzero(mask), in row order.
        counts gives the number of accepted targets in each source row.
        """
        self._Update()
        starts = bd.cumsum(counts) - counts
        rank = bd.arange(source.size) - starts[source]
        u = (rank + RNG.rand(source.size)) / counts[source]

        # Each source occupies a distinct unit interval, so sorting shuffles
        # its quantiles independently without mixing adjacent sources.
        order = bd.argsort(source + RNG.rand(source.size))
        return bd.interp(u[order], self._cdf[channel.value], self._sampleGrid)


    def SpectralResponse(self, wavelength, channel):
        """
        Return scalars representing spectral responses intensity of a given wavelength assigned to a given channel.

        :param channel: an array of channel indices, size (m).
        :param wavelength: an array of wavelength, size (m).

        :return: an array of spectral responses, size (m).
        """

        self._Update()

        resp = bd.zeros_like(wavelength, dtype=bd.float64)
        for c, gain in enumerate((self.gainR, self.gainG, self.gainB)):
            mask = channel == c
            if bd.any(mask):
                x = wavelength[mask]
                if self.equalizationPower:
                    pdf = bd.interp(x, self._sampleGrid, self._pdf[c])
                else:
                    pdf = SkewNormPDF(x, self._mu[c], self._sigma[c], self._alpha[c])
                    if self.floorLiftPower > 1.0:
                        pdf = self._LiftedPDF(pdf, self._peak[c]) * self._norm[c]
                resp[mask] = pdf * gain

        return resp * self._unitScalar


    def PlotDistribution(self):
        # Draw the three skewed gaussian distribution using the line, the sigma, and alpha
        # Color them in RGB respectively

        import matplotlib.pyplot as plt
        from Util.Backend import backend_name

        self._Update()

        x = self._sampleGrid
        muR, muG, muB = self._mu
        sigR, sigG, sigB = self._sigma
        aR, aG, aB = self._alpha
        modeLabel = "fast Gaussian" if self.fastGaussian else "skew-normal"
        yR = self._pdf[0] * self.normGainR
        yG = self._pdf[1] * self.normGainG
        yB = self._pdf[2] * self.normGainB
        ySum = yR + yG + yB

        # Plt, again, does not accept cupy
        if backend_name == "cupy":
            x = x.get()
            yR = yR.get()
            yG = yG.get()
            yB = yB.get()
            ySum = ySum.get()

        fig, (ax, ax_sum) = plt.subplots(
            2,
            1,
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08}
        )
        ax.plot(x, yR, color=(1.0, 0.0, 0.0), label=f"R: mu={muR:.2f}nm sigma={sigR:g} alpha={aR:g}")
        ax.plot(x, yG, color=(0.0, 1.0, 0.0), label=f"G: mu={muG:.2f}nm sigma={sigG:g} alpha={aG:g}")
        ax.plot(x, yB, color=(0.0, 0.0, 1.0), label=f"B: mu={muB:.2f}nm sigma={sigB:g} alpha={aB:g}")

        # Optional: mark mus
        ax.axvline(muR, color=(1.0, 0.0, 0.0), linestyle="--", linewidth=1, alpha=0.4)
        ax.axvline(muG, color=(0.0, 1.0, 0.0), linestyle="--", linewidth=1, alpha=0.4)
        ax.axvline(muB, color=(0.0, 0.0, 1.0), linestyle="--", linewidth=1, alpha=0.4)

        ax_sum.plot(x, ySum, color=(0.2, 0.2, 0.2), label="Aggregate")
        ax_sum.fill_between(x, ySum, color=(0.2, 0.2, 0.2), alpha=0.18, linewidth=0)

        ax.set_xlim(LAM_MIN, LAM_MAX)
        ax.set_ylabel("PDF")
        ax.set_title(f"Channel wavelength PDFs ({modeLabel}, lift {self.floorLiftPower:g}, "
                     f"equalization {self.equalizationPower:g})")
        ax.legend()

        ax_sum.set_xlim(LAM_MIN, LAM_MAX)
        ax_sum.set_xlabel("Wavelength (nm)")
        ax_sum.set_ylabel("Sum")
        ax_sum.legend()

        plt.show()
        return fig, (ax, ax_sum)


    def WavelengthVis(self, inputWavelengths):

        PlotWavelengthHistogram(inputWavelengths)


    # ==================================================================
    """ ====================== Private Methods ===================== """
    # ==================================================================


    def _Update(self):
        updateKey = (
            self.lineR, self.lineG, self.lineB,
            float(self.sigmaR), float(self.sigmaG), float(self.sigmaB),
            float(self.alphaR), float(self.alphaG), float(self.alphaB),
            float(self.gainR), float(self.gainG), float(self.gainB),
            float(self.floorLiftPower), int(self.floorLiftSamples),
            self.equalizationPower, self.fastGaussian,
        )

        if updateKey == self._updateKey:
            return

        maxGain = max(float(self.gainR), float(self.gainG), float(self.gainB), NEAR_ZERO)
        self.normGainR = self.gainR / maxGain
        self.normGainG = self.gainG / maxGain
        self.normGainB = self.gainB / maxGain

        self._mu = (LambdaLines[self.lineR], LambdaLines[self.lineG], LambdaLines[self.lineB])
        self._sigma = (self.sigmaR, self.sigmaG, self.sigmaB)
        self._alpha = (0, 0, 0) if self.fastGaussian else (self.alphaR, self.alphaG, self.alphaB)
        self._sampleGrid = bd.linspace(LAM_MIN, LAM_MAX, self.floorLiftSamples)
        self._BuildPDFCache()
        self._updateKey = updateKey


    def _LiftedPDF(self, raw, peak):
        raw_n = bd.clip(raw / (peak + NEAR_ZERO), ZERO, ONE)
        return ONE - (ONE - raw_n) ** self.floorLiftPower


    def _BuildPDFCache(self):
        x = self._sampleGrid
        dx = (LAM_MAX - LAM_MIN) / (x.size - 1)
        pdf = bd.stack([SkewNormPDF(x, mu, sigma, alpha)
                        for mu, sigma, alpha in zip(self._mu, self._sigma, self._alpha)])
        if self.floorLiftPower > 1.0:
            self._peak = bd.max(pdf, axis=1)
            pdf = self._LiftedPDF(pdf, self._peak[:, bd.newaxis])

        if self.floorLiftPower > 1.0 or self.equalizationPower:
            area = bd.sum(pdf[:, :-1] + pdf[:, 1:], axis=1) * (0.5 * dx)
            self._norm = ONE / (area + NEAR_ZERO)
            pdf *= self._norm[:, bd.newaxis]

        if self.equalizationPower:
            # Fade the boost to zero at the outer line centres, over one
            # sigma on each side. Leave the far blue and red tails alone.
            total = bd.sum(pdf, axis=0)
            edge = bd.minimum((x - self._mu[2]) / self.sigmaB, (self._mu[0] - x) / self.sigmaR)
            t = bd.clip(edge, ZERO, ONE)
            taper = t * t * (3 - 2 * t)
            boost = (bd.max(total) / (total + NEAR_ZERO)) ** self.equalizationPower
            pdf *= ONE + taper * (boost - ONE)

        # Integrate after equalization so each RGB channel retains unit area.
        cdf = bd.zeros_like(pdf)
        cdf[:, 1:] = bd.cumsum(pdf[:, :-1] + pdf[:, 1:], axis=1) * (0.5 * dx)
        area = cdf[:, -1:]
        if self.equalizationPower:
            pdf /= area
        self._pdf = pdf
        self._cdf = cdf / area


# ==================================================================
""" ======================= End of class ======================= """
# ==================================================================


def PlotWavelengthHistogram(wavelength_ch, bin_nm=10.0, lam_min=380.0, lam_max=780.0):
    import numpy as np
    import matplotlib.pyplot as plt
    """
    Plot a histogram over the visible spectrum.
    Input format matches NewWavelengthTest output:
        wavelength_ch: array of shape (k, 2)
          - col 0: wavelength in nm
          - col 1: channel index (0=R, 1=G, 2=B)

    The upper panel shows RGB channel distributions as stacked bars.
    The lower panel shows the aggregate distribution summed over all channels.
    """

    # --- bring to CPU numpy (works for numpy / cupy arrays) ---
    lam = wavelength_ch[:, 0]
    ch  = wavelength_ch[:, 1].astype(np.int32)

    if hasattr(lam, "get"):  # CuPy -> NumPy
        lam = lam.get()
    if hasattr(ch, "get"):
        ch = ch.get()

    lam = np.asarray(lam, dtype=np.float64)
    ch  = np.asarray(ch, dtype=np.int32)

    # --- binning ---
    edges = np.arange(lam_min, lam_max + bin_nm, bin_nm, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = (edges[1] - edges[0]) * 0.95

    # Counts per channel per bin
    counts = np.zeros((3, len(edges) - 1), dtype=np.int64)
    for c in (0, 1, 2):
        mask = (ch == c)
        counts[c], _ = np.histogram(lam[mask], bins=edges)

    total_counts = counts.sum(axis=0)

    # --- plot (stacked channel bars + aggregate distribution) ---
    fig, (ax, ax_sum) = plt.subplots(
        2,
        1,
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08}
    )

    bottom = np.zeros_like(counts[0], dtype=np.int64)

    # index code: 0->R, 1->G, 2->B
    colors = {0: (1.0, 0.0, 0.0), 1: (0.0, 1.0, 0.0), 2: (0.0, 0.0, 1.0)}
    labels = {0: "R (0)", 1: "G (1)", 2: "B (2)"}

    for c in (0, 1, 2):
        ax.bar(
            centers,
            counts[c],
            width=width,
            bottom=bottom,
            color=colors[c],
            align="center",
            label=labels[c],
            linewidth=0
        )
        bottom += counts[c]

    ax.set_xlim(lam_min, lam_max)
    ax.set_ylabel("Count")
    ax.set_title(f"Wavelength channel distributions (bin = {bin_nm} nm)")
    ax.legend()

    ax_sum.bar(
        centers,
        total_counts,
        width=width,
        color=(0.2, 0.2, 0.2),
        align="center",
        label="Aggregate"
    )
    ax_sum.set_xlim(lam_min, lam_max)
    ax_sum.set_xlabel("Wavelength (nm)")
    ax_sum.set_ylabel("Total")
    ax_sum.legend()

    plt.show()
    return fig, (ax, ax_sum)



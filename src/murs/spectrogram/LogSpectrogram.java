/*
    MuRS
    > Multi-Resolution Spectrograms

    Copyright (c) 2026 Lars Engeln

    Licensed under the MIT License.
	See LICENSE file in the project root for full license information.

	This file is created and substantially modified: 2026

	contributors:
	Lars Engeln - mail@lars-engeln.de
*/

package murs.spectrogram;
import murs.utils.ColorGradient;

import java.awt.image.BufferedImage;

/**
 * Magnitudes on a logarithmic frequency grid. Frames are centered at sample
 * zero and subsequent multiples of the hop size. A selected frame range
 * retains its original time positions, while local frame indices start at zero.
 * @author Lars Engeln
 */
public abstract class LogSpectrogram {
    // Bound the number of frequency rows; this is not a bound on total memory.
    static final int MAX_FREQUENCY_BINS = 65536;
    // Power-of-two intervals allow inexpensive interruption checks in hot loops.
    public static final int INTERRUPT_CHECK_MASK = (1 << 16) - 1;
    static final int KERNEL_INTERRUPT_CHECK_MASK = (1 << 12) - 1;

    private final double sampleRate;
    private final int hopSize;
    private final int firstFrame;
    private final int frameCount;
    private final double[] frequencies;
    private final float[][] values;
    private final boolean isDecibels;

    /**
     * Converts a requested frame rate to the integer sample spacing used by the analysis.
     * Fractional sample intervals are truncated.
     *
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond requested number of time frames per second
     * @return sample distance between frame centers
     */
    protected static int hopSizeForBinsPerSecond(double sampleRate, int binsPerSecond) {
        if (!Double.isFinite(sampleRate) || sampleRate <= 0.0 || binsPerSecond <= 0)
            throw new IllegalArgumentException("Invalid sample rate or bins per second");
        double hopSize = sampleRate / binsPerSecond;
        if (hopSize < 1.0 || hopSize > Integer.MAX_VALUE)
            throw new IllegalArgumentException("Derived hop size is out of range");
        return (int) hopSize;
    }

    /**
     * Initializes a logarithmic spectrogram from its frequency and magnitude arrays.
     *
     * @param sampleRate sample rate in samples per second
     * @param hopSize distance between frame centers in samples
     * @param frameCount number of time frames
     * @param frequencies center frequencies in Hz, ordered by bin
     * @param magnitudes magnitude rows indexed by bin and then frame
     */
    public LogSpectrogram(double sampleRate, int hopSize, int frameCount, double[] frequencies, float[][] magnitudes) {
        this(sampleRate, hopSize, frameCount, frequencies, magnitudes, false);
    }

    /**
     * Initializes a logarithmic spectrogram from its frequency and magnitude arrays.
     *
     * @param sampleRate sample rate in samples per second
     * @param hopSize distance between frame centers in samples
     * @param frameCount number of time frames
     * @param frequencies center frequencies in Hz, ordered by bin
     * @param values magnitude rows indexed by bin and then frame
     * @param isDecibels whether magnitudes are expressed in dBFS rather than linear units
     */
    public LogSpectrogram(double sampleRate, int hopSize, int frameCount, double[] frequencies, float[][] values, boolean isDecibels) {
        this(sampleRate, hopSize, 0, frameCount, frequencies, values, isDecibels);
    }

    /**
     * Initializes a logarithmic spectrogram from its frequency and magnitude arrays.
     *
     * @param sampleRate sample rate in samples per second
     * @param hopSize distance between frame centers in samples
     * @param firstFrame first frame on the original hop grid, inclusive
     * @param frameCount number of time frames
     * @param frequencies center frequencies in Hz, ordered by bin
     * @param values magnitude rows indexed by bin and then frame
     * @param isDecibels whether magnitudes are expressed in dBFS rather than linear units
     */
    public LogSpectrogram(double sampleRate, int hopSize, int firstFrame, int frameCount,
                          double[] frequencies, float[][] values, boolean isDecibels) {
        this.sampleRate = sampleRate;
        this.hopSize = hopSize;
        this.firstFrame = firstFrame;
        this.frameCount = frameCount;
        this.frequencies = frequencies;
        this.values = values;
        this.isDecibels = isDecibels;
    }

    /**
     * Returns the number of frames in this spectrogram.
     *
     * @return the number of frames
     */
    public int getFrameCount() {
        return frameCount;
    }

    /**
     * Returns the number of frequency bins.
     *
     * @return the number of frequency bins
     */
    public int getBinCount() {
        return frequencies.length;
    }

    /**
     * Returns the center frequency of a bin.
     *
     * @param bin zero-based frequency bin index
     * @return the center frequency in Hz
     */
    public double getFrequency(int bin) {
        return frequencies[bin];
    }

    /**
     * Returns the time in seconds relative to the beginning of the original signal.
     *
     * @param frame zero-based local frame index
     * @return the frame center time in seconds relative to the original signal
     */
    public double getTime(int frame) {
        if (frame < 0 || frame >= frameCount)
            throw new IndexOutOfBoundsException("Invalid frame: " + frame);
        return (double) ((long) firstFrame + frame) * hopSize / sampleRate;
    }

    /**
     * Returns the value at a local frame and frequency bin.
     *
     * @param frame zero-based local frame index
     * @param bin zero-based frequency bin index
     * @return the value in the spectrogram output units
     */
    public float getValue(int frame, int bin) {
        return values[bin][frame];
    }

    /**
     * Returns the magnitude at a local frame and frequency bin.
     *
     * @param frame zero-based local frame index
     * @param bin zero-based frequency bin index
     * @return the magnitude in the spectrogram output units
     */
    public float getMagnitude(int frame, int bin) {
        if(isDecibels)
            return fromDecibel(values[bin][frame]);

        return values[bin][frame];
    }

    /**
     * Returns the decibel at a local frame and frequency bin.
     *
     * @param frame zero-based local frame index
     * @param bin zero-based frequency bin index
     * @return the decibel in the spectrogram output units
     */
    public float getDecibel(int frame, int bin) {
        if(!isDecibels)
            return toDecibels(values[bin][frame]);

        return values[bin][frame];
    }

    /**
     * True when values are amplitude dBFS rather than linear magnitudes.
     *
     * @return true for dBFS values, false for linear magnitudes
     */
    public boolean isDecibels() {
        return isDecibels;
    }

    /**
     * Returns the minimum representable dBFS magnitude.
     *
     * @return the dBFS floor
     */
    public static float lowestDecibel() {
        return -120.0f;
    }

    /**
     * Converts a linear magnitude to dBFS with a floor.
     *
     * @param magnitude linear magnitude
     * @return the magnitude in dBFS, floored at the minimum
     */
    public static float toDecibels(float magnitude) {
        return (float) Math.max(lowestDecibel(), 20.0 * Math.log10(magnitude));
    }

    /**
     * Converts a dBFS to linear magnitude.
     *
     * @param decibel as dBFS
     * @return the linear magnitude
     */
    public static float fromDecibel(float decibel) {
        return (float) Math.pow(10.0, decibel * 0.05f);
    }

    /**
     * Renders the spectrogram with normalization enabled.
     *
     * @param colorGradient color gradient used for mapped values
     * @return the rendered spectrogram image
     */
    public BufferedImage toImage(ColorGradient colorGradient) {
        return toImage(true, colorGradient);
    }

    /**
     * Renders frequency bins from low to high, bottom to top, without changing
     * the underlying values. For dBFS, -120 dB maps to black and the maximum
     * maps to the top of the palette when normalized; otherwise 0 dBFS maps
     * to the top. For linear values, normalization maps the maximum to 1;
     * otherwise values are used directly. Values outside the display range are
     * clipped to [0, 1].
     *
     * @param normalize scale the image to the spectrogram's maximum
     * @param colorGradient palette for nonzero mapped values
     * @return the spectrogram image
     */
    public BufferedImage toImage(boolean normalize, ColorGradient colorGradient) {
        if (colorGradient == null)
            throw new IllegalArgumentException("A color gradient is required");
        if (frameCount == 0)
            return new BufferedImage(1, 1, BufferedImage.TYPE_INT_RGB);
        float max = isDecibels ? lowestDecibel() : 0.0f;
        if (normalize)
            for (float[] bin : values)
                for (float magnitude : bin)
                    max = Math.max(max, magnitude);
        BufferedImage image = new BufferedImage(frameCount, frequencies.length, BufferedImage.TYPE_INT_RGB);
        if (normalize && (isDecibels ? max <= lowestDecibel() : max == 0.0f))
            return image;
        float upper = normalize ? max : (isDecibels ? 0.0f : 1.0f);
        for (int bin = 0; bin < frequencies.length; ++bin)
            for (int frame = 0; frame < frameCount; ++frame) {
                float value = isDecibels ? (values[bin][frame] - lowestDecibel()) / (upper - lowestDecibel())
                        : values[bin][frame] / upper;
                value = Math.max(0.0f, Math.min(1.0f, value));
                if (isDecibels && value == 0.0f) {
                    image.setRGB(frame, frequencies.length - 1 - bin, 0);
                    continue;
                }
                image.setRGB(frame, frequencies.length - 1 - bin,
                        colorGradient.getColor(value).getRGB());
            }
        return image;
    }

    /**
     * Renders the spectrogram with normalization and the Inferno palette.
     *
     * @return the rendered spectrogram image
     */
    public BufferedImage toImage() {
        return toImage(true, ColorGradient.createInferno());
    }

    /**
     * Renders with the selected normalization and the Inferno palette.
     *
     * @param normalize whether to scale the image to the spectrogram maximum
     * @return the rendered spectrogram image
     */
    public BufferedImage toImage(boolean normalize) {
        return toImage(normalize, ColorGradient.createInferno());
    }
}

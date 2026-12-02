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

import java.io.IOException;
import java.util.ArrayList;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * Magnitudes of a complex Morlet CWT sampled on a logarithmic frequency grid.
 * Frames are centered at sample 0, hopSize, ...; samples outside the input are zero.
 * @author Lars Engeln
 */
public final class WaveletSpectrogram extends LogSpectrogram {
    // Integral of exp(-x^2/2) over the truncated range [-4, 4].
    private static final double GAUSSIAN_INTEGRAL = Math.sqrt(2.0 * Math.PI) * 0.9999366575163338;

    /**
     * Initializes a wavelet spectrogram from its frequency and magnitude arrays.
     *
     * @param sampleRate sample rate in samples per second
     * @param hopSize distance between frame centers in samples
     * @param frameCount number of time frames
     * @param frequencies center frequencies in Hz, ordered by bin
     * @param magnitudes magnitude rows indexed by bin and then frame
     */
    private WaveletSpectrogram(double sampleRate, int binsPerSecond, int frameCount, double[] frequencies, float[][] magnitudes) {
        super(sampleRate, binsPerSecond, frameCount, frequencies, magnitudes);
    }

    /**
     * Computes the CWT using direct convolution, parallelized over frequency bins.
     * Bandwidth is the full width at half maximum of the wavelet's power response;
     * Q is set to 1 / (2^(1 / binsPerOctave) - 1). The Gaussian is truncated
     * at four standard deviations. Magnitudes are normalized approximately to
     * the amplitude of a sinusoid at the bin center, away from signal boundaries.
     *
     * @param samples normalized mono PCM samples in the range [-1, 1]
     * @param sampleRate samples per second
     * @param binsPerSecond number of output frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @return the computed spectrogram
     * @throws IOException if a worker fails or the calling thread is interrupted
     */
    public static WaveletSpectrogram compute(double[] samples, double sampleRate, int binsPerSecond,
                                              double minFrequency, double maxFrequency,
                                              int binsPerSemitone, int threads) throws IOException {
        if (samples == null || !Double.isFinite(sampleRate) || sampleRate <= 0.0
                || binsPerSecond <= 0 || !Double.isFinite(minFrequency) || minFrequency <= 0.0
                || !Double.isFinite(maxFrequency) || maxFrequency < minFrequency
                || maxFrequency > sampleRate / 2.0 || binsPerSemitone < 1
                || binsPerSemitone > 1000 || threads < 1) {
            throw new IllegalArgumentException("Invalid wavelet analysis parameters");
        }
        int hopSize = hopSizeForBinsPerSecond(sampleRate, binsPerSecond);
        double[] input = samples.clone();
        for (double sample : input) {
            if (!Double.isFinite(sample) || Math.abs(sample) > 1.0)
                throw new IllegalArgumentException("Audio samples must be finite and in the range [-1, 1]");
        }
        // Place center frequencies on a logarithmic grid, ending at or below maxFrequency.
        int binsPerOctave = 12 * binsPerSemitone;
        double binCount = Math.floor(binsPerOctave * (Math.log(maxFrequency / minFrequency) / Math.log(2.0))) + 1.0;
        if (!Double.isFinite(binCount) || binCount > MAX_FREQUENCY_BINS)
            throw new IllegalArgumentException("Too many frequency bins");
        int bins = (int) binCount;
        // Output frames are centered at multiples of hopSize within the input.
        int frames = input.length == 0 ? 0 : 1 + (input.length - 1) / hopSize;
        double[] frequencies = new double[bins];
        float[][] magnitudes = new float[bins][frames];
        for (int bin = 0; bin < bins; ++bin)
            frequencies[bin] = minFrequency * Math.pow(2.0, (double) bin / binsPerOctave);

        if (frames == 0)
            return new WaveletSpectrogram(sampleRate, binsPerSecond, frames, frequencies, magnitudes);

        // Set the Morlet frequency-to-bandwidth ratio using the nominal bin spacing;
        // omega sets the Gaussian power response's full width at half maximum.
        double q = 1.0 / Math.expm1(Math.log(2.0) / binsPerOctave);
        double omega = 2.0 * Math.sqrt(Math.log(2.0)) * q;
        if (!Double.isFinite((omega / (2.0 * Math.PI)) * (sampleRate / minFrequency)))
            throw new IllegalArgumentException("Wavelet scale is too large");
        // Each task calculates one independent frequency row.
        ExecutorService executor = Executors.newFixedThreadPool(Math.min(threads, bins));
        ArrayList<Future<?>> futures = new ArrayList<>(bins);
        try {
            for (int bin = 0; bin < bins; ++bin) {
                final int index = bin;
                futures.add(executor.submit(() -> {
                    calculateBin(input, sampleRate, hopSize, frequencies[index], omega, magnitudes[index]);
                    return null;
                }));
            }
            for (Future<?> future : futures)
                future.get();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException("Wavelet analysis interrupted", e);
        } catch (ExecutionException e) {
            throw new IOException("Wavelet analysis failed", e.getCause());
        } finally {
            executor.shutdownNow();
        }
        return new WaveletSpectrogram(sampleRate, binsPerSecond, frames, frequencies, magnitudes);
    }

    /**
     * Calculates the magnitude row for one frequency bin.
     *
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param hopSize distance between frame centers in samples
     * @param frequency center frequency in Hz
     * @param omega dimensionless Morlet carrier frequency
     * @param output destination array for the calculated magnitudes
     * @throws InterruptedException if the worker thread is interrupted
     */
    private static void calculateBin(double[] samples, double sampleRate, int hopSize, double frequency,
                                     double omega, float[] output) throws InterruptedException {
        // Gaussian width is in samples: lower frequencies require longer wavelets.
        double sigma = (omega / (2.0 * Math.PI)) * (sampleRate / frequency);
        // Truncate at four standard deviations and at the largest usable input offset.
        int radius = (int) Math.min(samples.length - 1.0, Math.ceil(4.0 * sigma));
        double[] real = new double[radius + 1];
        double[] imaginary = new double[radius + 1];
        double angularFrequency = 2.0 * Math.PI * frequency / sampleRate;
        // Subtract the Morlet DC correction from the real carrier before windowing.
        double correction = Math.exp(-0.5 * omega * omega);
        for (int offset = 0; offset <= radius; ++offset) {
            if ((offset & KERNEL_INTERRUPT_CHECK_MASK) == 0 && Thread.currentThread().isInterrupted())
                throw new InterruptedException();
            double x = offset / sigma;
            double envelope = Math.exp(-0.5 * x * x);
            real[offset] = envelope * (Math.cos(angularFrequency * offset) - correction);
            imaginary[offset] = envelope * Math.sin(angularFrequency * offset);
        }
        // Normalize by the truncated Gaussian area; factor two approximates real-tone amplitude.
        double scale = 2.0 / (GAUSSIAN_INTEGRAL * sigma);
        for (int frame = 0; frame < output.length; ++frame) {
            if (Thread.currentThread().isInterrupted())
                throw new InterruptedException();
            int center = (int) ((long) frame * hopSize);
            double re = samples[center] * real[0];
            double im = 0.0;
            // Outside the signal, samples are zero. The real kernel is even and the
            // imaginary kernel is odd, so the left-hand imaginary contribution changes sign.
            int left = Math.min(radius, center);
            int right = Math.min(radius, samples.length - 1 - center);
            for (int offset = 1; offset <= left; ++offset) {
                if ((offset & INTERRUPT_CHECK_MASK) == 0 && Thread.currentThread().isInterrupted())
                    throw new InterruptedException();
                double sample = samples[center - offset];
                re += sample * real[offset];
                im -= sample * imaginary[offset];
            }
            for (int offset = 1; offset <= right; ++offset) {
                if ((offset & INTERRUPT_CHECK_MASK) == 0 && Thread.currentThread().isInterrupted())
                    throw new InterruptedException();
                double sample = samples[center + offset];
                re += sample * real[offset];
                im += sample * imaginary[offset];
            }
            // Store the magnitude of the complex wavelet response, not its phase.
            output[frame] = (float) (Math.hypot(re, im) * scale);
        }
    }

}

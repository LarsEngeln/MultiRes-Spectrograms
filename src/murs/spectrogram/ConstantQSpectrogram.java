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
 * Magnitude of a windowed constant-Q transform. For each logarithmically spaced
 * center frequency, a windowed complex sinusoid is correlated directly with
 * the signal at every frame center. Each bin is calculated independently: its
 * coefficient is not derived from neighboring bins or harmonic partials.
 * Low frequencies use longer windows to maintain a nominal constant ratio
 * between center frequency and bin spacing. This improves frequency resolution
 * at the expense of temporal localization and computation time. The actual
 * frequency response and overlap between bins also depend on the window type.
 * @author Lars Engeln
 */
public class ConstantQSpectrogram extends LogSpectrogram {
    /**
     * Initializes a constant-Q spectrogram from its frequency and magnitude arrays.
     *
     * @param sampleRate sample rate in samples per second
     * @param hopSize distance between frame centers in samples
     * @param frameCount number of time frames
     * @param frequencies center frequencies in Hz, ordered by bin
     * @param magnitudes magnitude rows indexed by bin and then frame
     * @param decibels whether magnitudes are expressed in dBFS rather than linear units
     */
    ConstantQSpectrogram(double sampleRate, int binsPerSecond, int frameCount, double[] frequencies, float[][] magnitudes, boolean decibels) {
        super(sampleRate, binsPerSecond, frameCount, frequencies, magnitudes, decibels);
    }

    /**
     * Initializes a constant-Q spectrogram from its frequency and magnitude arrays.
     *
     * @param sampleRate sample rate in samples per second
     * @param hopSize distance between frame centers in samples
     * @param firstFrame first frame on the original hop grid, inclusive
     * @param frameCount number of time frames
     * @param frequencies center frequencies in Hz, ordered by bin
     * @param magnitudes magnitude rows indexed by bin and then frame
     * @param decibels whether magnitudes are expressed in dBFS rather than linear units
     */
    private ConstantQSpectrogram(double sampleRate, int binsPerSecond, int firstFrame, int frameCount,
                                double[] frequencies, float[][] magnitudes, boolean decibels) {
        super(sampleRate, binsPerSecond, firstFrame, frameCount, frequencies, magnitudes, decibels);
    }

    /**
     * Computes complex coefficients by direct correlation with frequency-dependent
     * Blackman-Harris-windowed sinusoids. For B bins per octave, Q = 1/(2^(1/B)-1)
     * and window length is ceil(Q * sampleRate / frequency). Frame centers are
     * multiples of hopSize. The linear magnitude is 2 * |coefficient| / sum(window);
     * it approximately matches the amplitude of an interior real sinusoid except
     * near DC and Nyquist. At Nyquist it is instead |coefficient| / sum(window).
     * The default result is 20*log10(magnitude), floored at -120 dBFS.
     * Work is parallelized over frequency bins.
     *
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of workers
     * @return the computed spectrogram
     * @throws IOException if a worker fails or the caller is interrupted
     */
    public static ConstantQSpectrogram compute(double[] samples, double sampleRate, int binsPerSecond,
                                                double minFrequency, double maxFrequency,
                                                int binsPerSemitone, int threads) throws IOException {
        return compute(samples, sampleRate, binsPerSecond, minFrequency, maxFrequency, binsPerSemitone, threads, Window.Type.BLACKMAN_HARRIS);
    }

    /**
     * Computes a constant-Q spectrogram with the specified periodic window.
     * The length, normalization, frame placement and parallelism are the same
     * as in the Blackman-Harris-default overload.
     *
     * Window instances and their lazily computed values are shared by type and length.
     *
     * @param window Hann or four-term Blackman-Harris analysis window type
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @return the computed spectrogram
     * @throws IOException if a worker fails or the caller is interrupted
     */
    public static ConstantQSpectrogram compute(double[] samples, double sampleRate, int binsPerSecond,
                                                double minFrequency, double maxFrequency,
                                                int binsPerSemitone, int threads, Window.Type window) throws IOException {
        return compute(samples, sampleRate, binsPerSecond, minFrequency, maxFrequency, binsPerSemitone, threads, window, true);
    }

    /**
     * Select dBFS (true) or linear magnitudes (false).
     *
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @param window periodic analysis window type
     * @param decibels whether magnitudes are expressed in dBFS rather than linear units
     * @return the computed spectrogram
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    public static ConstantQSpectrogram compute(double[] samples, double sampleRate, int binsPerSecond,
                                               double minFrequency, double maxFrequency, int binsPerSemitone,
                                               int threads, Window.Type window, boolean decibels) throws IOException {
        return compute(samples, sampleRate, binsPerSecond, minFrequency, maxFrequency, binsPerSemitone, threads,
                window, 1.0, null, decibels);
    }

    /**
     * Computes a CQT while reporting finished frequency rows to a single-use handle.
     * The caller may poll the handle from another thread while this method blocks.
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @param window periodic analysis window type
     * @param progress single-use progress handle
     * @return the computed spectrogram
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    public static ConstantQSpectrogram compute(double[] samples, double sampleRate, int binsPerSecond,
                                               double minFrequency, double maxFrequency, int binsPerSemitone,
                                               int threads, Window.Type window, SpectrogramProgress progress) throws IOException {
        return compute(samples, sampleRate, binsPerSecond, minFrequency, maxFrequency, binsPerSemitone, threads, window, true, progress);
    }

    /**
     * Select output units and report finished rows in those same units.
     *
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @param window periodic analysis window type
     * @param decibels whether magnitudes are expressed in dBFS rather than linear units
     * @param progress single-use progress handle
     * @return the computed spectrogram
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    public static ConstantQSpectrogram compute(double[] samples, double sampleRate, int binsPerSecond,
                                               double minFrequency, double maxFrequency, int binsPerSemitone,
                                               int threads, Window.Type window, boolean decibels, SpectrogramProgress progress) throws IOException {
        if (progress == null)
            throw new IllegalArgumentException("Progress handle must not be null");
        return compute(samples, sampleRate, binsPerSecond, minFrequency, maxFrequency, binsPerSemitone, threads,
                window, 1.0, new BinObserver() {
                    /**
                     * Starts progress reporting for an analysis.
                     *
                     * @param bins number of frequency bins
                     * @param frames number of time frames
                     */
                    public void start(int bins, int frames) {
                        progress.start(frames == 0 ? 0 : bins);
                    }

                    /**
                     * Reports a completed frequency row.
                     *
                     * @param bin zero-based frequency bin index
                     * @param row magnitudes in frame order
                     * @throws IOException if analysis or progress reporting fails or is interrupted
                     */
                    public void complete(int bin, float[] row) throws IOException {
                        progress.complete(SpectrogramProgress.Stage.CQT, bin, row);
                    }
                }, decibels);
    }

    /**
     * Computes a half-open range of frames from the original signal, using
     * Blackman-Harris windows and dBFS output.
     *
     * <p>Frame indices refer to the full analysis grid: frame k is centered at
     * sample k * hopSize. The result is indexed locally from zero, but
     * {@link #getTime(int)} returns times relative to the original signal.
     * Windows use the original samples on both sides of the selected range;
     * only samples beyond the signal's boundaries are zero-padded.</p>
     *
     * @param firstFrame first frame to compute, inclusive
     * @param endFrame last frame to compute, exclusive; at most the full frame count
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @return the computed spectrogram for the selected frame range
     * @throws IllegalArgumentException if the range or analysis parameters are invalid
     * @throws IOException if a worker fails or the caller is interrupted
     */
    public static ConstantQSpectrogram computeFrames(double[] samples, double sampleRate, int binsPerSecond,
                                                     double minFrequency, double maxFrequency, int binsPerSemitone,
                                                     int threads, int firstFrame, int endFrame) throws IOException {
        return computeFrames(samples, sampleRate, binsPerSecond, minFrequency, maxFrequency, binsPerSemitone,
                threads, Window.Type.BLACKMAN_HARRIS, true, firstFrame, endFrame);
    }

    /**
     * Computes a frame range with the selected window and output units.
     *
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @param window periodic analysis window type
     * @param decibels whether magnitudes are expressed in dBFS rather than linear units
     * @param firstFrame first frame on the original hop grid, inclusive
     * @param endFrame exclusive end frame on the original hop grid
     * @return the computed spectrogram for the selected frame range
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    public static ConstantQSpectrogram computeFrames(double[] samples, double sampleRate, int binsPerSecond,
                                                     double minFrequency, double maxFrequency, int binsPerSemitone,
                                                     int threads, Window.Type window, boolean decibels,
                                                     int firstFrame, int endFrame) throws IOException {
        if (firstFrame < 0 || endFrame < firstFrame)
            throw new IllegalArgumentException("Invalid constant-Q frame range");
        return computeRange(samples, sampleRate, binsPerSecond, minFrequency, maxFrequency, binsPerSemitone,
                threads, window, 1.0, null, null, decibels, firstFrame, endFrame);
    }

    /**
     * Computes a frame range and reports each completed frequency row in local
     * frame order. A progress handle cannot be reused.
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @param window periodic analysis window type
     * @param decibels whether magnitudes are expressed in dBFS rather than linear units
     * @param firstFrame first frame on the original hop grid, inclusive
     * @param endFrame exclusive end frame on the original hop grid
     * @param progress single-use progress handle
     * @return the computed spectrogram for the selected frame range
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    public static ConstantQSpectrogram computeFrames(double[] samples, double sampleRate, int binsPerSecond,
                                                     double minFrequency, double maxFrequency, int binsPerSemitone,
                                                     int threads, Window.Type window, boolean decibels,
                                                     int firstFrame, int endFrame, SpectrogramProgress progress) throws IOException {
        if (progress == null)
            throw new IllegalArgumentException("Progress handle must not be null");
        if (firstFrame < 0 || endFrame < firstFrame)
            throw new IllegalArgumentException("Invalid constant-Q frame range");
        return computeRange(samples, sampleRate, binsPerSecond, minFrequency, maxFrequency, binsPerSemitone,
                threads, window, 1.0, null, new BinObserver() {
                    /**
                     * Starts progress reporting for an analysis.
                     *
                     * @param bins number of frequency bins
                     * @param frames number of time frames
                     */
                    public void start(int bins, int frames) {
                        progress.start(frames == 0 ? 0 : bins);
                    }

                    /**
                     * Reports a completed frequency row.
                     *
                     * @param bin zero-based frequency bin index
                     * @param row magnitudes in frame order
                     * @throws IOException if analysis or progress reporting fails or is interrupted
                     */
                    public void complete(int bin, float[] row) throws IOException {
                        progress.complete(SpectrogramProgress.Stage.CQT, bin, row);
                    }
                }, decibels, firstFrame, endFrame);
    }

    public interface BinObserver {
        /**
         * Starts progress reporting for an analysis.
         *
         * @param bins number of frequency bins
         * @param frames number of time frames
         */
        void start(int bins, int frames);
        /**
         * Reports a completed frequency row.
         *
         * @param bin zero-based frequency bin index
         * @param row magnitudes in frame order
         * @throws IOException if analysis or progress reporting fails or is interrupted
         */
        void complete(int bin, float[] row) throws IOException;
    }

    /**
     * Computes a spectrogram with the specified analysis parameters.
     *
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @param window periodic analysis window type
     * @param windowScale positive multiplier for the nominal window length
     * @return the computed spectrogram
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    public static ConstantQSpectrogram compute(double[] samples, double sampleRate, int binsPerSecond,
                                       double minFrequency, double maxFrequency,
                                       int binsPerSemitone, int threads, Window.Type window,
                                       double windowScale) throws IOException {
        return compute(samples, sampleRate, binsPerSecond, minFrequency, maxFrequency, binsPerSemitone, threads, window, windowScale, null, true);
    }

    /**
     * Computes a spectrogram with the specified analysis parameters.
     *
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @param window periodic analysis window type
     * @param windowScale positive multiplier for the nominal window length
     * @param observer optional observer notified of the computation and completed rows
     * @param decibels whether magnitudes are expressed in dBFS rather than linear units
     * @return the computed spectrogram
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    public static ConstantQSpectrogram compute(double[] samples, double sampleRate, int binsPerSecond,
                                       double minFrequency, double maxFrequency,
                                       int binsPerSemitone, int threads, Window.Type window,
                                       double windowScale, BinObserver observer, boolean decibels) throws IOException {
        return compute(samples, sampleRate, binsPerSecond, minFrequency, maxFrequency, binsPerSemitone, threads,
                window, windowScale, null, observer, decibels);
    }

    /**
     * Computes a spectrogram with the specified analysis parameters.
     *
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @param window periodic analysis window type
     * @param windowScale positive multiplier for the nominal window length
     * @param binOrder optional order of unique, contiguous frequency bins to compute
     * @param observer optional observer notified of the computation and completed rows
     * @param decibels whether magnitudes are expressed in dBFS rather than linear units
     * @return the computed spectrogram
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    public static ConstantQSpectrogram compute(double[] samples, double sampleRate, int binsPerSecond,
                                       double minFrequency, double maxFrequency,
                                       int binsPerSemitone, int threads, Window.Type window,
                                       double windowScale, int[] binOrder, BinObserver observer,
                                       boolean decibels) throws IOException {
        return computeRange(samples, sampleRate, binsPerSecond, minFrequency, maxFrequency, binsPerSemitone,
                threads, window, windowScale, binOrder, observer, decibels, 0, -1);
    }

    /**
     * Computes the specified frame range and selected frequency bins.
     *
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @param window periodic analysis window type
     * @param windowScale positive multiplier for the nominal window length
     * @param binOrder optional order of unique, contiguous frequency bins to compute
     * @param observer optional observer notified of the computation and completed rows
     * @param decibels whether magnitudes are expressed in dBFS rather than linear units
     * @param firstFrame first frame on the original hop grid, inclusive
     * @param endFrame exclusive end frame on the original hop grid; -1 selects the full remaining range where supported
     * @return the computed spectrogram for the selected frames and bins
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    public static ConstantQSpectrogram computeRange(double[] samples, double sampleRate, int binsPerSecond,
                                             double minFrequency, double maxFrequency,
                                             int binsPerSemitone, int threads, Window.Type window,
                                             double windowScale, int[] binOrder, BinObserver observer,
                                             boolean decibels, int firstFrame, int endFrame) throws IOException {
        int hopSize = hopSizeForBinsPerSecond(sampleRate, binsPerSecond);
        if (samples == null || !Double.isFinite(sampleRate) || sampleRate <= 0.0
                || !Double.isFinite(minFrequency) || minFrequency <= 0.0
                || !Double.isFinite(maxFrequency) || maxFrequency < minFrequency
                || maxFrequency > sampleRate / 2.0 || binsPerSemitone < 1
                || binsPerSemitone > 1000 || threads < 1 || window == null
                || !Double.isFinite(windowScale) || windowScale <= 0.0)
            throw new IllegalArgumentException("Invalid constant-Q analysis parameters");

        // Use the same immutable snapshot for all workers even if the caller
        // subsequently modifies its array. Validate it before starting any tasks.
        double[] input = samples.clone();
        for (double sample : input)
            if (!Double.isFinite(sample) || Math.abs(sample) > 1.0)
                throw new IllegalArgumentException("Audio samples must be finite and in the range [-1, 1]");

        // B bins per octave means adjacent centers have ratio 2^(1/B), so
        // bin k is minFrequency * 2^(k/B). Count the centers up to the
        // permitted maximum, including the first bin at minFrequency.
        int binsPerOctave = 12 * binsPerSemitone;
        double count = Math.floor(binsPerOctave * (Math.log(maxFrequency / minFrequency) / Math.log(2.0))) + 1.0;
        if (!Double.isFinite(count) || count > MAX_FREQUENCY_BINS)
            throw new IllegalArgumentException("Too many frequency bins");
        // The next center is f * 2^(1/B), so f / (next - f) is independent
        // of f. expm1 retains precision when the spacing is small. This Q sets
        // the nominal window length, not an exact measured filter bandwidth.
        // Internal window scaling changes time/frequency resolution without
        // changing the grid; the public standard CQT uses a scale of one.
        double q = windowScale / Math.expm1(Math.log(2.0) / binsPerOctave);

        int bins = (int) count;
        int firstBin = 0;
        int analysisBins = bins;
        // Internal callers may schedule a contiguous portion of the grid in a
        // different order (e.g. high-energy bins first). The result remains
        // stored in ascending frequency order, independently of task order.
        if (binOrder != null) {
            analysisBins = binOrder.length;
            if (analysisBins > bins)
                throw new IllegalArgumentException("Invalid constant-Q bin order");
            boolean[] scheduled = new boolean[bins];
            firstBin = bins;
            int lastBin = -1;
            for (int bin : binOrder) {
                if (bin < 0 || bin >= bins || scheduled[bin])
                    throw new IllegalArgumentException("Invalid constant-Q bin order");
                scheduled[bin] = true;
                firstBin = Math.min(firstBin, bin);
                lastBin = Math.max(lastBin, bin);
            }
            if (analysisBins > 0 && lastBin - firstBin + 1 != analysisBins)
                throw new IllegalArgumentException("Selected constant-Q bins must be contiguous");
        }
        if (analysisBins > 0) {
            // Length decreases as frequency increases. Check the lowest
            // selected frequency for overflow and maxFrequency for a minimum
            // length compatible with the periodic window's coherent gain.
            double analysisMinFrequency = minFrequency * Math.pow(2.0, (double) firstBin / binsPerOctave);
            double maxWindow = Math.ceil(q * (sampleRate / analysisMinFrequency));
            double minWindow = Math.ceil(q * (sampleRate / maxFrequency));
            if (!Double.isFinite(maxWindow) || maxWindow > Integer.MAX_VALUE || minWindow < 4)
                throw new IllegalArgumentException("Constant-Q window length must be between 4 and Integer.MAX_VALUE");
        }
        // Centers are 0, hopSize, ... strictly inside the input. The windows
        // may extend past either boundary; those missing samples contribute zero.
        int fullFrames = input.length == 0 ? 0 : 1 + (input.length - 1) / hopSize;
        if (endFrame == -1)
            endFrame = fullFrames;
        if (firstFrame < 0 || endFrame < firstFrame || endFrame > fullFrames)
            throw new IllegalArgumentException("Invalid constant-Q frame range");
        int frames = endFrame - firstFrame;
        // Store one row per frequency and one column per time frame.
        double[] frequencies = new double[analysisBins];
        float[][] magnitudes = new float[analysisBins][frames];
        for (int bin = 0; bin < analysisBins; ++bin)
            frequencies[bin] = minFrequency * Math.pow(2.0, (double) (firstBin + bin) / binsPerOctave);

        if (observer != null)
            observer.start(analysisBins, frames);
        if (frames == 0 || analysisBins == 0)
            return new ConstantQSpectrogram(sampleRate, binsPerSecond, firstFrame, frames, frequencies, magnitudes, decibels);

        // Each task owns a frequency row, so workers need no cross-thread
        // accumulation. Limit the pool to the requested worker and bin counts.
        ExecutorService executor = Executors.newFixedThreadPool(Math.min(threads, analysisBins));
        ArrayList<Future<?>> futures = new ArrayList<>(analysisBins);
        try {
            for (int position = 0; position < analysisBins; ++position) {
                final int index = binOrder == null ? position : binOrder[position];
                final int row = index - firstBin;
                futures.add(executor.submit(() -> {
                    calculateBin(input, sampleRate, hopSize, firstFrame, frequencies[row], q, window, magnitudes[row]);
                    // Convert the finished linear row before notifying observers;
                    // progress callbacks therefore see the requested output units.
                    if (decibels) {
                        for (int frame = 0; frame < frames; ++frame) {
                            if ((frame & INTERRUPT_CHECK_MASK) == 0 && Thread.currentThread().isInterrupted())
                                throw new InterruptedException();
                            magnitudes[row][frame] = toDecibels(magnitudes[row][frame]);
                        }
                    }
                    if (observer != null)
                        observer.complete(index, magnitudes[row]);
                    return null;
                }));
            }
            // Await every task so no partially computed result is returned.
            for (Future<?> future : futures)
                future.get();
        } catch (InterruptedException e) {
            // Preserve the caller's interruption and cancel remaining work below.
            Thread.currentThread().interrupt();
            throw new IOException("Constant-Q analysis interrupted", e);
        } catch (ExecutionException e) {
            throw new IOException("Constant-Q analysis failed", e.getCause());
        } finally {
            executor.shutdownNow();
        }
        return new ConstantQSpectrogram(sampleRate, binsPerSecond, firstFrame, frames, frequencies, magnitudes, decibels);
    }

    /**
     * Calculates the magnitude row for one frequency bin.
     *
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param hopSize distance between frame centers in samples
     * @param firstFrame first frame on the original hop grid, inclusive
     * @param frequency center frequency in Hz
     * @param q scaled constant-Q frequency-to-spacing ratio
     * @param windowType periodic analysis window type
     * @param output destination array for the calculated magnitudes
     * @throws InterruptedException if the worker thread is interrupted
     */
    private static void calculateBin(double[] samples, double sampleRate, int hopSize, int firstFrame,
                                     double frequency, double q, Window.Type windowType, float[] output) throws InterruptedException {
        // A window spans approximately q cycles: length / sampleRate is q / frequency.
        // Thus lower bins have longer windows and finer absolute frequency resolution.
        int length = (int) Math.ceil(q * (sampleRate / frequency));
        // Window instances and individual periodic window weights are shared
        // by type and length; the complex carrier below is specific to this bin.
        Window window = Window.getInstance(windowType, length);
        int half = length / 2;
        // Window index half is at the frame center. For even lengths this
        // leaves one more position on the left than on the right. No frame
        // can use offsets beyond the signal length, even for a longer window.
        int leftRadius = Math.min(half, samples.length - 1);
        int rightRadius = Math.min(length - half - 1, samples.length - 1);
        double[] leftReal = new double[leftRadius + 1];
        double[] leftImaginary = new double[leftRadius + 1];
        double[] rightReal = new double[rightRadius + 1];
        double[] rightImaginary = new double[rightRadius + 1];
        // Precompute the complex, windowed carrier once per bin and reuse it
        // at every frame. Splitting it into left and right offsets avoids
        // negative array indices in the correlation loops. The positive sine
        // convention affects phase sign but not the magnitude returned here.
        double angularFrequency = 2.0 * Math.PI * frequency / sampleRate;
        for (int offset = -leftRadius; offset <= rightRadius; ++offset) {
            if ((offset & KERNEL_INTERRUPT_CHECK_MASK) == 0 && Thread.currentThread().isInterrupted())
                throw new InterruptedException();
            double weight = window.getValue(offset + half);
            double real = weight * Math.cos(angularFrequency * offset);
            double imaginary = weight * Math.sin(angularFrequency * offset);
            if (offset <= 0) {
                leftReal[-offset] = real;
                leftImaginary[-offset] = imaginary;
            }
            if (offset >= 0) {
                rightReal[offset] = real;
                rightImaginary[offset] = imaginary;
            }
        }
        // Coherent gain is the mean window weight, so length * gain is the
        // full window sum. Keep that denominator even at signal boundaries:
        // zero padding attenuates partial windows rather than renormalizing them.
        // A real sinusoid normally has positive and negative frequency components;
        // multiply the positive-frequency magnitude by two to approximate its
        // amplitude. Nyquist is its own negative-frequency counterpart, so do
        // not double it. Near DC or Nyquist the approximation can be less accurate.
        double scale = (frequency == sampleRate / 2.0 ? 1.0 : 2.0) / (length * window.getCoherentGain());
        for (int frame = 0; frame < output.length; ++frame) {
            if (Thread.currentThread().isInterrupted())
                throw new InterruptedException();
            int center = (int) (((long) firstFrame + frame) * hopSize);
            // The center's sine weight is zero. Add it once before processing
            // the left and right halves; the arrays both contain offset zero.
            double re = samples[center] * rightReal[0];
            double im = 0.0;
            // Correlate only samples within the signal. Their missing neighbors
            // contribute zero, so neither padding arrays nor out-of-range reads
            // are needed. Separate real and imaginary sums preserve phase until
            // the coefficient magnitude is formed.
            int left = Math.min(leftRadius, center);
            int right = Math.min(rightRadius, samples.length - 1 - center);
            for (int offset = 1; offset <= left; ++offset) {
                if ((offset & INTERRUPT_CHECK_MASK) == 0 && Thread.currentThread().isInterrupted())
                    throw new InterruptedException();
                double sample = samples[center - offset];
                re += sample * leftReal[offset];
                im += sample * leftImaginary[offset];
            }
            for (int offset = 1; offset <= right; ++offset) {
                if ((offset & INTERRUPT_CHECK_MASK) == 0 && Thread.currentThread().isInterrupted())
                    throw new InterruptedException();
                double sample = samples[center + offset];
                re += sample * rightReal[offset];
                im += sample * rightImaginary[offset];
            }
            // The magnitude is independent of phase; scaling approximately
            // restores sinusoid amplitude. Phase and individual harmonic
            // components are not retained in this row.
            output[frame] = (float) (Math.hypot(re, im) * scale);
        }
    }
}

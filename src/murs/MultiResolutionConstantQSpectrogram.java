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

package murs;

import murs.spectrogram.ConstantQSpectrogram;
import murs.spectrogram.LogSpectrogram;
import murs.spectrogram.SpectrogramProgress;
import murs.spectrogram.Window;

import java.io.IOException;
import java.util.Arrays;

/**
 * Combines short- and long-window constant-Q analyses on a shared frequency grid.
 * The short window favors time localization; the long window favors frequency
 * selectivity. Where the long analysis is run, the combined value is their
 * pointwise minimum; below its adaptive low cut, short-window magnitudes are
 * retained. This is a conservative visualization, not an invertible transform
 * or a calibrated amplitude estimate.
 * @author Lars Engeln
 */
public final class MultiResolutionConstantQSpectrogram extends LogSpectrogram {
    private final ConstantQSpectrogram shortSpectrogram;
    private final ConstantQSpectrogram longSpectrogram;
    /**
     * Initializes a combined spectrogram and its component analyses.
     *
     * @param sampleRate sample rate in samples per second
     * @param hopSize distance between frame centers in samples
     * @param firstFrame first frame on the original hop grid, inclusive
     * @param frequencies center frequencies in Hz, ordered by bin
     * @param magnitudes magnitude rows indexed by bin and then frame
     * @param shortSpectrogram short-window analysis
     * @param longSpectrogram long-window analysis, possibly restricted to higher bins
     */
    private MultiResolutionConstantQSpectrogram(double sampleRate, int binsPerSecond, int firstFrame, double[] frequencies,
                                                float[][] magnitudes, ConstantQSpectrogram shortSpectrogram,
                                                ConstantQSpectrogram longSpectrogram) {
        super(sampleRate, binsPerSecond, firstFrame, shortSpectrogram.getFrameCount(), frequencies, magnitudes, shortSpectrogram.isDecibels());
        this.shortSpectrogram = shortSpectrogram;
        this.longSpectrogram = longSpectrogram;
    }

    /**
     * Computes two constant-Q analyses sequentially, each parallelized over bins, and
     * combines their magnitudes with a pointwise minimum where both are computed.
     * Their window lengths are ceil(scale * Q * sampleRate / frequency), where Q is defined by the
     * common bins-per-octave grid. The same periodic window, normalization,
     * frame centers and zero padding are used in both analyses. Adaptive low cut
     * is enabled by default; bins below the cutoff retain their short-window values.
     *
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum workers used by each analysis
     * @param window periodic analysis window
     * @param shortWindowScale positive multiplier for the short window length
     * @param longWindowScale multiplier for the long window length, greater than shortWindowScale
     * @return the combined spectrogram and its individual analyses
     * @throws IOException if a worker fails or the caller is interrupted
     */
    public static MultiResolutionConstantQSpectrogram compute(double[] samples, double sampleRate, int binsPerSecond,
                                                              double minFrequency, double maxFrequency,
                                                              int binsPerSemitone, int threads,
                                                              Window.Type window,
                                                              double shortWindowScale, double longWindowScale) throws IOException {
        return computeInternal(samples, sampleRate, binsPerSecond,
                minFrequency, maxFrequency, binsPerSemitone,
                threads, window, shortWindowScale, longWindowScale, true, true, null);
    }

    /**
     * Select dBFS (true) or linear magnitudes (false) for both analyses and their minimum.
     *
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @param window periodic analysis window type
     * @param shortWindowScale positive multiplier for the short window length
     * @param longWindowScale long window multiplier, greater than shortWindowScale
     * @param decibels whether magnitudes are expressed in dBFS rather than linear units
     * @return the computed spectrogram
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    public static MultiResolutionConstantQSpectrogram compute(double[] samples, double sampleRate, int binsPerSecond,
                                                              double minFrequency, double maxFrequency,
                                                              int binsPerSemitone, int threads,
                                                              Window.Type window,
                                                              double shortWindowScale, double longWindowScale,
                                                              boolean decibels) throws IOException {
        return computeInternal(samples, sampleRate, binsPerSecond,
                minFrequency, maxFrequency, binsPerSemitone,
                threads, window, shortWindowScale, longWindowScale, decibels, true, null);
    }

    /**
     * Select dBFS or linear magnitudes and control adaptive low-frequency pruning.
     * @param decibels return dBFS values instead of linear magnitudes
     * @param adaptiveLowCut skip long-window bins below the lowest short-window row above average energy
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @param window periodic analysis window type
     * @param shortWindowScale positive multiplier for the short window length
     * @param longWindowScale long window multiplier, greater than shortWindowScale
     * @return the computed spectrogram
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    public static MultiResolutionConstantQSpectrogram compute(double[] samples, double sampleRate, int binsPerSecond,
                                                              double minFrequency, double maxFrequency,
                                                              int binsPerSemitone, int threads,
                                                              Window.Type window,
                                                              double shortWindowScale, double longWindowScale,
                                                              boolean decibels, boolean adaptiveLowCut) throws IOException {
        return computeInternal(samples, sampleRate, binsPerSecond,
                minFrequency, maxFrequency, binsPerSemitone,
                threads, window, shortWindowScale, longWindowScale, decibels, adaptiveLowCut, null);
    }

    /**
     * Reports short-window rows as SHORT and combined rows as FINAL.
     * Progress counts short rows plus the long rows actually computed.
     * The long-window pass queues bins by descending energy in their short-window
     * rows; equal-energy bins retain ascending frequency order. By default,
     * only bins from the lowest short-window row above the mean row energy
     * upward are included in the long-window analysis. Lower bins retain their
     * short-window magnitudes in the combined result.
     * Each computed final row is emitted as soon as its long-window row has been combined.
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @param window periodic analysis window type
     * @param shortWindowScale positive multiplier for the short window length
     * @param longWindowScale long window multiplier, greater than shortWindowScale
     * @param progress single-use progress handle
     * @return the computed spectrogram
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    public static MultiResolutionConstantQSpectrogram compute(double[] samples, double sampleRate, int binsPerSecond,
                                                              double minFrequency, double maxFrequency,
                                                              int binsPerSemitone, int threads,
                                                              Window.Type window,
                                                              double shortWindowScale, double longWindowScale,
                                                              SpectrogramProgress progress) throws IOException {
        return compute(samples, sampleRate, binsPerSecond, minFrequency, maxFrequency, binsPerSemitone, threads,
                window, shortWindowScale, longWindowScale, true, true, progress);
    }

    /**
     * Select output units and report short and final rows in those units.
     *
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @param window periodic analysis window type
     * @param shortWindowScale positive multiplier for the short window length
     * @param longWindowScale long window multiplier, greater than shortWindowScale
     * @param decibels whether magnitudes are expressed in dBFS rather than linear units
     * @param progress single-use progress handle
     * @return the computed spectrogram
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    public static MultiResolutionConstantQSpectrogram compute(double[] samples, double sampleRate, int binsPerSecond,
                                                              double minFrequency, double maxFrequency,
                                                              int binsPerSemitone, int threads,
                                                              Window.Type window,
                                                              double shortWindowScale, double longWindowScale,
                                                              boolean decibels,
                                                              SpectrogramProgress progress) throws IOException {
        if (progress == null)
            throw new IllegalArgumentException("Progress handle must not be null");
        return compute(samples, sampleRate, binsPerSecond, minFrequency, maxFrequency, binsPerSemitone, threads,
                window, shortWindowScale, longWindowScale, decibels, true, progress);
    }

    /**
     * Select output units and adaptive low-frequency pruning, and report computed rows.
     * @param decibels report dBFS values instead of linear magnitudes
     * @param adaptiveLowCut skip long-window bins below the lowest short-window row above average energy
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @param window periodic analysis window type
     * @param shortWindowScale positive multiplier for the short window length
     * @param longWindowScale long window multiplier, greater than shortWindowScale
     * @param progress single-use progress handle
     * @return the computed spectrogram
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    public static MultiResolutionConstantQSpectrogram compute(double[] samples, double sampleRate, int binsPerSecond,
                                                              double minFrequency, double maxFrequency,
                                                              int binsPerSemitone, int threads,
                                                              Window.Type window,
                                                              double shortWindowScale, double longWindowScale,
                                                              boolean decibels, boolean adaptiveLowCut,
                                                              SpectrogramProgress progress) throws IOException {
        if (progress == null)
            throw new IllegalArgumentException("Progress handle must not be null");
        return computeInternal(samples, sampleRate, binsPerSecond,
                minFrequency, maxFrequency, binsPerSemitone,
                threads, window, shortWindowScale, longWindowScale, decibels, adaptiveLowCut, progress);
    }

    /**
     * Computes a half-open range of frames on the original signal's hop grid.
     * Both component analyses use the entire signal as window context, and
     * their times and the combined times remain relative to its beginning.
     * The adaptive low cut and energy ordering use only the selected frames,
     * so the combined result can differ from a slice of a full analysis.
     *
     * @param firstFrame first frame to compute, inclusive
     * @param endFrame last frame to compute, exclusive
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @param window periodic analysis window type
     * @param shortWindowScale positive multiplier for the short window length
     * @param longWindowScale long window multiplier, greater than shortWindowScale
     * @return the computed spectrogram for the selected frame range
     * @throws IllegalArgumentException if the range or analysis parameters are invalid
     * @throws IOException if a worker fails or the caller is interrupted
     */
    public static MultiResolutionConstantQSpectrogram computeFrames(double[] samples, double sampleRate, int binsPerSecond,
                                                                     double minFrequency, double maxFrequency,
                                                                     int binsPerSemitone, int threads, Window.Type window,
                                                                     double shortWindowScale, double longWindowScale,
                                                                     int firstFrame, int endFrame) throws IOException {
        return computeFrames(samples, sampleRate, binsPerSecond, minFrequency, maxFrequency, binsPerSemitone, threads,
                window, shortWindowScale, longWindowScale, true, true, firstFrame, endFrame);
    }

    /**
     * Select output units and adaptive low cut for the selected frame range.
     *
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @param window periodic analysis window type
     * @param shortWindowScale positive multiplier for the short window length
     * @param longWindowScale long window multiplier, greater than shortWindowScale
     * @param decibels whether magnitudes are expressed in dBFS rather than linear units
     * @param adaptiveLowCut whether to skip low-frequency long-window bins based on short-window energy
     * @param firstFrame first frame on the original hop grid, inclusive
     * @param endFrame exclusive end frame on the original hop grid
     * @return the computed spectrogram for the selected frame range
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    public static MultiResolutionConstantQSpectrogram computeFrames(double[] samples, double sampleRate, int binsPerSecond,
                                                                     double minFrequency, double maxFrequency,
                                                                     int binsPerSemitone, int threads, Window.Type window,
                                                                     double shortWindowScale, double longWindowScale,
                                                                     boolean decibels, boolean adaptiveLowCut,
                                                                     int firstFrame, int endFrame) throws IOException {
        if (firstFrame < 0 || endFrame < firstFrame)
            throw new IllegalArgumentException("Invalid constant-Q frame range");
        return computeInternal(samples, sampleRate, binsPerSecond,
                minFrequency, maxFrequency, binsPerSemitone, threads,
                window, shortWindowScale, longWindowScale, decibels, adaptiveLowCut, null, firstFrame, endFrame);
    }

    /**
     * Reports selected short and combined rows in local frame order.
     *
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @param window periodic analysis window type
     * @param shortWindowScale positive multiplier for the short window length
     * @param longWindowScale long window multiplier, greater than shortWindowScale
     * @param decibels whether magnitudes are expressed in dBFS rather than linear units
     * @param adaptiveLowCut whether to skip low-frequency long-window bins based on short-window energy
     * @param firstFrame first frame on the original hop grid, inclusive
     * @param endFrame exclusive end frame on the original hop grid
     * @param progress single-use progress handle
     * @return the computed spectrogram for the selected frame range
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    public static MultiResolutionConstantQSpectrogram computeFrames(double[] samples, double sampleRate, int binsPerSecond,
                                                                     double minFrequency, double maxFrequency,
                                                                     int binsPerSemitone, int threads, Window.Type window,
                                                                     double shortWindowScale, double longWindowScale,
                                                                     boolean decibels, boolean adaptiveLowCut,
                                                                     int firstFrame, int endFrame,
                                                                     SpectrogramProgress progress) throws IOException {
        if (progress == null)
            throw new IllegalArgumentException("Progress handle must not be null");
        if (firstFrame < 0 || endFrame < firstFrame)
            throw new IllegalArgumentException("Invalid constant-Q frame range");
        return computeInternal(samples, sampleRate, binsPerSecond,
                minFrequency, maxFrequency, binsPerSemitone, threads,
                window, shortWindowScale, longWindowScale, decibels, adaptiveLowCut, progress, firstFrame, endFrame);
    }

    /**
     * Computes and combines the short- and long-window analyses.
     *
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @param window periodic analysis window type
     * @param shortWindowScale positive multiplier for the short window length
     * @param longWindowScale long window multiplier, greater than shortWindowScale
     * @param decibels whether magnitudes are expressed in dBFS rather than linear units
     * @param adaptiveLowCut whether to skip low-frequency long-window bins based on short-window energy
     * @param progress single-use progress handle
     * @return the combined spectrogram and its component analyses
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    private static MultiResolutionConstantQSpectrogram computeInternal(double[] samples, double sampleRate, int binsPerSecond,
                                                              double minFrequency, double maxFrequency,
                                                              int binsPerSemitone, int threads,
                                                              Window.Type window,
                                                              double shortWindowScale, double longWindowScale,
                                                              boolean decibels, boolean adaptiveLowCut,
                                                              SpectrogramProgress progress) throws IOException {
        return computeInternal(samples, sampleRate, binsPerSecond, minFrequency, maxFrequency, binsPerSemitone, threads,
                window, shortWindowScale, longWindowScale, decibels, adaptiveLowCut, progress, 0, -1);
    }

    /**
     * Computes and combines the short- and long-window analyses.
     *
     * @param samples normalized mono samples in [-1, 1]
     * @param sampleRate sample rate in samples per second
     * @param binsPerSecond number of time frames per second
     * @param minFrequency lowest center frequency in Hz
     * @param maxFrequency highest permitted center frequency in Hz, at most Nyquist
     * @param binsPerSemitone number of logarithmic bins per semitone
     * @param threads maximum number of worker threads
     * @param window periodic analysis window type
     * @param shortWindowScale positive multiplier for the short window length
     * @param longWindowScale long window multiplier, greater than shortWindowScale
     * @param decibels whether magnitudes are expressed in dBFS rather than linear units
     * @param adaptiveLowCut whether to skip low-frequency long-window bins based on short-window energy
     * @param progress single-use progress handle
     * @param firstFrame first frame on the original hop grid, inclusive
     * @param endFrame exclusive end frame on the original hop grid; -1 selects the full remaining range where supported
     * @return the combined spectrogram and its component analyses
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    private static MultiResolutionConstantQSpectrogram computeInternal(double[] samples, double sampleRate, int binsPerSecond,
                                                              double minFrequency, double maxFrequency,
                                                              int binsPerSemitone, int threads, Window.Type window,
                                                              double shortWindowScale, double longWindowScale,
                                                              boolean decibels, boolean adaptiveLowCut,
                                                              SpectrogramProgress progress, int firstFrame, int endFrame) throws IOException {
        if (!Double.isFinite(shortWindowScale) || !Double.isFinite(longWindowScale)
                || shortWindowScale <= 0.0 || longWindowScale <= shortWindowScale)
            throw new IllegalArgumentException("Window scales must be finite, positive, and ordered short < long");
        if (samples == null)
            throw new IllegalArgumentException("Audio samples must not be null");
        // Snapshot once so both analyses see the same signal even if the caller changes it.
        double[] input = samples.clone();
        // Identical frequency bins and frame centers make the two magnitudes directly comparable.
        ConstantQSpectrogram shortResult = ConstantQSpectrogram.computeRange(input, sampleRate, binsPerSecond, minFrequency,
                maxFrequency, binsPerSemitone, threads, window, shortWindowScale, null,
                progress == null ? null : new ConstantQSpectrogram.BinObserver() {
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
                        progress.complete(SpectrogramProgress.Stage.SHORT, bin, row);
                    }
                }, decibels, firstFrame, endFrame);
        int bins = shortResult.getBinCount();
        int frames = shortResult.getFrameCount();
        double[] frequencies = new double[bins];
        float[][] magnitudes = new float[bins][frames];
        int[] binOrder = orderByShortWindowEnergy(shortResult, adaptiveLowCut);
        int firstLongBin = bins;
        for (int bin : binOrder)
            firstLongBin = Math.min(firstLongBin, bin);
        if (progress != null)
            progress.addTotalBins(frames == 0 ? 0 : binOrder.length);
        ConstantQSpectrogram longResult = ConstantQSpectrogram.computeRange(input, sampleRate, binsPerSecond, minFrequency,
                maxFrequency, binsPerSemitone, threads, window, longWindowScale,
                binOrder,
                progress == null ? null : new ConstantQSpectrogram.BinObserver() {
                    /**
                     * Starts progress reporting for an analysis.
                     *
                     * @param ignoredBins number of frequency bins, unused by this callback
                     * @param ignoredFrames number of time frames, unused by this callback
                     */
                    public void start(int ignoredBins, int ignoredFrames) {
                    }

                    /**
                     * Reports a completed frequency row.
                     *
                     * @param bin zero-based frequency bin index
                     * @param row magnitudes in frame order
                     * @throws IOException if analysis or progress reporting fails or is interrupted
                     */
                    public void complete(int bin, float[] row) throws IOException {
                        combineRow(shortResult, bin, row, magnitudes[bin]);
                        progress.complete(SpectrogramProgress.Stage.FINAL, bin, magnitudes[bin]);
                    }
                }, decibels, firstFrame, endFrame);
        for (int bin = 0; bin < bins; ++bin) {
            if (Thread.currentThread().isInterrupted())
                throw new IOException("Multiresolution constant-Q analysis interrupted");
            frequencies[bin] = shortResult.getFrequency(bin);
            if (progress == null) {
                for (int frame = 0; frame < frames; ++frame) {
                    if ((frame & INTERRUPT_CHECK_MASK) == 0 && Thread.currentThread().isInterrupted())
                        throw new IOException("Multiresolution constant-Q analysis interrupted");
                    // Keep the smaller magnitude; real events may also be suppressed.
                    magnitudes[bin][frame] = bin < firstLongBin ? shortResult.getMagnitude(frame, bin)
                            : Math.min(shortResult.getMagnitude(frame, bin),
                                    longResult.getMagnitude(frame, bin - firstLongBin));
                }
            } else if (bin < firstLongBin) {
                for (int frame = 0; frame < frames; ++frame) {
                    if ((frame & INTERRUPT_CHECK_MASK) == 0 && Thread.currentThread().isInterrupted())
                        throw new IOException("Multiresolution constant-Q analysis interrupted");
                    magnitudes[bin][frame] = shortResult.getMagnitude(frame, bin);
                }
            }
        }
        return new MultiResolutionConstantQSpectrogram(sampleRate, binsPerSecond, firstFrame, frequencies, magnitudes,
                shortResult, longResult);
    }

    /**
     * Ranks eligible frequency bins by descending short-window energy.
     *
     * @param spectrogram short-window spectrogram used to rank bins
     * @param adaptiveLowCut whether to skip low-frequency long-window bins based on short-window energy
     * @return eligible bin indices ordered by descending energy
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    private static int[] orderByShortWindowEnergy(ConstantQSpectrogram spectrogram, boolean adaptiveLowCut)
            throws IOException {
        int bins = spectrogram.getBinCount();
        double[] energy = new double[bins];
        Integer[] order = new Integer[bins];
        double totalEnergy = 0.0;
        for (int bin = 0; bin < bins; ++bin) {
            order[bin] = bin;
            for (int frame = 0; frame < spectrogram.getFrameCount(); ++frame) {
                if ((frame & INTERRUPT_CHECK_MASK) == 0 && Thread.currentThread().isInterrupted())
                    throw new IOException("Multiresolution constant-Q analysis interrupted");
                double magnitude = spectrogram.getMagnitude(frame, bin);
                if (spectrogram.isDecibels())
                    magnitude = Math.pow(10.0, magnitude / 20.0);
                energy[bin] += magnitude * magnitude;
            }
            totalEnergy += energy[bin];
        }
        int firstBin = bins;
        if (adaptiveLowCut && bins > 0) {
            double averageEnergy = totalEnergy / bins;
            for (int bin = 0; bin < bins; ++bin)
                if (energy[bin] > averageEnergy) {
                    firstBin = bin;
                    break;
                }
        } else if (!adaptiveLowCut) {
            firstBin = 0;
        }
        final int lowestIncludedBin = firstBin;
        Arrays.sort(order, (left, right) -> {
            int byEnergy = Double.compare(energy[right], energy[left]);
            return byEnergy != 0 ? byEnergy : Integer.compare(left, right);
        });
        int includedBins = bins - firstBin;
        int[] binOrder = new int[includedBins];
        int position = 0;
        for (int bin : order)
            if (bin >= lowestIncludedBin)
                binOrder[position++] = bin;
        return binOrder;
    }

    /**
     * Combines the short- and long-window magnitudes for one bin.
     *
     * @param shortResult short-window analysis
     * @param bin zero-based frequency bin index
     * @param longRow long-window magnitudes for the bin
     * @param output destination array for the calculated magnitudes
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    private static void combineRow(ConstantQSpectrogram shortResult, int bin, float[] longRow, float[] output) throws IOException {
        for (int frame = 0; frame < output.length; ++frame) {
            if ((frame & INTERRUPT_CHECK_MASK) == 0 && Thread.currentThread().isInterrupted())
                throw new IOException("Multiresolution constant-Q analysis interrupted");
            output[frame] = Math.min(shortResult.getMagnitude(frame, bin), longRow[frame]);
        }
    }

    /**
     * Returns the magnitude analysis with the shorter windows.
     *
     * @return the short-window analysis
     */
    public ConstantQSpectrogram getShortSpectrogram() {
        return shortSpectrogram;
    }

    /**
     * Returns the longer-window analysis, which may contain only a high-frequency
     * suffix of the common grid when adaptive low cut is enabled.
     * @return the long-window analysis
     */
    public ConstantQSpectrogram getLongSpectrogram() {
        return longSpectrogram;
    }

}

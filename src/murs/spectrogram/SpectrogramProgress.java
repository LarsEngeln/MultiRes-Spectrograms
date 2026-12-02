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
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Single-use, thread-safe progress handle for a CQT computation.
 * The total is zero until analysis parameters have been validated.
 * @author Lars Engeln
 */
public final class SpectrogramProgress {
    public enum Stage { CQT, SHORT, FINAL }

    /**
     * Called with a zero-based frequency bin and a private copy of its time row.
     * Calls are serialized but may run on worker threads and in any bin order.
     * Marshal UI updates to the UI thread; do not block waiting for the calculation.
     * Throwing a runtime exception aborts the calculation with an IOException.
     */
    @FunctionalInterface
    public interface RowListener {
        /**
         * Receives a completed frequency row.
         *
         * @param stage analysis stage
         * @param bin zero-based frequency bin index
         * @param magnitudes a private copy of the magnitude row in frame order
         */
        void onRow(Stage stage, int bin, float[] magnitudes);
    }

    private final RowListener listener;
    private volatile int totalBins;
    private final AtomicInteger processedBins = new AtomicInteger();
    private boolean started;
    private IOException listenerFailure;

    /**
     * Creates a single-use progress handle.
     */
    public SpectrogramProgress() {
        this(null);
    }

    /**
     * Creates a single-use progress handle.
     *
     * @param listener optional listener for completed frequency rows
     */
    public SpectrogramProgress(RowListener listener) {
        this.listener = listener;
    }

    /**
     * Returns the number of frequency rows to calculate; adaptive analyses may extend this after the short pass.
     *
     * @return the number of frequency rows to calculate
     */
    public int getTotalBins() {
        return totalBins;
    }

    /**
     * Returns the number of rows calculated and successfully delivered so far.
     *
     * @return the number of successfully processed frequency rows
     */
    public int getProcessedBins() {
        return processedBins.get();
    }

    /**
     * Starts progress reporting for an analysis.
     *
     * @param bins number of frequency bins
     */
    public  synchronized void start(int bins) {
        if (started)
            throw new IllegalStateException("A progress handle may only be used for one computation");
        started = true;
        totalBins = bins;
    }

    /**
     * Adds bins to the progress total.
     *
     * @param bins number of frequency bins
     */
    public synchronized void addTotalBins(int bins) {
        if (!started || bins < 0)
            throw new IllegalStateException("Progress total can only be extended after computation starts");
        totalBins += bins;
    }

    /**
     * Reports a completed frequency row.
     *
     * @param stage analysis stage, or null to suppress listener notification
     * @param bin zero-based frequency bin index
     * @param row magnitudes in frame order
     * @throws IOException if analysis or progress reporting fails or is interrupted
     */
    public synchronized void complete(Stage stage, int bin, float[] row) throws IOException {
        if (listenerFailure != null)
            throw listenerFailure;
        if (Thread.currentThread().isInterrupted())
            throw new IOException("Spectrogram progress interrupted");
        if (listener != null && stage != null) {
            try {
                listener.onRow(stage, bin, row.clone());
            } catch (RuntimeException e) {
                listenerFailure = new IOException("Spectrogram row listener failed", e);
                throw listenerFailure;
            }
        }
        processedBins.incrementAndGet();
    }
}

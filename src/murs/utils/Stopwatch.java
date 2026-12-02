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

package murs.utils;

/**
 * Measures elapsed wall-clock time and optionally reports durations to standard output.
 * @author Lars Engeln
 */
public class Stopwatch {
    private long startTime;
    private long lastMarkTime;
    private int reportingThreshold = 0;

    /**
     * Creates and starts a stopwatch with the default reporting threshold of zero milliseconds.
     */
    public Stopwatch() {
        reset();
    }

    /**
     * Creates and starts a stopwatch, printing the supplied message.
     *
     * @param msg message printed when the stopwatch starts
     */
    public Stopwatch(String msg) {
        reset(msg);
    }

    /**
     * Creates and starts a stopwatch with a reporting threshold.
     *
     * @param msg message printed when the stopwatch starts
     * @param reportingThreshold duration in milliseconds below which marks are not reported
     */
    public Stopwatch(String msg, int reportingThreshold) {
        setReportingThreshold(reportingThreshold);
        reset(msg);
    }

    /**
     * Sets the minimum elapsed duration required for a mark to be printed.
     *
     * @param reportingThreshold duration in milliseconds; a mark is printed only when its
     *                           elapsed time is greater than this value
     */
    public void setReportingThreshold(int reportingThreshold) {
        this.reportingThreshold = reportingThreshold;
    }

    /**
     * Restarts the stopwatch and prints the default start message.
     */
    public void reset() {
        reset("");
    }

    /**
     * Restarts the stopwatch and prints a start message.
     *
     * @param msg message to print; an empty message prints the default start message
     */
    public void reset(String msg) {
        if(!msg.isEmpty())
            System.out.println("Stopwatch started: " + msg);
        else
            System.out.println("Stopwatch started.");
        startTime = System.currentTimeMillis();
        lastMarkTime = startTime;
    }

    /**
     * Reports and returns the time since the previous mark, without a message prefix.
     *
     * @return elapsed milliseconds since the previous mark
     */
    public long mark() {
        return mark("");
    }

    /**
     * Reports and returns the time since the previous mark, then starts the next interval.
     *
     * @param msg message prefix for the report
     * @return elapsed milliseconds since the previous mark
     */
    public long mark(String msg) {
        long elapsedTime = elapsedMillis();
        if(elapsedTime > reportingThreshold)
            System.out.println(msg + " - Time consumed: " + elapsedTime + " milliseconds");
        lastMarkTime = System.currentTimeMillis();
        return elapsedTime;
    }

    /**
     * Marks an interval without a message prefix.
     *
     * @return elapsed milliseconds since the previous mark
     */
    public long markTotal() {
        return mark("");
    }

    /**
     * Reports and returns the total time since the stopwatch was started or reset.
     *
     * @param msg message prefix for the report
     * @return total elapsed milliseconds
     */
    public long markTotal(String msg) {
        long elapsedTime = elapsedTotalMillis();
        if(elapsedTime > reportingThreshold)
            System.out.println(msg + " - Total time consumed: " + elapsedTime + " milliseconds");
        return elapsedTime;
    }

    /**
     * Returns the time elapsed since the previous mark.
     *
     * @return elapsed milliseconds since the previous mark
     */
    public long elapsedMillis() {
        return (System.currentTimeMillis() - lastMarkTime);
    }

    /**
     * Returns the time elapsed since the stopwatch was started or most recently reset.
     *
     * @return total elapsed milliseconds
     */
    public long elapsedTotalMillis() {
        return (System.currentTimeMillis() - startTime);
    }
}

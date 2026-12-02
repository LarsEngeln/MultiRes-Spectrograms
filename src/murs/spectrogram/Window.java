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

import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentMap;

/**
 * Periodic analysis window with lazily cached values indexed from zero.
 * Instances are shared by type and size and are safe for concurrent use.
 * Cached instances and requested values are retained for the process lifetime.
 * @author Lars Engeln
 */
public final class Window {
    public enum Type {

        HANN(0.5) {
            /**
             * Calculates the Hann window value at the given phase.
             *
             * @param phase window phase in radians
             * @return the window value at the phase
             */
            @Override
            double value(double phase) {
                return 0.5 - 0.5 * Math.cos(phase);
            }
        },

        BLACKMAN_HARRIS(0.35875) {
            /**
             * Calculates the Blackman-Harris window value at the given phase.
             *
             * @param phase window phase in radians
             * @return the window value at the phase
             */
            @Override
            double value(double phase) {
                // Four-term periodic Blackman-Harris: lower sidelobes, wider main lobe.
                return 0.35875 - 0.48829 * Math.cos(phase)
                        + 0.14128 * Math.cos(2.0 * phase) - 0.01168 * Math.cos(3.0 * phase);
            }
        };

        private final double coherentGain;

        /**
         * Initializes a window type with its nominal coherent gain.
         *
         * @param coherentGain nominal mean value of the periodic window
         */
        Type(double coherentGain) {
            this.coherentGain = coherentGain;
        }

        /**
         * Calculates the window value at the given phase.
         *
         * @param phase window phase in radians
         * @return the window value at the phase
         */
        abstract double value(double phase);
    }

    private static final ConcurrentMap<Type, ConcurrentMap<Integer, Window>> WINDOWS = new ConcurrentHashMap<>();

    private final Type type;
    private final int size;
    private final ConcurrentMap<Integer, Double> values = new ConcurrentHashMap<>();

    /**
     * Initializes a window with the specified type and length.
     *
     * @param type periodic window type
     * @param size window length in samples
     */
    private Window(Type type, int size) {
        this.type = type;
        this.size = size;
    }

    /**
     * Returns the shared window for this type and positive size without computing any values.
     *
     * @param type periodic window type
     * @param size window length in samples
     * @return the shared window for the requested type and size
     */
    public static Window getInstance(Type type, int size) {
        if (type == null || size <= 0)
            throw new IllegalArgumentException("Window type must not be null and size must be positive");
        return WINDOWS.computeIfAbsent(type, key -> new ConcurrentHashMap<>())
                .computeIfAbsent(size, key -> new Window(type, key));
    }

    /**
     * Computes a missing value once; valid indices are in [0, size).
     *
     * @param index zero-based window sample index
     * @return the window value at the requested index
     */
    public double getValue(int index) {
        if (index < 0 || index >= size)
            throw new IndexOutOfBoundsException("Window index out of range: " + index);
        return values.computeIfAbsent(index, key -> type.value(2.0 * Math.PI * key / size));
    }

    /**
     * Returns the window type.
     *
     * @return the window type
     */
    public Type getType() {
        return type;
    }

    /**
     * Returns the window length.
     *
     * @return the window length in samples
     */
    public int getSize() {
        return size;
    }

    /**
     * Returns the nominal coherent gain of the periodic window.
     *
     * @return the nominal coherent gain
     */
    public double getCoherentGain() {
        return type.coherentGain;
    }
}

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

import java.awt.Color;
import java.util.Map;
import java.util.NavigableMap;
import java.util.TreeMap;

/**
 * A piecewise linear RGB color gradient with stops in the range [0, 1].
 * @author Lars Engeln
 */
public class ColorGradient {

    private final NavigableMap<Float, Color> colors = new TreeMap<>();

    /**
     * Creates a gradient with black at both endpoints.
     */
    public ColorGradient() {
        Color black = new Color(0.0f, 0.0f, 0.0f);
        add(black, 0.0f);
        add(black, 1.0f);
    }

    /**
     * Creates a gradient with opaque black endpoints.
     *
     * @return a new gradient with black endpoints
     */
    public static ColorGradient create() {
        return new ColorGradient();
    }

    /**
     * Creates a PAINTER gradient.
     *
     * @return a new Painter gradient
     */
    public static ColorGradient createPainter() {
        ColorGradient gradient = new ColorGradient();
        gradient.add(new Color(0.0f, 0.0f, 0.0f), 0.0f);
        gradient.add(new Color(0.0f, 0.82f, 0.88f), 0.33f);
        gradient.add(new Color(1.0f, 0.0f, 0.26f), 0.66f);
        gradient.add(new Color(1.0f, 1.0f, 1.0f), 1.0f);
        return gradient;
    }

    /**
     * Creates an INFERNO gradient with eleven evenly spaced stops.
     * @return an INFERNO gradient
     */
    public static ColorGradient createInferno() {
        ColorGradient gradient = new ColorGradient();
        gradient.add(new Color(0.001462f, 0.000466f, 0.013866f), 0.0f);
        gradient.add(new Color(0.087411f, 0.044556f, 0.224813f), 0.1f);
        gradient.add(new Color(0.258234f, 0.038571f, 0.406485f), 0.2f);
        gradient.add(new Color(0.416331f, 0.090203f, 0.432943f), 0.3f);
        gradient.add(new Color(0.578304f, 0.148039f, 0.404411f), 0.4f);
        gradient.add(new Color(0.735683f, 0.215906f, 0.330245f), 0.5f);
        gradient.add(new Color(0.865006f, 0.316822f, 0.226055f), 0.6f);
        gradient.add(new Color(0.954506f, 0.468744f, 0.099874f), 0.7f);
        gradient.add(new Color(0.987622f, 0.645320f, 0.039886f), 0.8f);
        gradient.add(new Color(0.964394f, 0.843848f, 0.273391f), 0.9f);
        gradient.add(new Color(0.988362f, 0.998364f, 0.644924f), 1.0f);
        return gradient;
    }

    /**
     * Creates a VIRIDIS gradient with eleven evenly spaced stops.
     * @return a VIRIDIS gradient
     */
    public static ColorGradient createViridis() {
        ColorGradient gradient = new ColorGradient();
        gradient.add(new Color(0.267004f, 0.004874f, 0.329415f), 0.0f);
        gradient.add(new Color(0.282623f, 0.140926f, 0.457517f), 0.1f);
        gradient.add(new Color(0.253935f, 0.265254f, 0.529983f), 0.2f);
        gradient.add(new Color(0.206756f, 0.371758f, 0.553117f), 0.3f);
        gradient.add(new Color(0.163625f, 0.471133f, 0.558148f), 0.4f);
        gradient.add(new Color(0.127568f, 0.566949f, 0.550556f), 0.5f);
        gradient.add(new Color(0.134692f, 0.658636f, 0.517649f), 0.6f);
        gradient.add(new Color(0.266941f, 0.748751f, 0.440573f), 0.7f);
        gradient.add(new Color(0.477504f, 0.821444f, 0.318195f), 0.8f);
        gradient.add(new Color(0.741388f, 0.873449f, 0.149561f), 0.9f);
        gradient.add(new Color(0.993248f, 0.906157f, 0.143936f), 1.0f);
        return gradient;
    }

    /**
     * Adds or replaces a color stop.
     * @param color the stop color
     * @param position finite stop position in [0, 1]
     */
    public void add(Color color, float position) {
        if (color == null || !Float.isFinite(position) || position < 0.0f || position > 1.0f)
            throw new IllegalArgumentException("A color and a finite position in [0, 1] are required");
        colors.put(position == 0.0f ? 0.0f : position, color);
    }

    /**
     * Returns the linearly interpolated RGB color. Positions outside [0, 1]
     * are clamped to the endpoints.
     * @param position position in the gradient
     * @return interpolated color
     */
    public Color at(float position) {
        if (Float.isNaN(position) || position <= 0.0f)
            return colors.get(0.0f);
        if (position >= 1.0f)
            return colors.get(1.0f);

        Map.Entry<Float, Color> lower = colors.floorEntry(position);
        if (lower.getKey() == position)
            return lower.getValue();
        Map.Entry<Float, Color> upper = colors.higherEntry(position);
        float fraction = (position - lower.getKey()) / (upper.getKey() - lower.getKey());
        float[] from = lower.getValue().getRGBComponents(null);
        float[] to = upper.getValue().getRGBComponents(null);
        return new Color(
                from[0] + (to[0] - from[0]) * fraction,
                from[1] + (to[1] - from[1]) * fraction,
                from[2] + (to[2] - from[2]) * fraction);
    }

    /**
     * Returns the color at the given position.
     *
     * @param position position in the gradient
     * @return the interpolated color at the position
     */
    public Color getColor(float position) {
        return at(position);
    }
}

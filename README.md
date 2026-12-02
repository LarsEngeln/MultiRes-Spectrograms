# MuRS
Multi-Resolution Spectrograms

MuRS (pronounced like "mars") is a Java library for analyzing and visualizing audio on a logarithmic frequency grid. It combines constant-Q analyses with different window lengths to bring time and frequency detail together in one spectrogram.

<br>

## 🔴 What MuRS is

Time and frequency resolution are a trade-off: short windows localize events in time, while long windows provide greater frequency selectivity. MuRS computes both on the same grid and combines their magnitudes using the pointwise minimum. An adaptive low cut can skip the long-window analysis at low frequencies.

The result is a conservative visualization, not an invertible transform. The individual short- and long-window analyses are also available.

MuRS additionally provides standalone constant-Q and Morlet wavelet spectrograms, frame-range analysis, progress callbacks, and image rendering with color gradients.

<br>

## 🛠️ Setup – How to compile

You need a JDK 8 or newer. The source uses the Java standard library and does not require external dependencies.

From the project root, using PowerShell:

```powershell
New-Item -ItemType Directory -Force out\classes | Out-Null
$sources = Get-ChildItem src -Recurse -Filter *.java | ForEach-Object { $_.FullName }
javac -d out\classes $sources
java -cp out\classes murs.MuRS
```

The command-line entry point currently prints the version. To analyze audio, use the library API.

<br>

## 🎵 Usage

Provide normalized mono samples as a `double[]` with values in `[-1, 1]`. This example generates a tone, computes a multi-resolution constant-Q spectrogram, and saves an image:

```java
import java.io.File;
import javax.imageio.ImageIO;

import murs.MultiResolutionConstantQSpectrogram;
import murs.spectrogram.Window;
import murs.utils.ColorGradient;

public class Example {
    public static void main(String[] args) throws Exception {
        int sampleRate = 8000;
        double[] samples = new double[sampleRate];
        for (int i = 0; i < samples.length; i++) {
            samples[i] = 0.7 * Math.sin(2.0 * Math.PI * 440.0 * i / sampleRate);
        }

        MultiResolutionConstantQSpectrogram spectrogram =
                MultiResolutionConstantQSpectrogram.compute(
                        samples, sampleRate, 200, // samples, sample rate, bins per second
                        220.0, 2000.0, 1,         // frequency range [min, max], bins per semitone
                        7, Window.Type.HANN,      // worker threads, window
                        0.25, 1.0);                // short and long window scales

        ImageIO.write(spectrogram.toImage(true, ColorGradient.createInferno()),
                "png", new File("spectrogram.png"));
    }
}
```

The time-grid argument is `binsPerSecond`; the integer hop size is derived as
`(int) (sampleRate / binsPerSecond)`, truncating fractional sample intervals.

After compiling MuRS as above, save the example as `Example.java` and run:

```powershell
javac -cp out\classes -d out\classes Example.java
java -cp out\classes Example
```

The default multi-resolution output is in dBFS with adaptive low cut enabled. Overloads allow selecting linear magnitudes, disabling the adaptive low cut, limiting the frame range, or reporting progress. `toImage()` normalizes the image and uses Inferno; other palettes can be passed explicitly. See the Javadoc in [`src`](src) for parameter details and other overloads.

<br>

## ✒️ Contributing

Bug reports, suggestions, and contributions are welcome. Please open an issue or pull request to discuss changes.

<br>

## 📜 License

MuRS is licensed under the MIT License. See [LICENSE](LICENSE).

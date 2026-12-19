# Ocean · Bali Shore

[中文主页](../README.md) · [Experiments and commands](Experiments.md) · [Credits](Credits.md)

A native macOS ocean renderer built around a question from a few seconds of footage in Bali. When a wave has already hit the cliff, why do we still see three different motions? White foam pulls out to sea, air trapped under the surface lingers, and thin streams run down the rock.

![A wave breaking inside the cove, rendered with Metal](Inlet.webp)

| Reference photograph · IMG_4632 | Metal render · camera 1 |
| --- | --- |
| ![Reference inlet](Bali-4632.jpg) | ![Simulated inlet](Inlet.jpg) |

The inlet is procedural. Each layer carries its own history. The ocean uses a directional wind spectrum and three inverse FFTs. A shallow-water solver runs at 120 steps per simulated second on a 96 m square grid. Foam and entrained air move at different rates. The runoff follows a directed graph built on the actual cliff triangles.

## Build

Use an Apple silicon Mac with Metal 4 and ray tracing from render shaders, macOS 26 or later, and Xcode with the Metal Toolchain installed. Tested on an Apple M5 with 24 GB unified memory.

```bash
git clone https://github.com/LifeSugar/Ocean-Metal.git
cd Ocean-Metal
./build.command
open .build/Ocean.app
```

You can also run the Ocean scheme in [Xcode](../Ocean.xcodeproj). Textures, terrain and Core ML weights are included. No network connection or Python installation is needed at runtime.

## Explore

- Press **1** for the original composition. Click the water, then press **X** to compare with the foam field. Drag the divider and press **V** to cycle through diagnostics.
- Press **8** to watch the water fall back off the rock. Press **Space** to pause and **→** to step forward by 1/60 s.
- Press **9**, **I**, then **T** to watch the depth at a fixed ledge as the tide rises.
- **C** starts a camera tour. **M** turns on synthesized stereo surf. **B** cycles sea states. **L** changes the sun. **P** opens the settings and **G** shows GPU timings. Press **R** to reset.

![Water depth measured over the same ledge at two tides](Tide.jpg)

At a fixed ledge 0.59 m above the reference datum, water depth exceeded 1 cm in **0 of 300** low-tide samples and **297 of 300** high-tide samples. Both runs used the same incoming waves. [Raw samples](Tides.csv)

![Current and predicted impacts in cyan and orange](Forecast.png)

The Core ML network predicts impacts 20 simulation steps ahead, about 167 ms. It only influences spray emission. The network was trained on generated flow fields. Device placement is controlled by Core ML.

The tide is accelerated for the demonstration. Overturning lips, spray, mist and films are visual approximations to complement the depth-averaged flow. This project is intended for graphics research and visual exploration.

![Last light over the headland](Sunset.jpg)

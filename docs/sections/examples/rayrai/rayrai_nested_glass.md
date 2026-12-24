# Nested Glass

Compare the stripes behind the water-filled glass on the left with those behind
the empty cup. The bubble bends light at a water–air boundary. In front, the
pink and blue spheres overlap, so a path can enter one solid before leaving the other.

![Path-traced water, air bubble, overlapping tinted spheres and an amber torus](../../../../rsc/docs/image/rayrai_nested_glass_showcase.png)

## Try it in the browser

Select **Run on web**. Drag to look around, then hold the camera still.
The path count increases as the image clears. Toggle **Path tracing** to compare
the same view with raster rendering. The browser traces one path per pixel
per frame by default. Increasing **Paths per frame** trades responsiveness for
more samples at each update.

The water overlaps the cup wall slightly. The glass has dielectric priority 20
and the water has priority 10, so the tracer uses glass in the overlap. The air
bubble has priority 30. Reduce **Bounces** to see which parts of the image
need several crossings before the path reaches a light.

## Run on desktop

Use a Vulkan-enabled SDK and a GPU with Vulkan ray queries. From a configured
`raisim2Lib` checkout, build and run the example.

```bash
cmake --build build-examples --target rayrai_nested_glass -j12
./build-examples/examples/rayrai_nested_glass
```

On Windows, build with `--config Release` and run `build-examples\bin\rayrai_nested_glass.exe`.

Pass `--raster` to start with tracing off.

See [Lighting](../../rayrai/Lighting.md#vulkan-path-tracing) for the render settings and [Capture](../../rayrai/Capture.md#capturing-an-example) for saving a frame.

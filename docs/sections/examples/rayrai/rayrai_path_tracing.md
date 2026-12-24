# Path Tracing

Look for the softboxes reflected in the brass ring. They sit outside the camera view,
but paths that bounce off the ring can reach them. Lower **Panel brightness** and
watch the reflections and the light on the pedestals change together.

![Brass ring, blue glass and porcelain on three studio pedestals](../../../../rsc/docs/image/rayrai_path_tracing.png)

## Try it in the browser

Select **Run on web**. Drag to look around, then hold the camera still.
The path count increases as the image clears. Toggle **Path tracing** to compare
the same view with raster rendering. The browser traces one path per pixel
per frame by default. Increasing **Paths per frame** trades responsiveness for
more samples at each update.

On desktop, increase **Aperture radius** to reveal the focus control.
Try **Brushed brass, iridescence and lacquer** to compare three different
finishes under the same lights. Launch with `--projector` to start with fog
and a patterned spotlight.

![Patterned spotlight shining through fog](../../../../rsc/docs/image/rayrai_path_tracing_studio_fog.png)

## Run on desktop

Use a Vulkan-enabled SDK and a GPU with Vulkan ray queries. From a configured
`raisim2Lib` checkout, build and run the example.

```bash
cmake --build build-examples --target rayrai_path_tracing -j12
./build-examples/examples/rayrai_path_tracing
```

On Windows, build with `--config Release` and run `build-examples\bin\rayrai_path_tracing.exe`.

Pass `--raster` to start with tracing off or `--benchmark` to measure both renderers.

See [Lighting](../../rayrai/Lighting.md#vulkan-path-tracing) for the render settings and [Capture](../../rayrai/Capture.md#capturing-an-example) for saving a frame.

# Flat White

Follow the window reflection from the saucer to the gold spoon. The amber tumbler
looks darker at its base because the light travels farther through the glass.
The example generates the meshes and textures, including the wood grain and latte art, at startup.

![Flat white with leaf-shaped latte art beside a gold spoon and an amber tumbler](../../../../rsc/docs/image/rayrai_flat_white.png)

## Try it in the browser

Select **Run on web**. Drag to look around, then hold the camera still.
The path count increases as the image clears. Toggle **Path tracing** to compare
the same view with raster rendering. The browser traces one path per pixel
per frame by default. Increasing **Paths per frame** trades responsiveness for
more samples at each update.

Click the cup to orbit it. Watch how the window reflection moves across the glaze
while the speckles stay in place. Lower **Bounces** to see how much light
reaches the table after passing through the tumbler.

## Run on desktop

Use a Vulkan-enabled SDK and a GPU with Vulkan ray queries. From a configured
`raisim2Lib` checkout, build and run the example.

```bash
cmake --build build-examples --target rayrai_flat_white -j12
./build-examples/examples/rayrai_flat_white
```

On Windows, build with `--config Release` and run `build-examples\bin\rayrai_flat_white.exe`.

Pass `--raster` to start with tracing off or `--benchmark` to measure both renderers.

See [Lighting](../../rayrai/Lighting.md#vulkan-path-tracing) for the render settings and [Capture](../../rayrai/Capture.md#capturing-an-example) for saving a frame.

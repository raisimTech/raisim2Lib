# Watch Close-Up

Follow the red seconds hand across the teal dial. Pause to inspect the small counters, the engraved scale on the bezel and the reflections on the crown.

![Watch Close-Up in the enhanced lighting mode](../../../../rsc/docs/image/rayrai_watch_macro.png)

## Run

From a configured `raisim2Lib` checkout, build and run the example.

```bash
cmake --build build-examples --target rayrai_watch_macro -j12
./build-examples/examples/rayrai_watch_macro
```

On Windows, build with `--config Release` and run `build-examples\bin\rayrai_watch_macro.exe`.

## Compare the same shot

1. Press **P** to pause the animation.
2. Press **B** to switch between a neutral Balanced setup and the scene's custom Ultra settings.
3. Press **C** to explore with the camera. Press it again to return to the guided shot.

Start with `--still` for the opening frame or `--still --baseline` for the same frame in neutral lighting.

The case and four hands are separate meshes. The hands pivot about their own origins and the camera stays focused on the dial.

The scene source is `examples/src/rayrai/materials/rayrai_watch_macro.cpp`. The shared controls and lighting setup are in `examples/include/rayrai_quality_scene.hpp`.

## Model credits

- [Casio Edifice watch](https://sketchfab.com/3d-models/casio-edifice-watch-996400a75cf14ba59b338a8f1d63c7ab) by [gorzi](https://sketchfab.com/gorzi90)

The Sketchfab models are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The adapted model has new finishes and separate animated hands. The branding, display stand and crystal were removed. See [Asset Credits](../../AssetCredits.md#rayrai-lighting-examples) and the notices in `rsc/rayrai/showcase/ATTRIBUTION.md`.

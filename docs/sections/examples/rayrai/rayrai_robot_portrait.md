# Robot Studio Portrait

Follow the highlights across the yellow shell, rubber paws and exposed joints of a 173,656-triangle robot dog. The camera orbits the static mesh on a studio turntable.

![Robot Studio Portrait in the enhanced lighting mode](../../../../rsc/docs/image/rayrai_robot_portrait.png)

## Run

From a configured `raisim2Lib` checkout, build and run the example.

```bash
cmake --build build-examples --target rayrai_robot_portrait -j12
./build-examples/examples/rayrai_robot_portrait
```

On Windows, build with `--config Release` and run `build-examples\bin\rayrai_robot_portrait.exe`.

## Compare the same shot

1. Press **P** to pause the animation.
2. Press **B** to switch between a neutral Balanced setup and the scene's custom Ultra settings.
3. Press **C** to explore with the camera. Press it again to return to the guided shot.

Start with `--still` for the opening frame or `--still --baseline` for the same frame in neutral lighting.

Pass `--anymal` to use the original ANYmal C URDF instead. The front left foot frame sets its height on the pedestal. Both subjects use the same lighting controls.

The scene source is `examples/src/rayrai/robots/rayrai_robot_portrait.cpp`. The shared controls and lighting setup are in `examples/include/rayrai_quality_scene.hpp`.

## Model credits

- [Robot dog](https://sketchfab.com/3d-models/robot-dog-4bcea11f2e394c2aac635ba752030a61) by [anima_illustration](https://sketchfab.com/anima_illustration)

The Sketchfab models are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The model has revised finishes and corrected mirrored surfaces. See [Asset Credits](../../AssetCredits.md#rayrai-lighting-examples) and the notices in `rsc/rayrai/showcase/ATTRIBUTION.md`.

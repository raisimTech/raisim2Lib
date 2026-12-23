# Sunlit Arcade

Look for the reflections of the carved capitals and bronze lanterns in the pool. Palm fronds cast shadows across the walls as the camera moves along the colonnade.

![Sunlit Arcade in the enhanced lighting mode](../../../../rsc/docs/image/rayrai_sunlit_arcade.png)

## Run

From a configured `raisim2Lib` checkout, build and run the example.

```bash
cmake --build build-examples --target rayrai_sunlit_arcade -j12
./build-examples/examples/rayrai_sunlit_arcade
```

On Windows, build with `--config Release` and run `build-examples\bin\rayrai_sunlit_arcade.exe`.

## Compare the same shot

1. Press **P** to pause the animation.
2. Press **B** to switch between a neutral Balanced setup and the scene's custom Ultra settings.
3. Press **C** to explore with the camera. Press it again to return to the guided shot.

Start with `--still` for the opening frame or `--still --baseline` for the same frame in neutral lighting.

The twelve pillars share one 629,968-triangle Corinthian column. The palms and ferns are also instanced. A warm area light illuminates Athena at the far end of the pool. Two bronze strips run along the pool and the sandstone slabs vary in colour and roughness. With a current Rayrai build, enhanced mode adds fine surface relief, dust on upward-facing stone and a damp band around the pool. Each lantern casts warm light onto the paving. Low sunlight cuts across the columns and the pool reflects the sky and lanterns with screen-space reflections.

The scene source is `examples/src/rayrai/worlds/rayrai_sunlit_arcade.cpp`. The shared controls and lighting setup are in `examples/include/rayrai_quality_scene.hpp`.

## Model credits

- [Corinthian column](https://sketchfab.com/3d-models/corinthian-column-f284020df0874c2ab493c4e96d054422) by [hippolyte.bouillard](https://sketchfab.com/hippolyte.bouillard)
- [Athena #3DST8](https://sketchfab.com/3d-models/athena-3dst8-6e77248670c64c478ac556ba64f250aa) by [Digitage](https://sketchfab.com/digitage)
- [Date Palm](https://sketchfab.com/3d-models/date-palm-11acf710e6c149daa8d6fb8cdc5d087f) by [evolveduk](https://sketchfab.com/evolveduk)

The Sketchfab models are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The column and statue have scaled, recentered geometry. The palm file is unchanged. The ferns come from the bundled Poly Haven forest assets. See [Asset Credits](../../AssetCredits.md#rayrai-lighting-examples) and the notices in `rsc/rayrai/showcase/ATTRIBUTION.md`.

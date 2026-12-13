# Rayrai Example: PBR Material Grid

## Overview

Compare nine surface finishes on identical beveled blocks. The rounded edges show how each finish reflects the studio lights.

## Screenshot

![Nine beveled samples with metal, polymer, carbon fiber and painted finishes](../../../../rsc/docs/image/rayrai_pbr_material_grid.png)

Run with `--worn` to add dust, scratches, oil and streaks to the same surfaces.

![The nine samples with surface wear applied](../../../../rsc/docs/image/rayrai_pbr_material_grid_worn.png)

## Target

CMake target: `rayrai_pbr_material_grid`.

## Run

Run the build-tree executable:

```bash
./build-examples/examples/rayrai_pbr_material_grid
```

On Windows, run `rayrai_pbr_material_grid.exe` instead.
This example renders in process with rayrai and does not need `rayrai_tcp_viewer`.

## Details

- Use `--orbit` to move the camera around the samples and follow the highlights.
- Use `--still finishes.png` to save a 48-sample render and exit.
- Use `--khronos` to load the rotating MetalRoughSpheres glTF model and compare its metallic and roughness values. The model is licensed under CC BY 4.0 and credited in [Asset Credits](../../AssetCredits.md#metal-rough-spheres).

# Rayrai Example: Warehouse

![ANYmal C standing in a warehouse aisle between blue and orange pallet racks](../../../../rsc/docs/image/warehouse_baked.png)

*The forklift, pallet jack, pallets and cartons are licensed under CC BY 4.0 and credited in [Asset Credits](../../AssetCredits.md#warehouse).*

## Weathered surfaces

Run `rayrai_warehouse --weathered` with a Rayrai build that supports surface layers.
The bundled warehouse uses cool pools of light under the ceiling fixtures
and a warm spotlight on ANYmal. Elevated lights illuminate the carton faces
without casting a stripe down the floor. A light coat of dust preserves the
concrete texture beside the forklift scuffs and dashed lane marking.
A custom scene keeps its own lighting and skips the warehouse markings.
ANYmal leaves marks where its feet press against the floor as it moves. The viewer keeps
the marks until the decal list is cleared or the window closes. Once the list
is full, it stops accepting new marks.

![Scuffed warehouse floor with lane markings beside ANYmal](../../../../rsc/docs/image/warehouse_weathered.png)

Use `--live-gi` alone or with `--weathered` to capture
[camera-following diffuse bounce](../../rayrai/Lighting.md#camera-following-diffuse-bounce).
The renderer reuses stable probe grids. Moving objects refresh one face per frame.
The image above uses `--weathered` alone.

Run `rayrai_warehouse --weathered --live-gi` and compare the carton
faces under the left rack and the concrete around ANYmal after the first
sixteen frames.

![Live diffuse bounce in the warehouse aisle](../../../../rsc/docs/image/warehouse_live_gi.png)

## Overview

A photoreal warehouse with pallet racks, forklifts and a loading dock, stored
as a RaiSim Engine scene, `rsc/warehouse/rayrai_warehouse.rscene`. An ANYmal C
quadruped stands in an aisle. The floor, walls and roof use diffuse indirect
lightmaps baked in Blender Cycles from the warehouse geometry and fixtures.
Aisle and dock fill lights bring out the carton faces. The aisle spotlight
casts ANYmal’s live shadow across the concrete. The scene file loads the bake
and material settings when the example adds the robot:

```cpp
auto world = std::make_shared<raisim::World>(
  exampleRscPath(argv[0], "warehouse/rayrai_warehouse.rscene"));
// The .rscene reader creates no articulated systems, so the robot is added here.
addStandingAnymal(*world, exampleRscPath(argv[0], "anymal_c/urdf/anymal.urdf"));
raisin::RayraiWindow viewer(world, 1280, 800);  // applies the scene
```

<video class="doc-video" src="../../../../rsc/docs/video/rayrai_warehouse_baked.mp4" poster="../../../../rsc/docs/video/rayrai_warehouse_baked.jpg" controls loop muted playsinline preload="metadata" aria-label="Camera moves past ANYmal C in the aisle and pans over the loading dock"></video>

![Forklift, traffic cones and staged pallet loads in front of the dock doors](../../../../rsc/docs/image/warehouse_baked_dock.png)

## Run

```bash
./build-examples/examples/rayrai_warehouse
RAYRAI_EXAMPLE_CAPTURE=warehouse.png RAYRAI_EXAMPLE_CAPTURE_START=90 ./build-examples/examples/rayrai_warehouse
```

Source: `examples/src/rayrai/worlds/rayrai_warehouse.cpp`, which runs the
`photoreal_scene.hpp` it shares with the city example (CMake target
`rayrai_warehouse`). `--scene` loads another `.rscene` file. The capture that
the rayrai examples share (see `rayrai/example_common.hpp`) saves the view 90
frames after the assets have loaded and exits.

## The scene

- A 60 m × 36 m steel-frame hall with skylights and four dock doors, two of
  them open to a sunlit yard.
- Ten rows of pallet racks with four shelf levels, filled with cartons and
  drums on pallets.
- A dock area with staging lanes, two forklifts, a pallet jack, shelves and a
  packing desk.
- Colliders for the walls, racks, floor loads and props. Cartons, crates,
  cones and a wet-floor sign are dynamic, so a robot can push them.

![Baked concrete and loading bays beside the staged pallet loads](../../../../rsc/docs/image/warehouse_baked_overview.png)

## Assets

All files are in `rsc/warehouse`; the scene also uses the sky, asphalt and
traffic cones in `rsc/city`. The props and textures come from Poly Haven
(CC0). The forklift, pallet jack, pallets and cartons are Sketchfab models
under CC BY 4.0, credited in `rsc/warehouse/ATTRIBUTION.md`.

See [.rscene File](../../RsceneFile.md) for the scene format.

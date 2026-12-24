# Example targets

## Examples

Rayrai examples are documented in [Examples](../Examples.md). Each example
page includes a short explanation, CMake target, and build-tree usage.

## Compare lighting

Press **P** to pause any of these scenes, then **B** to compare the same frame
under neutral and enhanced lighting. Press **C** to move the camera yourself.

- [Robot Studio Portrait](../examples/rayrai/rayrai_robot_portrait.md) shows a robot dog in a studio. Pass `--anymal` for ANYmal C.
- [Watch Close-Up](../examples/rayrai/rayrai_watch_macro.md) shows the moving hands and fine bezel markings of a chronograph.
- [Sunlit Arcade](../examples/rayrai/rayrai_sunlit_arcade.md) shows the arches and lanterns reflected in a shallow pool.

## Target list

Quick map to the current rayrai-related targets:

- `rayrai_tcp_viewer`: source-built viewer for `raisim::RaisimServer`
  scenes.
- `rayrai_basic_scene`: minimal ImGui + SDL2 app that loads Go1 in the
  `StudioDark` environment and runs the standard update loop.
- `rayrai_complete_showcase`: broad in-process scene with a sensored ANYmal
  that combines RGB/depth cameras, raw buffer readback, LiDAR visualization,
  camera frustums, instancing, and custom visuals.
- [`rayrai_mounted_lights`](../examples/rayrai/rayrai_mounted_lights.md) shows two independently controlled spotlights and a live RGB view on a Go1.
- `rayrai_rgb_camera` / `rayrai_depth_camera` /
  `rayrai_lidar_pointcloud` / `rayrai_aruco_marker`: robot-attached RGB
  rendering, depth readback, LiDAR point-cloud visualization, and marker
  rendering.
- `rayrai_lens_distortion` / `rayrai_active_stereo_depth` /
  `rayrai_rolling_shutter` / `rayrai_ground_truth` /
  `rayrai_domain_randomization` / `rayrai_gaussian_splat_scene` /
  `rayrai_gaussian_splat_apartment`: OpenCV lens distortion, a RealSense-style
  active stereo depth camera, a rolling shutter, normal, optical-flow and
  bounding-box ground truth with file export, per-environment appearance
  randomization in `SensorBatchRenderer`, robot cameras seeing a Gaussian splat
  scene, and ANYmal C standing in a captured splat scan it collides with; see
  [Sensors](../Sensors.md) and [Gaussian splat scenes](./GaussianSplats.md).
- `rayrai_custom_visuals` / `rayrai_instancing_grid` /
  `rayrai_pointcloud_animation`: visual primitives, instancing, and dynamic
  point-cloud streaming.
- `rayrai_pbr_material_grid` / `rayrai_pbr_texture_maps` /
  `rayrai_quality_lighting`: bundled glTF PBR sample assets, texture maps,
  HDR image-based lighting, quality presets, and additional-light
  configurations.
- [Path Tracing](../examples/rayrai/rayrai_path_tracing.md) lights a studio with emissive panels.
- [Nested Glass](../examples/rayrai/rayrai_nested_glass.md) traces paths through overlapping glass, water and air.
- [Flat White](../examples/rayrai/rayrai_flat_white.md) shows window light on porcelain, coffee foam and amber glass.
- `rayrai_visual_asset_support`: textured URDF visual meshes (OBJ/DAE with
  image textures) rendered separately from their collision geometry.
- `rayrai_blue_wall_scene`: the authored Poly Haven "Blue Wall" scene, loaded
  from `rsc/rayrai/blue_wall/blue_wall.rscene` with its light sidecar and HDR
  environment. The example reads that file with its own parser, not with
  `raisim::World(path)`.
- `rayrai_coacd_mesh_approximation`: in-process comparison of source meshes
  and CoACD convex approximation parts generated through `World::addMesh`.
- `rayrai_runtime_scene_editing`: snapshots, cloning, removal, stable object
  ids, and collision-filter changes in a running world.
- `rayrai_explosion_projectile`: the smallest use of projectiles and explosions: a gun fires a solid
  round and an explosive shell at a wall of crates, and a charge goes off beside it; see
  [Explosion and Projectile](../examples/rayrai/rayrai_explosion_projectile.md).
- `rayrai_spherical_joint_friction`: three spherical pendulums with no, a little and a lot of joint
  friction; the swings with friction spiral down and stop inside their friction cones; see
  [Spherical Joint Friction](../examples/rayrai/rayrai_spherical_joint_friction.md).
- `rayrai_tank_survival`: the Tank Survival game, from the same source as its web page
  (`raisim2Lib/wasm/src/tank_survival`): waves of armored vehicles, shells, blasts, craters and wind;
  see [Tank Survival](../examples/rayrai/rayrai_tank_survival.md).
- `rayrai_rolling_spinning_friction` / `rayrai_swept_ccd`: physics-focused
  scenes that visualize rolling/spinning friction and swept CCD.
- `rayrai_motor_operating_region`: a randomly actuated fixed-base quadruped
  rig with torque-speed plots of each motor's operating region; see
  [Rayrai Example: Motor Operating Region](../examples/rayrai/rayrai_motor_operating_region.md).
- `rayrai_tendons`: automatic spatial tendon rendering for the elastic,
  pulley, and coupling scenes; see [Tendon examples and Rayrai](../tendons/Examples.md).
- `rayrai_forest`: dense instanced vegetation on a heightmap with automatic
  mesh LOD, foliage wind and shadows, and asynchronous loading; see
  [Rayrai Example: Forest](../examples/rayrai/rayrai_forest.md).
- `rayrai_forest_from_rscene`: the same forest loaded from its `.rscene`
  file with `raisim::World(path)`, shown by a `RayraiWindow` (requires
  v2.9.0 or later); see
  [Rayrai Example: Forest From .rscene](../examples/rayrai/rayrai_forest_from_rscene.md) and
  [.rscene File](../RsceneFile.md).
- `rayrai_city`: a photoreal city built from free Poly Haven, BlendKit and
  Sketchfab assets and stored as a `.rscene` file, with an ANYmal C
  quadruped on the street; see [Rayrai Example: City](../examples/rayrai/rayrai_city.md).
- `rayrai_city_from_xml`: the same city and robot from a RaiSim XML world
  file that describes the robot and includes the `.rscene` file; see
  [Rayrai Example: City From XML](../examples/rayrai/rayrai_city_from_xml.md).
- `rayrai_warehouse`: a photoreal warehouse of pallet racks, forklifts and a
  dock area built from free Poly Haven and Sketchfab assets and generated
  racking, stored as a `.rscene` file, with an ANYmal C quadruped in an
  aisle; see [Rayrai Example: Warehouse](../examples/rayrai/rayrai_warehouse.md).
- `rayrai_water_pond`: a pond in a meadow drawn with rayrai water, with trees,
  mossy rocks and a jetty on its banks; see [Rayrai Example: Water Pond](../examples/rayrai/rayrai_water_pond.md).
- `rayrai_water_stream`: a creek simulated as flowing water runs down a hillside
  into a pool, and wooden balls float down it with the buoyancy and drag of the
  simulated current; see [Rayrai Example: Water Stream](../examples/rayrai/rayrai_water_stream.md).
- `rayrai_offroad_buggy`: an off-road buggy driven with the arrow keys on a
  dirt race circuit with a pit lane, tyre walls, hay bales and cones that it
  can knock over, and spectator stands. Its double wishbones, coilovers and
  rack-and-pinion steering are one URDF closed by pin, equality and mimic
  constraints; the coil springs are drawn at their simulated length and
  coloured by their compression. See [Rayrai Example: Off-Road Buggy](../examples/rayrai/rayrai_offroad_buggy.md).
- glTF/GLB scene import with authored lights and reflection-probe sidecars is
  described in [Rayrai Workflow: Blender Scene Import](../examples/rayrai/rayrai_blender_scene_import.md).
- OpenUSD visual meshes can be loaded through `RayraiWindow::addVisualMesh`;
  see [OpenUSD Loading](../OpenUSD.md) for importer scope and runtime layout.

For manual regression checks of depth images after heightmap and primitive
replacement, see [Debug Tool: Heightmap Replacement](../debug_tools/rayrai_heightmap_replacement.md). This
optional debug tool is built with `RAISIM_DEBUG_TOOLS=ON`.

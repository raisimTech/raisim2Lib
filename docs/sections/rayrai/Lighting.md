# Lighting, shadows, and HDR/IBL

This page covers the main directional light, additional spot/point/area lights,
shadow budgets, cascaded and soft sun shadows, HDR/image-based lighting,
reflection probes, and baked indirect lighting. For the overall render-quality
preset that controls shadow defaults, see [Render quality, tone mapping, color grading](./RenderQuality.md). For
weather-driven lighting (sun position over time of day, lightning, cloud
shadows) see [Weather and atmospherics](./Weather.md).

## Shadows and lights

rayrai has a fast single-main-light path for robotics workloads and a higher-quality
multi-light path for authored visual scenes. The main light is a directional light and
is always the cheapest shadow-casting source. Imported glTF/Blender scenes can also
use additional directional, point, spot, and area-style lights.

Shadow defaults are tuned so a directional shadow is clearly visible without
any per-application setup. Every preset uses a compact directional shadow
ortho box (`halfSize=12.5`, `near=0.1`, `far=55`) and a single
cascade, which keeps each shadow-map texel small enough that the resulting
shadow stays crisp even with bright IBL fill. Balanced and High use brighter
ambient/IBL defaults than older releases so smooth metallic surfaces do not
read black under sky fill; Ultra keeps more contrast through the lowest direct
ambient and environment intensity of the PBR presets and AgX tone mapping (see
the preset reference in [Render quality, tone mapping, color grading](./RenderQuality.md)). Raise `mainLightAmbient` or
lower `shadowStrength` for a flatter indoor look; the defaults are aimed at
outdoor daylight.

By default, the main shadow center tracks a point in front of the camera and the shadow
box is fixed in size. You can customize both via `RayraiWindow`:

```cpp
// shadow center is N meters ahead of the camera (default: 10.0)
viewer.setShadowCenterOffset(12.0f);
// shadow box (default: halfSize=12.5, near=0.1, far=55.0)
viewer.setShadowOrtho(20.0f, 0.1f, 80.0f);
```

`setRenderQualitySettings` re-applies `shadowCenterOffset`,
`shadowOrthoHalfSize`, `shadowNear`, and `shadowFar` from the settings, so
set those fields instead when you also change quality settings later. The
renderer re-applies the shadow box size and centre every frame, so they can
only be changed through these calls; `getLight().setShadowPosition(pos)`
additionally pins the position the directional shadow is projected from.

Additional lights are controlled explicitly and capped so the fast path stays fast.
Rayrai currently supports up to `RayraiWindow::kMaxAdditionalLights` (16) additional
lights and up to `RayraiWindow::kMaxAdditionalShadowLights` (8) additional shadow maps.
`RenderQualitySettings::shadowedLightBudget` counts the shadowed lights including the
main light, so additional lights get shadow maps only when it is greater than 1 (it is 1
by default and in Fast/Balanced, 2 in High/Ultra). Directional,
spot, and area-style lights use 2D shadow maps. When the renderer can bind the atlas,
Rayrai automatically packs selected additional 2D shadow maps into it. Local volumetric
lighting can also use spot and area tiles through its own sampler. A spotlight's
shadow frustum fits its outer cone up to a 179.9° field of view. Wider spotlights retain
their lighting cone and cast shadows within that frustum. Mesh shaders read point-light
shadow cubemaps for main and additional lights on desktop GPUs with at least 32 fragment
texture units. The limited shaders used on macOS OpenGL 4.1 and in the browser read only
the 2D maps.
Each shadow map affects only the contribution of its own light.
Shadow framebuffer setup validates the current OpenGL context and recreates stale
framebuffer/texture names when a viewer context is rebuilt; this matters for TCP-viewer
lifetime, offscreen tests, and applications that create/destroy render contexts.
For imported scenes, `RenderQualitySettings::autoSelectImportedShadowLight` can promote
the strongest imported light to the main shadow caster, while the remaining shadow budget
is assigned to additional lights.

```cpp
raisin::RayraiWindow::AdditionalLight fill;
fill.type = raisin::LightType::DIRECTIONAL;
fill.direction = glm::normalize(glm::vec3(0.4f, -0.2f, -0.8f));
fill.diffuse = glm::vec3(0.10f, 0.12f, 0.16f);
viewer.addAdditionalLight(fill);

raisin::RayraiWindow::AdditionalLight spot;
spot.type = raisin::LightType::SPOT;
spot.position = glm::vec3(1.8f, -1.6f, 2.6f);
spot.direction = glm::normalize(glm::vec3(-1.4f, 1.0f, -1.8f));
spot.diffuse = glm::vec3(0.18f, 0.42f, 1.0f);
spot.spotInnerCos = std::cos(glm::radians(14.0f));
spot.spotOuterCos = std::cos(glm::radians(28.0f));
// Optional spotlight projector cookie, color temperature, and distance fade.
spot.projectorMap = projectorTextureId;
spot.projectorStrength = 1.0f;  // 0..1; the default 0 disables the cookie
spot.temperatureEnabled = true;
spot.temperatureKelvin = 4200.0f;
spot.distanceFadeEnabled = true;
spot.distanceFadeBegin = 18.0f;
spot.distanceFadeLength = 6.0f;
spot.castsShadows = true;
viewer.addAdditionalLight(spot);

raisin::RayraiWindow::AdditionalLight area;
area.type = raisin::LightType::AREA;
area.position = glm::vec3(0.0f, 1.8f, 2.1f);
area.diffuse = glm::vec3(0.55f, 0.65f, 0.42f);
area.radius = 1.4f;
area.areaSize = glm::vec2(1.8f, 0.9f);
viewer.addAdditionalLight(area);

viewer.clearAdditionalLights();
```

![Warm spot from the left, cool point fill from the right, soft area light from above](../../../rsc/docs/image/rayrai/rayrai_lights.png)

Each `AdditionalLight` supports the basic attenuation/spot/area parameters above plus
optional projector cookie texture, color-temperature override (Kelvin), distance fade for
both lighting and shadow casting, and a per-light shadow toggle. The cookie needs
`projectorStrength > 0` and is ignored for point lights. `castsShadows` defaults to
`true`, so every additional light, including imported ones, competes for the additional
shadow budget. PBR meshes drawn by the compact PBR program receive neither
additional-light shadows nor cookies (see the GPU capability tiers in [PBR materials](./Materials.md)).
`updateAdditionalLight(index, light)` replaces one light in place.
Imported scenes can be brought in with `importSceneLights(sceneFile, intensityScale)`,
and `promoteDominantAdditionalLightToMainShadowCaster(preferSpotLights = true, removePromotedAdditionalLight = true)` moves the dominant shadow-casting
additional light to the main shadow path (spot lights are preferred by default;
point lights are never promoted), so the remaining shadow budget covers the
rest. The main light takes over that light's type, pose, colour, and
attenuation.

The main `raisin::Light` returned by `RayraiWindow::getLight()` exposes
helpers for spotlight angles and point-light range so callers do not have to set
raw cosine/attenuation fields by hand. The main light is directional, and
`setRenderQualitySettings` makes it directional again, so these helpers only
matter after its type has been changed, for example by the promotion above:

```cpp
auto& mainLight = viewer.getLight();
mainLight.setSpotAngles(/*innerDeg=*/14.0f, /*outerDeg=*/28.0f);
mainLight.setRange(/*rangeMeters=*/12.0f);  // full intensity at the source, ~1.2% at 12 m
```

Numeric units used throughout `raisin::Light`: positions and `radius` /
`distanceFade*` in metres; `temperatureKelvin` in Kelvin; `setSpotAngles`
takes degrees (and stores the cosines internally so the raw
`spotInnerCos` / `spotOuterCos` fields are still meaningful). The
`AdditionalLight` plain-data struct uses the same field conventions, so
`std::cos(glm::radians(deg))` is still the manual recipe for those.

Point, spot, and area lights are attenuated by
`1 / (constant + linear * d + quadratic * d²)`, where `d` is the distance in
metres from the surface to the light (to the nearest point of an area light's
rectangle) but never less than `radius`; area lights use a quarter of
`radius`, and at least 0.1 m. `radius` is the size of the light source, not
a cutoff: a surface closer than `radius` receives the attenuation at
`d = radius` instead of getting brighter, and the light still reaches surfaces
beyond it. `radius` also softens an area light's specular highlights and, for
additional lights, raises their priority for a shadow map. Directional lights
ignore all of these fields.

`setRange(R)` sets `constant = 1`, `linear = 4.5 / R` and
`quadratic = 75 / R²` (`R` is at least 0.01 m): full intensity at the
source, 1/80.5, about 1.2%, at `d = R`, and a falloff that continues beyond
`R` (0.3% at `2R`) without reaching zero. It does not change `radius`.
The range does not stop a light from shading distant objects; to keep an
additional light from shading them at all, use the range cutoff described in
[Additional-light range cutoff](#additional-light-range-cutoff), which derives the range from the light's
color and attenuation coefficients.

`setRenderQualitySettings` and `setRenderQualityPreset` rebuild the main light
from the `mainLight*` and `shadow*` fields (it becomes directional again) and remove
every additional light. Applying an environment sidecar or a reflection-probe sidecar
goes through the same call. Apply quality settings first and add or import lights
afterwards; `setAdditionalLightContributionThreshold` and
`setDepthPrepassesEnabled` change their settings without touching the lights.
Weather (see [Weather and atmospherics](./Weather.md)) is layered on top of the last quality settings: it
can change the main light's direction and colour but keeps the additional lights.

With `RenderQualitySettings::addViewerFillLights` (on by default) every
`setRenderQualitySettings` call also re-adds two viewer lights: a directional fill at
16% of `mainLightDiffuse` and a warm point rim light at (-2, -3, 3). They take two
additional-light slots and cast shadows like any other additional light, so turn the flag
off for authored lighting.

Shadow update cost is configurable. Dynamic scenes can update shadows every frame; static
visual scenes can bake shadow maps at startup or refresh them only when light/object
placement changes.

In both modes a frame keeps the current maps while the light, the shadow region around the
camera and the shadow casters stay put. A rigid object or visual counts as moved once some
point of it shifts by more than about 3 mm, whether it moves or turns, and each link of an
articulated system counts on its own. Deformable objects and `InstancedVisuals` batches count
as moved only when the bounds around their whole geometry shift; after moving or turning a
few instances inside a batch's bounds, call `requestShadowUpdate()`. With
`updateShadowsEveryFrame` the maps are drawn every frame instead while foliage wind is on and
a caster is not static.

Shadow maps updated every frame keep the static part of the scene. Once two consecutive
frames share the light, the shadow region and the view, static world objects and static
instanced visuals are drawn into a cached layer; later frames copy back the texels the moving
casters covered and draw only those casters again. The result is bit-identical to a full
shadow pass. The main light's single map is composed this way while the static casters
include more than batched primitives (a heightmap or a mesh, for example) and the moving
casters have known bounds and cover at most a quarter of the map. RaiSim objects and mesh
visuals have known bounds; primitive visuals, deformables and wind-animated materials do not.
`shadowCacheDiagnostics()` counts the static layer renders and reuses. When every render
draws the maps again (moving casters with foliage wind on, as in the High and Ultra presets),
the main map and the directional additional-light maps hold only what the rendering camera
samples: the texels its surfaces can reach and the casters whose shadows reach them. Planar
reflections, reflection probes, orthographic or fisheye cameras, contact hardening and soft
directional shadows keep whole maps.

With OpenGL 4.3, cascaded maps that a render draws again for its camera (while the camera
moves, for example) are drawn after that camera's opaque depth prepass instead of before its
scene pass, and skip the instanced casters whose shadows reach no surface the camera can see.
On the GPU, each instance's box, grown by the receivers' filter footprint, is swept along the
light down to the lowest point the camera can see; an instance whose sweep lies behind the
prepass depth wherever it projects, or outside the cascade's range of view depths, is dropped,
and the cascade draws the others from indirect commands. Ordinary instanced visuals and
collected foliage are filtered this way; the cached static layer still holds every caster. The
images do not change. Single-cascade maps, cameras without a depth prepass, lights that do not
shine downwards and the cases above that keep whole maps draw every caster, and renders that
capture pass timings draw the maps in the shadow pass as before.
`shadowCacheDiagnostics().receiverDepthFilteredMaps` counts the cascades drawn this way, and
`RAYRAI_DEBUG_DISABLE_SHADOW_RECEIVER_DEPTH_FILTER` turns it off for comparisons.

A visual (`Visuals`) that casts shadows joins the static layer once its pose, geometry and
material have stayed unchanged for 30 consecutive shadow updates, and leaves it on its next
change. Material fields edited in place are detected too. Wind-animated foliage joins the
static layer the same way once the wind settings, including `foliageWindTimeSeconds`, have
stayed unchanged for 30 shadow updates, for example while the wind is paused. Cascaded maps
also keep a static layer per cascade; after the first composed frame each cascade copies back
only the texels the moving casters drew the frame before, not the whole layer.

```cpp
auto quality = raisin::RayraiWindow::defaultRenderQualitySettings(
  raisin::RayraiWindow::RenderQualityPreset::Ultra);
quality.updateShadowsEveryFrame = false;       // startup/on-demand shadow bake
quality.maxAdditionalLightsPerFrame = 12;      // light evaluation budget
quality.shadowedLightBudget = 5;               // main light + 4 additional maps
quality.maxPointShadowLights = 2;              // cubemap shadow budget
quality.additionalShadowResolutionScale = 0.5f;
quality.pointShadowResolutionScale = 0.5f;
viewer.setRenderQualitySettings(quality);
```

Use lower budgets for interactive editing or RL throughput. Use higher budgets for
offline screenshots, inspection, or demos where visual fidelity is more important than
frame time.

Instanced foliage and grass patches cast shadows by default, like other instanced
visuals. Call `InstancedVisuals::setCastsShadows(false)` to opt a batch out (the choice
survives later wind or grass-patch configuration), and use `setShadowFoliageLodPolicy`
to bound the shadow-pass cost of dense vegetation.

## Cascaded and soft directional shadows

Presets render the main directional light into one shadow map. Large outdoor
scenes can split it into up to four cascades, and the sun can use a
blocker-aware penumbra instead of the fixed PCF kernel. Both are off by
default.

```cpp
auto quality = viewer.getRenderQualitySettings();
quality.directionalShadowCascadeCount = 3;           // 1..4; 1 = single map
quality.directionalShadowCascadeMaxDistance = 80.0f; // metres; 0 = shadowFar
quality.directionalShadowSoftnessDegrees = 0.53f;    // sun diameter; 0 = PCF
quality.directionalShadowSoftnessMaxRadius = 8.0f;   // cap in shadow-map texels
viewer.setRenderQualitySettings(quality);
```

`directionalShadowCascadeLambda` blends uniform and logarithmic split
distances; `directionalShadowCascadeSplitOverrides` sets explicit split
distances in metres. Only the first `count - 1` entries are used, and they are
ignored unless they increase and lie between the camera near plane and the
shadowed distance. Each
cascade is padded for the filter footprint and snapped to a world-anchored
texel grid, so it stays stable while the camera moves. The light's depth bias
and `shadowNormalOffset` are set for the first cascade. A farther cascade, whose
texels cover more ground, also moves each receiver along its normal by the
filter footprint plus one texel, times how much wider its texels are (a few
centimetres to a few tens of centimetres), so surfaces under a low sun do not
shadow themselves in the distance while shadows stay attached to their casters.
The tips of long shadows in a far cascade are shorter by about that offset
divided by the tangent of the sun's elevation. Cascades also work on
macOS and other GPUs limited to 16 fragment texture units.

Soft shadows search the shadow map for blockers and widen the filter with the
blocker-to-receiver distance, a bounded approximation of percentage-closer soft
shadows. They apply only to the main directional light, replace
`shadowContactHardening` for it, never filter narrower than
`shadowPcfRadius`, and are clamped to 0-4 degrees and 1-16 texels. The
physical sun is about 0.53 degrees across; larger values give wider penumbrae.
The extra shadow-map lookups cost GPU time. Point, spot, and area shadows keep
PCF unless `localLightSoftShadows` is on: spot and area shadows in the
additional-light atlas then estimate their penumbra from blocker depths and the
emitter's `radius` or `areaSize`. `directionalShadowStableExtents` keeps each
cascade's texel size constant while the camera turns, so shadow edges do not
shimmer when it rotates in place. `integratedAreaLights` integrates rectangular
emitters over their area for standard GGX materials instead of shading from
the nearest point on the rectangle.

## Streetlamps and neon signs

Use `RayraiWindow::setPointLightGrid` for up to 256 unshadowed point lights
in addition to the 16 lights managed with `addAdditionalLight`. Keep spotlights,
shadow casters and moving headlight beams in the existing light list.
An emissive sign makes the sign face bright. Place a grid light just in
front of it to illuminate nearby pavement and vehicles.

```cpp
std::vector<raisin::GridPointLight> lights;
lights.push_back({{3.f, 5.f, 3.5f}, 19.f, {45.f, 33.f, 21.f}, 1.35f});
lights.push_back({{6.f, 5.f, 2.7f}, 9.f, {1.f, 9.f, 14.f}, 1.f});
viewer.setPointLightGrid(lights);
```

Each entry gives world position, range, linear RGB intensity, and source
radius in that order. Range and radius use world units. Light fades smoothly
to zero at the range. Radius softens the highlight and limits the brightness
near the source. Use finite inputs, nonnegative intensities and radii between
`1e-5` and the range, with a maximum range of `1e10`.

The call replaces the whole grid. Call it when the selection or lights change.
`pointLightGridSize()` reports the current count. `setPointLightGrid({})` or
replacing the world clears the grid. `clearAdditionalLights()` leaves it intact.
An oversized list throws `std::length_error`. Invalid light values throw
`std::invalid_argument`. Both leave the previous grid intact.

The renderer builds a 16 × 16 grid over the lights' world XY bounds. Each
tile stores a 256-bit mask. Mesh and water shaders test the 3D distance to
each candidate before shading. All overlapping lights contribute, so large
ranges or vertically stacked lights increase the cost. For a large city,
stream a local selection around the camera and fade out sources near its
boundary. These lights do not cast shadows or produce volumetric beams.
Run `rayrai_point_light_grid_benchmark --render` to measure grid construction
and a moving camera over a lit PBR surface.

## Additional-light range cutoff

Point, spot, and area lights normally shade every object in view. An opt-in
cutoff derives a finite range for each of them from its intensity and
attenuation and fades it out smoothly, so objects outside the range skip that
light:

```cpp
viewer.setAdditionalLightContributionThreshold(1.0e-4f);  // keeps authored lights
viewer.setAdditionalLightContributionThreshold(0.0f);     // default: no cutoff
```

The same value is `RenderQualitySettings::additionalLightContributionThreshold`
(0 in every preset). The value is a total scene-linear incident-radiance budget
shared by the uploaded lights, not a bound on final pixel error. Directional
lights, lights without distance falloff, lights with an ambient term, and lights
with a projector cookie are never cut off. `rayrai/LightInfluence.hpp` provides
`additionalLightInfluenceRange()` (pass one light's share of the budget) to
inspect the range a light gets. The cutoff saves shading when lights are far
apart; when their ranges overlap it only adds CPU work.

## HDR, image-based lighting, and reflections

rayrai supports HDR equirectangular environments for real-time PBR preview and
inspection. The HDR path is not a ray tracer; it precomputes cubemap data for
environment background, diffuse irradiance, specular prefiltering, and a split-sum BRDF
lookup table, then samples those textures in the PBR shader.

The simplest setup is the `PbrEnvironment` bundle, which packs the four GL
handles (radiance cubemap, diffuse irradiance, prefiltered specular, split-sum
BRDF LUT) plus the mip count and an overall strength scalar into one struct:

```cpp
auto env = raisin::PbrEnvironment::loadFromHdrFile("/path/to/environment.hdr");
if (env.isComplete()) {
  visual->setPbrEnvironment(env);
}
```

`PbrEnvironment::LoadOptions` exposes the per-cubemap resolution, sample
count, BRDF LUT size, and a default strength when the defaults are not
appropriate. Optional parallax-corrected box projection is set via
`boxProjection` / `probePosition` / `boxMin` / `boxMax` on the bundle.

The lower-level static creators are still available when callers want to
manage GL handles individually:

```cpp
const char* hdr = "/path/to/environment.hdr";
unsigned int env = raisin::RayraiWindow::loadHdrEquirectangularCubemap(hdr, 128, true);
unsigned int irradiance = raisin::RayraiWindow::createHdrIrradianceCubemap(hdr, 32, 64);
unsigned int prefiltered =
  raisin::RayraiWindow::createHdrPrefilteredEnvironmentCubemap(hdr, 128, 5, 64);
unsigned int brdf = raisin::RayraiWindow::createSplitSumBrdfLut(128, 128);

visual->setPbrEnvironment(env, irradiance, prefiltered, brdf, 1.0f);
```

Use HDR environments with visible features when inspecting reflective materials. A
featureless sky or uniform studio HDR can make it hard to tell whether reflections are
working. `rayrai_pbr_texture_maps` and `rayrai_blue_wall_scene` load HDR
environments so metallic and glossy surfaces show visible reflections while
non-metallic assets remain mostly diffuse.

Materials without an environment cubemap use a procedural daylight fallback: a
neutral sky term tinted by `RenderQualitySettings::pbrEnvironmentLightingTint`
(default white) over a ground term tinted by `pbrEnvironmentGroundTint`, plus a
sun highlight from the main light, scaled by `pbrEnvironmentIntensity` when
`highFidelityPbr` is on. It does not follow the visible sky or fog colours;
`pbrEnvironmentSkyTint`, `pbrEnvironmentHorizonTint`, and
`pbrEnvironmentHorizonStrength` only tint the procedural background. HDR
environments keep their captured colour. PBR instance batches sample the
diffuse and specular cubemaps of the primary reflection probe at the batch’s
bounds center when `instancedHdrLighting` is active. Use distinct batches for
visually separate probe regions. The procedural hemisphere supplies ambient
environment lighting beyond probe influence and for the specialized foliage
batch path. `Material::iblStrength` scales environment lighting, and
`environmentMapStrength` scales the instanced specular response.

![Local HDR lighting on instanced cartons](../../../rsc/docs/image/rayrai/showcase/instanced-hdr.webp)

`RayraiWindow::setEnvironmentBackground` only draws the background; assign
environment maps to visuals with `setPbrEnvironment`.

For scene-wide reflections, rayrai also has static reflection probe capture, local
probe selection, reflection-probe sidecars, and planar ground reflection support.
Planar reflections clip the reflected view at the ground plane, so geometry below
the floor does not show up in them.
These are real-time approximation tools: they improve visual fidelity without
enabling path tracing or other slow offline rendering mechanisms. Choose lower
environment resolution, fewer prefilter samples, and fewer reflection updates for
fast interactive runs; increase those values for screenshots or inspection.

```cpp
raisin::RayraiWindow::ReflectionProbeCaptureSettings capture;
capture.resolution = 128;
auto filter = viewer.reflectionProbeFilterSettingsForCurrentQuality();
auto probe = viewer.captureFilteredReflectionProbe(
  {0.0f, 0.0f, 1.5f}, 6.0f, 1.0f, capture, filter);
viewer.addReflectionProbe(probe);
viewer.applyNearestReflectionProbe(*visual, visualPosition);
```

Use `captureReflectionProbeCubemapCached`/`captureFilteredReflectionProbeCached`
when the same probe position is recomputed across frames (for example, while authoring
or scrubbing weather). Cache entries are keyed by all arguments (position, radius,
strength, and capture/filter settings), and their textures stay owned by the
renderer. `clearReflectionProbeCache()` deletes them, after which probes returned
by the cached calls are dangling. `selectReflectionProbeBlend(position, blend)`
fills `blend` with up to two probes and their normalized weights and returns false
when no probe influences the position; `applyNearestReflectionProbe` binds the
primary probe of that blend. `applyReflectionProbeBlend(visual, position)` applies
the specular lighting of both selected probes, each with its own box projection,
and the primary probe's diffuse irradiance. The blend is useful for debug overlays.

Authored scene sidecars can ship next to imported assets and describe reflection
probes, environment/background settings, and weather. For a scene file
`scene.glb` the loaders look for `scene.glb.rayrai_probes.json` (or
`.rayrai_environment.json` / `.rayrai_weather.json`), then
`scene.rayrai_probes.json` in the same directory; a path that already ends in
`.json` is read directly. Each sidecar type has a `load*` call that only
parses the file and an `apply*` call that loads it and applies it to the
renderer:

```cpp
// Reflection probe sidecar: probes plus selection/filter quality settings.
std::string probePath;
auto probes = raisin::RayraiWindow::loadReflectionProbeSidecar(
    sceneFile, /*settingsOut=*/nullptr, &probePath);
viewer.applyReflectionProbeSidecarQualitySettings(sceneFile);

// Environment sidecar: HDR, intensity, rotation, sky tint.
std::string envPath;
auto env = raisin::RayraiWindow::loadEnvironmentSidecar(sceneFile, &envPath);
viewer.applyEnvironmentSidecarSettings(sceneFile);

// Weather sidecar: preset/settings plus local fog volumes.
std::string wxPath;
auto wx = raisin::RayraiWindow::loadWeatherSidecar(sceneFile, &wxPath);
viewer.applyWeatherSidecarSettings(sceneFile);

// Authoring helper: serialize a weather setup next to the scene file.
raisin::RayraiWindow::writeWeatherSidecar(
    "/path/to/scene.rayrai_weather.json", weatherSettings, localFogVolumes);
```

When the sidecar supplies settings, `applyEnvironmentSidecarSettings` and
`applyReflectionProbeSidecarQualitySettings` go through
`setRenderQualitySettings` and therefore remove additional lights, so apply
them before adding or importing lights. `applyWeatherSidecarSettings` goes
through `setWeatherSettings` and keeps them.
`suggestReflectionProbePlacementFromSceneBounds()` is a non-mutating helper that
proposes probe positions from current scene AABBs; use it as a starting point when
authoring a sidecar by hand.

## Reflections, decals, irradiance volumes, and lightmaps

Beyond probes and IBL, rayrai supports projected decals for surface detail, and
irradiance volumes and authored lightmaps as cheap indirect-light alternatives:

- **Projected decals** (`addProjectedDecal`) — project a textured box onto
  any surface inside it; supports albedo / emission / normal / ORM slots,
  per-decal UV scaling, and distance fade.
- **Irradiance volumes** (`addIrradianceVolume`) — blanket a region with a
  constant indirect colour for authored interiors that need indirect light
  without a full GI bake.
- **Lightmaps** — populate `Material::lightmapMap` from an external bake
  tool and set `lightmapStrength` (default 0, which disables the map) to drive
  `92_lightmap_gi`-style authored interiors. Set `lightmapUsesUv2` when the
  bake uses the second UV channel.

Irradiance volumes and lightmaps are evaluated only by the full PBR program;
PBR meshes drawn by the compact program get neither. rayrai picks the program
from the GPU's fragment texture units; see the GPU capability tiers in
[PBR materials](./Materials.md). Projected decals are a post-process pass and are not drawn on
macOS or other GPUs limited to 16 fragment texture units; see
[Post-process effects](./PostProcess.md). Up to eight decals render per frame. Their albedo,
emission, normal and ORM maps share the texture units the post pass has left:
25 maps per frame on the GPUs that report 32 fragment texture units (the
NVIDIA, AMD and Intel OpenGL drivers), all 32 with 39 or more. Maps are
assigned in decal order; a map beyond the limit is not applied, but its decal
still draws with its color.

```cpp
// Projected sign / poster decal.
raisin::ProjectedDecal sign;
sign.center = glm::vec3(2.0f, 0.0f, 1.6f);
sign.halfExtents = glm::vec3(0.6f, 0.05f, 0.3f);
sign.color = glm::vec4(1.0f);
sign.albedoMap = posterTextureId;          // sRGB poster art
sign.emissionMap = emissiveTextureId;      // optional glow
sign.emissionEnergy = 1.5f;
sign.albedoMix = 1.0f;
sign.distanceFadeEnabled = true;
sign.distanceFadeBegin = 12.0f;
sign.distanceFadeLength = 4.0f;
viewer.addProjectedDecal(sign);

// Interior indirect light volume covering a room.
raisin::IrradianceVolume room;
room.center = glm::vec3(0.0f, 0.0f, 1.5f);
room.halfExtents = glm::vec3(4.0f, 4.0f, 1.7f);
room.color = glm::vec3(0.32f, 0.30f, 0.28f);
room.strength = 0.85f;
room.edgeFade = 0.22f;
viewer.addIrradianceVolume(room);

// Lightmap-driven authored interior.
auto floor = raisin::Material::pbr("floor", glm::vec4(1.0f),
                                   /*metallic=*/0.0f, /*roughness=*/0.55f);
floor.albedoMap = floorAlbedoMapId;
floor.lightmapMap = floorLightmapBakeId;
floor.lightmapStrength = 1.0f;             // 0 (the default) ignores the map
floor.lightmapUsesUv2 = true;              // bake uses the second UV channel
floorVisual->setMaterialOverride(floor);
```

<table>
<thead>
<tr>
<th>Reflection probe</th>
<th>Projected decals</th>
</tr>
</thead>
<tbody>
<tr>
<td>

![Room with reflection probe applied to glossy surfaces](../../../rsc/docs/image/rayrai/showcase/12_reflection_probe_room.png)

</td>
<td>

![Decals projected onto multiple surfaces](../../../rsc/docs/image/rayrai/showcase/91_projected_decals.png)

</td>
</tr>
<tr>
<td>Irradiance volumes</td>
<td>Lightmap GI</td>
</tr>
<tr>
<td>

![Authored irradiance volumes filling indirect light](../../../rsc/docs/image/rayrai/showcase/93_irradiance_volumes.png)

</td>
<td>

![Lightmap-driven GI on authored scenes](../../../rsc/docs/image/rayrai/showcase/92_lightmap_gi.png)

</td>
</tr>
</tbody>
</table>

## Sky visibility and baked diffuse light

Two optional world-space grids add spatial variation to indirect light, for
example under a forest canopy. Both hold static data that the application
bakes offline; rayrai only samples them. Upload them on the rendering thread
with the renderer's GL context current. The data is copied.

```cpp
// Scalar sky visibility: 1 = open sky, 0 = fully occluded.
raisin::SkyVisibilityGrid sky;
sky.dimensions = {41, 51, 21};
sky.minimum = {-40.0f, -50.0f, -4.0f};  // centres of the outermost samples
sky.maximum = {40.0f, 50.0f, 36.0f};
sky.values = visibility;                 // x fastest, then y, then z
viewer.setSkyVisibilityGrid(sky, /*strength=*/0.65f, /*edgeFadeMeters=*/2.0f);

// Diffuse irradiance as first-order spherical harmonics per probe.
raisin::BakedIrradianceGrid bounce;
bounce.dimensions = {17, 21, 9};
bounce.minimum = {-40.0f, -50.0f, -4.0f};
bounce.maximum = {40.0f, 50.0f, 28.0f};
bounce.probes = probes;                  // one IrradianceProbe per sample
viewer.setBakedIrradianceGrid(bounce, /*strength=*/1.0f);

viewer.clearSkyVisibilityGrid();
viewer.clearBakedIrradianceGrid();
```

The sky-visibility grid attenuates only environment lighting (the environment
map or the procedural fallback, diffuse and specular) on PBR and instanced PBR
materials. Direct light, the `mainLightAmbient` floor, lightmaps, irradiance
volumes, and the baked grid keep their own visibility. It is sampled per
vertex, so coarse meshes interpolate it across each triangle. Its strength
range is 0-1.

The baked grid adds light reflected from surrounding surfaces on top of the
environment term. Each `IrradianceProbe` stores, per RGB channel, the
constant and x/y/z coefficients of cosine-convolved irradiance divided by pi,
in linear scene units before exposure; `raisin::accumulateIrradiance` and
`raisin::deringIrradiance` in `rayrai/BakedIrradiance.hpp` help build them.
It respects material AO and metallic, scales with `Material::iblStrength`,
and lights the back of thin foliage through `foliageTransmissionColor` and
`foliageTransmissionStrength` when `foliageTwoSidedLighting` is on. Its
strength range is 0-4.

Outside its bounds each grid has no effect; `edgeFadeMeters` fades it in at
the boundary. Each axis needs 2-256 samples and a grid holds at most 2,097,152
samples. Unlike the resource-creation calls, the setters throw
`std::invalid_argument` for invalid data or a grid larger than the GPU
texture limit, and `std::runtime_error` when no GL context is current or no
texture unit is free. Moving geometry or changing the lighting requires a new
bake. `captureBakedIrradianceGrid(minimum, maximum, dimensions, faceResolution,
overrides, captureVisibility)` captures a grid from the current scene; with
`captureVisibility` it also records coarse distances around each probe, which
keep light from leaking through walls between probes. A capture leaves out the
installed baked grid and any published runtime bounce (below), so neither is counted
twice.


## Runtime diffuse bounce

Set `AdditionalLight::runtimeIrradianceRadius` on one local fixture, then
submit it with `addAdditionalLight()` or `updateAdditionalLight()`. Rayrai
advances a two-by-two-by-two probe grid one cubemap face per render. It
subtracts a capture without the fixture to isolate the fixture’s contribution
and publishes all eight probes together. When the fixture changes during a
capture, the capture finishes with the fixture as it was when it started, is
published, and the next capture starts from the newest state, so a fixture that
moves or flickers every frame still gets a lagging, updating bounce. A grid is
removed at once when the fixture leaves it, becomes another light (for example
after `clearAdditionalLights()`), or switches its diffuse light off. A capture face
that fails is retried after a growing delay. The grid adds to static irradiance
and needs no cache file or external renderer.

![Live red bounce on a grey crate](../../../rsc/docs/image/rayrai/showcase/runtime-irradiance.webp)

#include "rayrai_quality_scene.hpp"
#include "rayrai/Water.hpp"

namespace {

using namespace quality_scene;

void gardens(Scene& scene, char* binary) {
  for (bool trees : {true, false}) {
    const std::string name = trees ? "Date palms" : "Ferns";
    const auto path = exampleRscPath(binary, trees ? "rayrai/showcase/date_palm.glb" : "forest/fern_02/model.gltf");
    auto plants = scene.viewer.addInstancedVisuals(name, raisim::Shape::Mesh, Vec(1.f), glm::vec4(1.f),
        glm::vec4(.67f, .79f, .38f, 1.f), path, true);
    std::vector<raisin::InstancedVisuals::InstanceSpec> instances;
    for (float side : {-1.f, 1.f}) {
      for (int i = 0; i < (trees ? 10 : 75); ++i) {
        raisin::InstancedVisuals::InstanceSpec plant;
        const float angle = side * i * 1.48f;
        plant.position = {side * ((trees ? 5.f : 3.97f) + .23f * std::sin(angle)),
                          -4.f + i * (trees ? 3.f : .35f), .16f};
        const auto q = trees ? gltfOrientation(angle) : glm::angleAxis(angle, kUp);
        plant.orientation = {q.w, q.x, q.y, q.z};
        plant.scale = Vec((trees ? .89f : 1.9f) * (1.f + .14f * std::sin(3.f * angle)));
        plant.colorWeight = .25f * (1.f + std::sin(angle));
        instances.push_back(plant);
      }
    }
    plants->addInstances(instances);
  }
}

void weatherStone(auto& q) {
  if constexpr (requires { q.surfaceVariation; }) {
    q.surfaceVariation = .88f;
    q.surfaceDust = .16f;
    q.surfaceStaining = .92f;
    q.surfaceWaterline = .06f;
    q.surfaceFeatureSize = 1.75f;
  }
}

void arcade(Scene& scene, char* binary) {
  const auto sandstone = [](int i) {
    const float warmth = .5f + .5f * std::sin(i * 73.31f);
    return paint(glm::mix(Vec{.57f, .49f, .39f}, Vec{.85f, .69f, .51f}, warmth), .02f,
                 .62f + .18f * warmth);
  };
  const auto stone = paint({.84f, .61f, .42f}, .02f, .75f);
  const auto pale = paint({.88f, .81f, .69f}, .01f, .64f);
  const auto clay = paint({.57f, .165f, .074f}, .01f, .72f);
  const auto bronze = paint({.64f, .295f, .09f}, .72f, .31f);
  const auto teal = paint({.032f, .18f, .15f}, .15f, .28f);
  const auto warm = glow({1.f, .46f, .115f}, 2.85f);
  auto columns = scene.viewer.addInstancedVisuals("Colonnade", raisim::Shape::Mesh, Vec(1.f),
      glm::vec4(1.f), glm::vec4(1.f), exampleRscPath(binary, "rayrai/showcase/corinthian.glb"), true);
  std::vector<raisin::InstancedVisuals::InstanceSpec> pillars;
  const auto base = raisin::beveledBox({.74f, .74f, .23f}, .032f);
  const auto rib = raisin::beveledCylinder(.012f, .42f, .002f, 2, 12);
  const auto slab = raisin::beveledBox({1.91f, .992f, .18f}, .012f);
  const auto trim = raisin::beveledBox({.043f, .982f, .014f}, .005f);
  const auto edge = raisin::beveledBox({.28f, .991f, .16f}, .018f);
  constexpr int count = 32;
  constexpr float radius = 2.28f;
  const auto block = raisin::beveledBox({.484f, .54f, .253f}, .015f);
  scene.box({0, 7, -.78f}, {8, 34, .2f}, teal);
  for (float side : {-1.f, 1.f}) {
    scene.box({side * 2.58f, 7, -.32f}, {2.18f, 34, .86f}, teal);
    for (int i = -8; i < 24; ++i) {
      scene.mesh(slab, {side * 2.72f, i + .5f, .186f}, sandstone(2 * i + (side > 0.f)));
      for (float x : {1.83f, 1.92f}) scene.mesh(trim, {side * x, i + .5f, .274f}, bronze);
      scene.mesh(edge, {side * 1.62f, i + .5f, .203f}, pale);
    }
    scene.box({side * radius, 8, 3.16f}, {.64f, 20.5f, .23f}, clay);
    scene.box({side * radius, 8, 3.32f}, {.7f, 20.5f, .09f}, stone);
    scene.box({side * 6.f, 7.f, 1.1f}, {.3f, 30.f, 2.4f}, clay);
    scene.box({side * 4.8f, 8, .05f}, {2.4f, 28.f, .28f}, clay);
  }
  for (int i = 0; i <= 5; ++i) {
    const float y = i * 4.f - 2.f;
    for (float side : {-1.f, 1.f}) {
      const float x = side * radius;
      raisin::InstancedVisuals::InstanceSpec column;
      column.position = {x, y, .35f};
      const auto q = gltfOrientation();
      column.orientation = {q.w, q.x, q.y, q.z};
      column.scale = Vec(1.f);
      pillars.push_back(column);
      scene.mesh(base, {x, y, .313f}, stone);
      if (i != 5) {
        scene.mesh(base, {x, y + 2, .391f}, clay);
        Window::AdditionalLight lamp;
        lamp.type = raisin::LightType::POINT;
        lamp.position = {x, y + 2, .77f};
        lamp.diffuse = {3.8f, 1.37f, .32f};
        lamp.specular = lamp.diffuse * .62f;
        lamp.quadratic = 2.6f;
        lamp.radius = .24f;
        lamp.castsShadows = false;
        scene.panels.push_back(lamp);
        scene.disk({x, y + 2, .77f}, .18f, .44f, warm, .024f);
        for (int j = 0; j < 8; ++j) {
          const float a = kTau * j / 8.f;
          scene.mesh(rib, {x + .186f * std::cos(a), y + 2 + .186f * std::sin(a), .765f}, bronze);
        }
        scene.disk({x, y + 2, 1.046f}, .148f, .07f, bronze, .027f);
        scene.disk({x, y + 2, 1.f}, .23f, .075f, bronze, .023f);
        scene.disk({x, y + 2, .542f}, .23f, .075f, bronze, .023f);
      }
    }
    for (int j = 0; j < count; ++j) {
      const float a = .5f * kTau * (j + .5f) / count;
      const Vec center{radius * std::cos(a), y, 3.18f + radius * std::sin(a)};
      rotate(scene.mesh(block, center, j % 4 ? clay : stone), -a, {0, 1, 0});
    }
  }
  columns->addInstances(pillars);
  scene.box({0, 22.f, 2.8f}, {20.f, .55f, 6.f}, teal);
  for (int i = -33; i <= 33; ++i)
    scene.box({.23f * i, 21.65f, 2.8f}, {.055f, .27f, 5.94f}, bronze);
  scene.box({0, 19.4f, .04f}, {8, 2.4f, .47f}, pale);
  scene.disk({0, 18.84f, .48f}, 1.21f, .46f, clay, .05f);
  scene.model(binary, "rayrai/showcase/athena.glb", {0, 18.84f, .71f});
  scene.light({-1.6f, 16.5f, 4.2f}, {0, 18.84f, 2.3f}, {1.6f, 2.2f}, {4.2f, 3.35f, 2.1f});
}

}  // namespace

int main(int argc, char** argv) {
  return run(argc, argv, "Arcade | Reflections on water", [&](Scene& s, raisim::World&) {
    s.viewer.setEnvironmentPreset(raisin::EnvironmentPreset::Outdoor, {0, 6, 1}, 10.f);
    auto q = s.viewer.getRenderQualitySettings();
    q.mainLightDirection = {.74f, -.62f, -.31f};
    q.mainLightDiffuse = {4.5f, 2.35f, .96f};
    q.mainLightAmbient = {.062f, .09f, .155f};
    q.shadowOrthoHalfSize = 15.f;
    q.shadowCenterOffset = 11.f;
    q.shadowResolution = 4096;
    q.pbrExposure = .77f;
    q.colorMode = raisin::ViewerColorMode::AcesApprox;
    q.pbrEnvironmentIntensity = .26f;
    q.environmentBackgroundTint = {.42f, .71f, .94f};
    q.fogDensity = .013f;
    q.fogColorOverrideEnabled = true;
    q.fogColor = {.88f, .54f, .28f};
    q.contactShadowsEnabled = true;
    q.bloomEnabled = true;
    q.bloomStrength = .16f;
    q.viewerVignetteStrength = .17f;
    weatherStone(q);
    q.waterScreenSpaceReflections = true;
    s.viewer.setRenderQualitySettings(q);

    arcade(s, argv[0]);
    gardens(s, argv[0]);
    auto water = raisin::defaultWaterBody(raisin::WaterPreset::CalmLake);
    water.shape = raisin::WaterBodyShape::Rectangle;
    water.center = {0, 5, 0};
    water.halfExtents = {1.58f, 14.f};
    water.depth = .68f;
    water.absorption = {.94f, .27f, .42f};
    water.scattering = {.01f, .045f, .03f};
    water.rippleStrength = .12f;
    water.roughness = .025f;
    water.shorelineFoamDepth = 0;
    water.crestFoamStrength = 0;
    raisin::WaterWaveSpectrum waves;
    waves.seed = 13;
    waves.waveCount = 8;
    waves.minWavelength = .32f;
    waves.maxWavelength = 1.9f;
    waves.minAmplitude = .0008f;
    waves.maxAmplitude = .004f;
    water.waves = raisin::generateGerstnerWaves(waves);
    s.viewer.setWaterBody("Reflecting pool", water);
    return [&s](float t, float dt) {
      s.viewer.advanceWaterTime(dt);
      const float a = kTau * t / 10.f;
      const Vec eye{.54f * std::sin(a), -5.85f - .84f * std::cos(a), 1.18f};
      return raisin::CameraShot{eye, {0, 6, 1.82f}, 52.f};
    };
  });
}

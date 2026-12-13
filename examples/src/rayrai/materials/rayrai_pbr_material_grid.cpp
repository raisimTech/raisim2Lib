#include "rayrai/BeveledMesh.hpp"
#include "rayrai/CameraRig.hpp"
#include "rayrai/PngWriter.hpp"
#include "rayrai/ProgressiveCapture.hpp"
#include "rayrai/RoboticsMaterials.hpp"
#include <cmath>
#include <string>
#include <memory>

#include "example_resources.hpp"
#include "raisim/World.hpp"
#include "rayrai/PhysicsSnapshot.hpp"
#include "rayrai/example_common.hpp"
#include "rayrai_example_compat.hpp"

int main(int argc, char* argv[]) {
  bool khronos = false, orbit = false, worn = false;
  std::string still;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--khronos") khronos = true;
    if (arg == "--orbit") orbit = true;
    if (arg == "--worn") worn = true;
    if (arg == "--still" && i + 1 < argc) still = argv[++i];
  }
  ExampleApp app;
  if (!app.init("rayrai_pbr_material_grid", 1280, 720)) return -1;

  auto world = std::make_shared<raisim::World>();
  world->addGround();

  // The renderer owns an empty world; physics reaches it only through copied snapshots.
  raisin::PhysicsSnapshotCapture snapshotCapture;
  auto viewer = std::make_shared<raisin::RayraiWindow>(std::make_shared<raisim::World>(), 1280, 720);
  viewer->setRenderQualitySettings(raisin::RayraiWindow::defaultRenderQualitySettings(raisin::RayraiWindow::RenderQualityPreset::High));
  raisim_examples::setRayraiBackgroundColorRgb255(*viewer, {24, 26, 30, 255});
  viewer->setFogDensity(0.0f);
  viewer->setShadowOrtho(8.0f, 0.1f, 30.0f);
  viewer->setShadowCenterOffset(3.0f);

  raisim_examples::addRayraiPbrSceneLights(*viewer);

  viewer->setAsyncMeshLoadingEnabled(false);
  auto finishes = std::make_unique<raisin::RoboticsMaterials>();
  std::shared_ptr<raisin::Visuals> spheres;
  auto& camera = viewer->getCamera();
  if (khronos) {
    // Khronos glTF Sample Assets: MetalRoughSpheres.
    // The model contains a grid of spheres spanning metallic and roughness values.
    const std::string spheresPath = exampleRscPath(argv[0], "rayrai/pbr/MetalRoughSpheres/glTF/MetalRoughSpheres.gltf");
    spheres = viewer->addVisualMesh("metal_rough_spheres", spheresPath, 0.75, 0.75, 0.75, 1.0f, 1.0f, 1.0f, 1.0f);
    spheres->setPosition(0.0, 0.0, 1.0);
    spheres->setOrientation(0.7071068, 0.0, 0.0, 0.7071068);
    spheres->setDetectable(true);

    viewer->getCamera().position = {3.5f, -5.0f, 2.8f};
    viewer->getCamera().yaw = 126.0f;
    viewer->getCamera().pitch = -26.0f;
  } else {
    viewer->setEnvironmentPreset(raisin::EnvironmentPreset::StudioLight, {0.f, 0.f, .25f}, 1.8f);
    auto mesh = raisin::beveledBox({.76f, .76f, .42f}, .065f, 6);
    for (int i = 0; i < 9; ++i) {
      auto part = viewer->addVisualCustomMesh("finish" + std::to_string(i), mesh, glm::vec4(1.f), false);
      const raisin::SurfaceWear wear{.78f, .92f, .72f, .84f, unsigned(i + 1)};
      part->setMaterialOverride(finishes->material(static_cast<raisin::Finish>(i), worn ? wear : raisin::SurfaceWear{}));
      part->setPosition(.87 * (i % 3 - 1), .87 * (1 - i / 3), .21);
      part->setDetectable(true);
    }
    raisin::CameraPath::turntable({0.f, 0.f, .14f}, 4.9f, 41.f, -.217f, 32.f).apply(camera);
  }

  int result = 0;
  while (!app.quit) {
    app.processEvents();
    if (app.quit) break;

    world->integrate();
    // CPU-only copy immediately after physics; apply on the thread owning the GL context.
    const auto snapshot = snapshotCapture.capture(*world);
    const double t = world->getWorldTime();
    const double a = 0.15 * t;
    if (spheres) spheres->setOrientation(std::cos(a), 0.0, 0.0, std::sin(a));
    if (orbit) raisin::CameraPath::turntable({0.f, 0.f, .18f}, 5.2f, 38.f, float(t * .1 - .217), 34.f).apply(camera);

    viewer->applyPhysicsSnapshot(snapshot);

    if (!still.empty()) {
      camera.update(false);
      camera.ensureRenderTargets(1280, 720);
      raisin::ProgressiveCapture capture;
      for (int sample = 0; sample < 48; ++sample) capture.step(*viewer, camera, .055f);
      if (!raisin::writeRgbaPng(still, 1280, 720, capture.rgba().data())) result = 1;
      break;
    }

    app.beginFrame();
    app.renderViewer(*viewer);
    app.endFrame();
  }

  spheres.reset();
  viewer.reset();
  finishes.reset();
  app.shutdown();
  return result;
}

#include "rayrai/BeveledMesh.hpp"
#include "rayrai/CameraRig.hpp"
#include "rayrai/RoboticsMaterials.hpp"
#include <cmath>
#include <memory>
#include <string>

#include "example_resources.hpp"
#include "raisim/World.hpp"
#include "rayrai/PhysicsSnapshot.hpp"
#include "rayrai/example_common.hpp"
#include "rayrai_example_compat.hpp"

int main(int argc, char* argv[]) {
  ExampleApp app;
  if (!app.init("rayrai_example_visuals", 1280, 720)) return -1;

  auto world = std::make_shared<raisim::World>();
  world->addGround();

  // The renderer owns an empty world; physics reaches it only through copied snapshots.
  raisin::PhysicsSnapshotCapture snapshotCapture;
  auto viewer = std::make_shared<raisin::RayraiWindow>(std::make_shared<raisim::World>(), 1280, 720);
  viewer->setRenderQualityPreset(raisin::RenderQualityPreset::High);
  viewer->setEnvironmentPreset(raisin::EnvironmentPreset::StudioDark, {0.f, 0.f, .3f}, 1.6f);
  raisin::CameraShot{{.45f, 3.8f, 1.65f}, {0.f, 0.f, .35f}, 35.f}.apply(viewer->getCamera());
  auto finishes = std::make_unique<raisin::RoboticsMaterials>();

  auto vizSphere = viewer->addVisualSphere("viz_sphere", 0.25, 0.2f, 0.8f, 0.3f, 0.9f);
  vizSphere->setPosition(-1.25, -.30, .41);

  auto vizBox = viewer->addVisualCustomMesh("viz_box",
      raisin::beveledBox({.78f, .56f, .42f}, .044f), glm::vec4(1.f), false);
  vizBox->setPosition(-.57, .52, .21);
  vizBox->setMaterialOverride(finishes->material(raisin::Finish::PaintedMetal, {.25f, .7f, .35f, .25f, 17}));
  vizBox->setDetectable(true);

  auto vizCylinder = viewer->addVisualCustomMesh("viz_cylinder",
      raisin::beveledCylinder(.33f, .54f, .028f), glm::vec4(1.f), false);
  vizCylinder->setPosition(.57, .52, .27);
  vizCylinder->setMaterialOverride(finishes->material(raisin::Finish::BrushedSteel));
  vizCylinder->setDetectable(true);

  auto vizCapsule = viewer->addVisualCapsule("viz_capsule", 0.2, 0.2, 0.7f, 0.4f, 0.9f, 0.7f);
  vizCapsule->setPosition(1.29, -.27, .30);

  const std::string monkeyFile = exampleRscPath(argv[0], "monkey/monkey.obj");
  auto vizMesh = viewer->addVisualMesh("viz_mesh", monkeyFile, .42, .42, .42, 0.8f, 0.8f, 0.9f, 1.0f);
  vizMesh->setPosition(0., -.76, .5);

  while (!app.quit) {
    app.processEvents();
    if (app.quit) break;

    world->integrate();
    // CPU-only copy immediately after physics; apply on the thread owning the GL context.
    const auto snapshot = snapshotCapture.capture(*world);
    const double t = snapshot->simTime;

    if (vizSphere) {
      vizSphere->setPosition(-1.25, -.30, .41 + 0.15 * std::sin(t * 2.0));
    }
    if (vizMesh) {
      vizMesh->setOrientation(std::cos(t * 0.5), 0.0, 0.0, std::sin(t * 0.5));
    }

    viewer->applyPhysicsSnapshot(snapshot);

    app.beginFrame();
    app.renderViewer(*viewer);
    app.endFrame();
  }

  viewer.reset();
  finishes.reset();
  app.shutdown();
  return 0;
}

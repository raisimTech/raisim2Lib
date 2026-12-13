#include "rayrai/CameraRig.hpp"
#include <memory>
#include <string>

#include "example_resources.hpp"
#include "raisim/World.hpp"
#include "rayrai/PhysicsSnapshot.hpp"
#include "rayrai/example_common.hpp"
#include "rayrai_example_compat.hpp"

int main(int argc, char* argv[]) {
  ExampleApp app;
  if (!app.init("rayrai_basic_scene", 1280, 720)) return -1;

  auto world = std::make_shared<raisim::World>();
  world->addGround();

  const std::string urdfPath = exampleRscPath(argv[0], "go1/go1.urdf");
  raisim::ArticulatedSystemOption options;
  options.convexifyCollisionMeshes = true;
  auto robot = world->addArticulatedSystem(urdfPath, "", {}, raisim::CollisionGroup(1), raisim::CollisionGroup(-1), options);
  if (robot) {
    robot->setGeneralizedCoordinate({0, 0, 0.34, 1.0, 0.0, 0.0, 0.0, 0, 0.67, -1.3, 0, 0.67, -1.3, 0, 0.67, -1.3, 0, 0.67, -1.3});
    Eigen::VectorXd kp = Eigen::VectorXd::Zero(robot->getDOF());
    Eigen::VectorXd kd = kp;
    kp.tail(12).setConstant(85.);
    kd.tail(12).setConstant(2.5);
    robot->setPdGains(kp, kd);
    robot->setPdTarget(robot->getGeneralizedCoordinate().e(), Eigen::VectorXd::Zero(robot->getDOF()));
  }

  // The renderer owns an empty world; physics reaches it only through copied snapshots.
  raisin::PhysicsSnapshotCapture snapshotCapture;
  auto viewer = std::make_shared<raisin::RayraiWindow>(std::make_shared<raisim::World>(), 1280, 720);
  viewer->setRenderQualityPreset(raisin::RenderQualityPreset::High);
  viewer->setEnvironmentPreset(raisin::EnvironmentPreset::StudioDark, {0.f, 0.f, .23f}, .55f);
  raisin::CameraShot{{.98f, .94f, .55f}, {0.f, 0.f, .21f}, 31.f}.apply(viewer->getCamera());

  while (!app.quit) {
    app.processEvents();

    world->integrate();
    // With separate threads, integrate() and capture() share the physics lock. Release it
    // before handing this immutable snapshot to the renderer. applyPhysicsSnapshot() and
    // rendering use only the window lock on the thread owning the GL context.
    const auto snapshot = snapshotCapture.capture(*world);

    viewer->applyPhysicsSnapshot(snapshot);

    app.beginFrame();
    app.renderViewer(*viewer);
    app.endFrame();
  }

  viewer.reset();
  app.shutdown();
  return 0;
}

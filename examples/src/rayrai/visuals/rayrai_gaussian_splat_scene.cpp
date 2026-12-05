// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
// A Gaussian-splat scene among physics bodies, seen by the viewer and by a robot's RGB, depth and
// segmentation cameras that orbit it. Its splats also collide: a ball dropped on it lands on the
// captured box.
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <utility>

#include "gaussian_splat_cameras.hpp"
#include "raisim/World.hpp"
#include "rayrai/GaussianSplatCloud.hpp"
#include "rayrai/GaussianSplatCollision.hpp"
#include "rayrai/GaussianSplatScene.hpp"
#include "rayrai/example_common.hpp"
#include "rayrai_example_compat.hpp"
#include "rayrai_example_utils.hpp"

namespace {
// A captured scene to show instead of the procedural one: an Inria 3DGS .ply, a compressed .ply,
// an .spz or a .splat file, e.g. "/home/me/scenes/garden.ply". Empty draws the procedural scene.
constexpr const char* kSplatFile = "";

bool loadSplats(raisin::GaussianSplatCloud& cloud, raisin::GaussianSplatPose& pose) {
  if (std::string(kSplatFile).empty()) {
    cloud = raisin::makeProceduralGaussianSplatCloud(200000, 3, 7);
    pose.position = {0.f, 0.f, 0.45f};
    return true;
  }
  std::string error;
  if (!raisin::readGaussianSplatFile(kSplatFile, cloud, &error)) {
    std::cerr << "Cannot read the Gaussian-splat file " << kSplatFile << ": " << error << '\n';
    return false;
  }
  pose.rotation = raisin::gaussianSplatYDownToZUp();
  return true;
}

int run(ExampleApp& app) {
  raisin::GaussianSplatCloud cloud;
  raisin::GaussianSplatPose pose;
  if (!loadSplats(cloud, pose)) return 1;
  const size_t splats = cloud.count;

  auto world = std::make_shared<raisim::World>();
  world->addGround()->setAppearance("0.36,0.4,0.36,1.0");
  auto* box = world->addBox(0.6, 0.6, 0.6, 1.0);
  box->setBodyType(raisim::BodyType::STATIC);
  box->setPosition(0.0, 1.6, 0.3);
  box->setAppearance("0.9,0.3,0.15,1.0");
  auto* sphere = world->addSphere(0.35, 1.0);
  sphere->setBodyType(raisim::BodyType::STATIC);
  sphere->setPosition(0.0, -1.6, 0.35);
  sphere->setAppearance("0.2,0.5,0.95,1.0");
  // The splats' solid voxels, hidden from rendering, as a static voxel map (raisim::MESH would make
  // a triangle mesh instead).
  raisin::addGaussianSplatCollision(*world, cloud, pose, raisim::VOXELMAP);
  auto* ball = world->addSphere(0.12, 1.0);
  ball->setAppearance("0.95,0.8,0.2,1.0");
  double nextDrop = 0.0;

  raisin::RayraiWindow viewer(world, 1280, 720);
  viewer.setRenderQualitySettings(raisin::RayraiWindow::defaultRenderQualitySettings(
      raisin::RayraiWindow::RenderQualityPreset::Balanced));
  raisim_examples::setRayraiBackgroundColorRgb255(viewer, {150, 175, 205, 255});
  auto& camera = viewer.getCamera();
  camera.position = {5.5f, 3.5f, 3.0f};
  camera.yaw = -147.0f;
  camera.pitch = -25.0f;

  raisin::GaussianSplatSceneOptions options;
  options.segmentationIds = glm::ivec3(100, 0, world->addSegmentationClass("splat scene"));
  viewer.addGaussianSplatScene(std::move(cloud), pose, options);
  gaussian_splat_example::OrbitingCameras cameras(*world, viewer, {});

  while (!app.quit) {
    app.processEvents();
    if (app.quit) break;
    cameras.beforeStep();
    if (world->getWorldTime() >= nextDrop) {
      ball->setPosition(-0.75, 0.05, 2.0);
      ball->setVelocity(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
      nextDrop += 3.0;
    }
    world->integrate();
    cameras.render();

    app.beginFrame();
    app.renderViewer(viewer);
    cameras.showPanel(splats, "");
    app.endFrame();
  }
  return 0;
}
}  // namespace

int main() {
  ExampleApp app;
  if (!app.init("Rayrai Gaussian Splat Scene", 1280, 720)) return 1;
  ImGui::GetIO().IniFilename = nullptr;
  int result = 0;
  try {
    result = run(app);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    result = 1;
  }
  app.shutdown();
  return result;
}

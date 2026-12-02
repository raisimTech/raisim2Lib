// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
// ANYmal C on a captured patio: a 661k-splat Gaussian-splat scan drawn around simulated bodies and
// turned into collision voxels, so the robot stands on the scanned floor and dropped bodies land on
// the scanned furniture. Robot cameras orbiting the robot see the scan in RGB, depth and
// segmentation. Scan: "SA3D_R&D_XP47" by Stephane Agullo (https://sa3d.fr), CC BY 4.0; see
// rsc/gaussian_splats/apartment/ATTRIBUTION.md.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <utility>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "example_resources.hpp"
#include "gaussian_splat_cameras.hpp"
#include "raisim/World.hpp"
#include "rayrai/GaussianSplatCloud.hpp"
#include "rayrai/GaussianSplatCollision.hpp"
#include "rayrai/GaussianSplatScene.hpp"
#include "rayrai/example_common.hpp"
#include "rayrai_example_compat.hpp"
#include "rayrai_example_utils.hpp"

namespace {
constexpr double kDropPeriod = 6.0;

class StandingRobot {
 public:
  explicit StandingRobot(raisim::ArticulatedSystem* robot) : robot_(robot) {
    nominal_.resize(robot->getGeneralizedCoordinateDim());
    nominal_ << 0, 0, 0.54, 1, 0, 0, 0, 0.03, 0.4, -0.8, -0.03, 0.4, -0.8, 0.03, -0.4, 0.8, -0.03,
        -0.4, 0.8;
    robot->setGeneralizedCoordinate(nominal_);
    Eigen::VectorXd pGain = Eigen::VectorXd::Zero(robot->getDOF()), dGain = pGain;
    pGain.tail(12).setConstant(200.0);
    dGain.tail(12).setConstant(2.0);
    robot->setPdGains(pGain, dGain);
    zeroVelocity_ = Eigen::VectorXd::Zero(robot->getDOF());
  }

  void squat(double time) {
    Eigen::VectorXd target = nominal_;
    const double bend = 0.25 * std::sin(1.5 * time);
    for (int leg = 0; leg < 4; ++leg) {
      const double side = leg < 2 ? 1.0 : -1.0;
      target[8 + 3 * leg] += side * bend;
      target[9 + 3 * leg] -= side * 2.0 * bend;
    }
    robot_->setPdTarget(target, zeroVelocity_);
  }

 private:
  raisim::ArticulatedSystem* robot_;
  Eigen::VectorXd nominal_, zeroVelocity_;
};

int run(ExampleApp& app, char* argv0) {
  const std::string scan = exampleRscPath(argv0, "gaussian_splats/apartment/apartment.compressed.ply");
  raisin::GaussianSplatCloud cloud;
  std::string error;
  if (!raisin::readGaussianSplatFile(scan, cloud, &error)) {
    std::cerr << "Cannot read the Gaussian-splat file " << scan << ": " << error << '\n';
    return 1;
  }
  raisin::GaussianSplatPose pose;
  pose.rotation = raisin::gaussianSplatYDownToZUp();
  pose.position = {4.33f, 4.85f, 0.12f};
  const size_t splats = cloud.count;

  auto world = std::make_shared<raisim::World>();
  const auto* collision = raisin::addGaussianSplatCollision(*world, cloud, pose);
  StandingRobot robot(world->addArticulatedSystem(exampleRscPath(argv0, "anymal_c/urdf/anymal.urdf")));
  auto* box = world->addBox(0.3, 0.3, 0.3, 2.0);
  box->setAppearance("0.9,0.3,0.15,1.0");
  auto* ball = world->addSphere(0.15, 1.0);
  ball->setAppearance("0.2,0.5,0.95,1.0");
  int drops = 0;

  raisin::RayraiWindow viewer(world, 1280, 720);
  viewer.setRenderQualitySettings(raisin::RayraiWindow::defaultRenderQualitySettings(
      raisin::RayraiWindow::RenderQualityPreset::Balanced));
  raisim_examples::setRayraiBackgroundColorRgb255(viewer, {150, 175, 205, 255});
  viewer.getLight().direction = glm::normalize(glm::vec3(0.35f, 0.3f, -1.f));
  auto& camera = viewer.getCamera();
  camera.position = {-1.45f, -0.9f, 1.45f};
  camera.yaw = float(std::atan2(0.9, 1.45) * 180.0 / M_PI);
  camera.pitch = -30.0f;

  raisin::GaussianSplatSceneOptions options;
  options.segmentationIds = glm::ivec3(100, 0, world->addSegmentationClass("splat scene"));
  viewer.addGaussianSplatScene(std::move(cloud), pose, options);
  gaussian_splat_example::OrbitSettings orbit;
  orbit.radius = 1.5;
  orbit.height = 0.75;
  orbit.pitch = 0.3;
  orbit.nearColor = 0.5f;
  gaussian_splat_example::OrbitingCameras cameras(*world, viewer, orbit);
  const std::string note = "Scan: \"SA3D_R&D_XP47\" by Stephane Agullo (sa3d.fr), CC BY 4.0. " +
                           std::to_string(collision->getOccupiedCount()) +
                           " collision voxels of 2 cm from the splats.";

  using Clock = std::chrono::steady_clock;
  auto lastFrame = Clock::now();
  double simulationTarget = 0.0;
  while (!app.quit) {
    app.processEvents();
    if (app.quit) break;
    const auto now = Clock::now();
    simulationTarget += std::min(std::chrono::duration<double>(now - lastFrame).count(), 0.05);
    lastFrame = now;
    cameras.beforeStep();
    while (world->getWorldTime() + 0.5 * world->getTimeStep() < simulationTarget) {
      if (world->getWorldTime() >= kDropPeriod * drops) {
        const Eigen::Vector3d tumble = Eigen::Vector3d(0.3, 1.0, 0.2).normalized();
        box->setPosition(2.0, -0.5, 1.4);
        box->setOrientation(Eigen::Matrix3d(Eigen::AngleAxisd(0.3 * drops + 0.2, tumble)));
        box->setVelocity(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        ball->setPosition(1.35, 0.1, 1.6);
        ball->setVelocity(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        ++drops;
      }
      robot.squat(world->getWorldTime());
      world->integrate();
    }
    cameras.render();

    app.beginFrame();
    app.renderViewer(viewer);
    cameras.showPanel(splats, note);
    app.endFrame();
  }
  return 0;
}
}  // namespace

int main(int, char** argv) {
  ExampleApp app;
  if (!app.init("Rayrai Gaussian Splat Apartment", 1280, 720)) return 1;
  ImGui::GetIO().IniFilename = nullptr;
  int result = 0;
  try {
    result = run(app, argv[0]);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    result = 1;
  }
  app.shutdown();
  return result;
}

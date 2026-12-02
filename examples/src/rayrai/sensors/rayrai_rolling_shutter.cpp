// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
// A turning robot camera seen through a global and a rolling shutter: the rolling shutter reads the
// rows one after another while the camera turns, so vertical poles lean.
#include <cmath>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include "raisim/World.hpp"
#include "raisim/sensors/RGBSensor.hpp"
#include "rayrai/example_common.hpp"
#include "rayrai_example_compat.hpp"
#include "rayrai_example_utils.hpp"

namespace {
constexpr int kWidth = 480, kHeight = 320;
constexpr double kFov = 1.2;
constexpr int kPoles = 24;
constexpr double kPi = 3.14159265358979323846;

std::string rigUrdf() {
  const std::string camera = "<image width='480' height='320'/><clip near='0.05' far='50'/>";
  return "<robot name='rig'><link name='world'/><link name='head'><inertial><mass value='1'/>"
         "<inertia ixx='0.01' iyy='0.01' izz='0.01' ixy='0' ixz='0' iyz='0'/></inertial>"
         "<sensor name='global' type='rgb' update_rate='30'><camera horizontal_fov='1.2'>" +
         camera + "</camera></sensor>"
         "<sensor name='rolling' type='rgb' update_rate='30'><camera horizontal_fov='1.2'>" +
         camera +
         "<shutter type='rolling' readout_time='0.03' readout_direction='top_to_bottom'/></camera>"
         "</sensor></link><joint name='yaw' type='continuous'><origin xyz='0 0 1.2'/>"
         "<axis xyz='0 0 1'/><parent link='world'/><child link='head'/></joint></robot>";
}

template <class Sensor>
Sensor* sensorOf(raisim::ArticulatedSystem* robot, const char* name) {
  for (auto* set : robot->getSensorSets())
    if (auto* sensor = set->getSensor<Sensor>(name)) return sensor;
  throw std::runtime_error(std::string("the rig has no sensor ") + name);
}

void buildScene(raisim::World& world) {
  world.addGround()->setAppearance("0.4,0.43,0.45,1.0");
  for (int i = 0; i < kPoles; ++i) {
    const double angle = 2.0 * kPi * i / kPoles;
    auto* pole = world.addCylinder(0.06, 5.0, 1.0);
    pole->setBodyType(raisim::BodyType::STATIC);
    pole->setPosition(4.0 * std::cos(angle), 4.0 * std::sin(angle), 2.5);
    pole->setAppearance(i % 2 == 0 ? "0.95,0.85,0.2,1.0" : "0.15,0.45,0.9,1.0");
  }
}

void showImage(const char* title, unsigned int texture) {
  ImGui::TextUnformatted(title);
  const ImVec2 size =
      raisim_examples::fitToAspect(ImGui::GetContentRegionAvail(), float(kWidth) / kHeight);
  ImGui::Image((ImTextureID)(intptr_t)texture, size, ImVec2(0, 1), ImVec2(1, 0));
}

void run(ExampleApp& app) {
  auto world = std::make_shared<raisim::World>();
  world->setTimeStep(0.002);
  buildScene(*world);
  auto* rig = world->addArticulatedSystem(rigUrdf());
  auto* global = sensorOf<raisim::RGBCamera>(rig, "global");
  auto* rolling = sensorOf<raisim::RGBCamera>(rig, "rolling");

  raisin::RayraiWindow viewer(world, kWidth, kHeight);
  viewer.setRenderQualitySettings(raisin::RayraiWindow::defaultRenderQualitySettings(
      raisin::RayraiWindow::RenderQualityPreset::Balanced));
  raisim_examples::setRayraiBackgroundColorRgb255(viewer, {150, 175, 205, 255});
  viewer.setFogDensity(0.f);
  raisin::Camera globalView(*global), rollingView(*rolling);
  raisin::RayraiWindow::RenderOverrides overrides;
  overrides.drawCoordinateFrames = false;
  overrides.drawPointClouds = false;
  overrides.drawVisualizationObjects = false;
  overrides.drawWeatherEffects = false;

  const double focal = 0.5 * kWidth / std::tan(0.5 * kFov);
  float yawRate = 5.f;
  float readoutMs = 30.f;
  while (!app.quit) {
    app.processEvents();
    if (app.quit) break;
    rig->setGeneralizedVelocity({double(yawRate)});
    for (int step = 0; step < 8; ++step) world->integrate();
    viewer.renderWithExternalCamera(*global, globalView, overrides);
    viewer.renderWithExternalCamera(*rolling, rollingView, overrides);

    app.beginFrame();
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("Shutters", nullptr,
                 ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                     ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings);
    ImGui::SetNextItemWidth(260);
    ImGui::SliderFloat("Yaw rate", &yawRate, -8.f, 8.f, "%.1f rad/s");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(260);
    if (ImGui::SliderFloat("Readout time", &readoutMs, 0.f, 60.f, "%.0f ms")) {
      auto properties = rolling->getProperties();
      properties.shutter.readoutTime = 1e-3 * readoutMs;
      rolling->setProperties(properties);
    }
    ImGui::Text("A pole moves %.0f pixels across the image while the rolling shutter reads it "
                "from the top row to the bottom row (yaw rate x focal length %.0f px x readout "
                "time).",
                std::abs(yawRate) * focal * 1e-3 * readoutMs, focal);
    if (ImGui::BeginTable("Images", 2, ImGuiTableFlags_SizingStretchSame)) {
      ImGui::TableNextColumn();
      showImage("Global shutter: every row at the capture time", globalView.getFinalTexture());
      ImGui::TableNextColumn();
      showImage("Rolling shutter: row r at t + r / (H - 1) x readout time",
                rollingView.getFinalTexture());
      ImGui::EndTable();
    }
    ImGui::End();
    gl::glBindFramebuffer(gl::GL_FRAMEBUFFER, 0);
    int width = 0, height = 0;
    SDL_GL_GetDrawableSize(app.window, &width, &height);
    gl::glViewport(0, 0, width, height);
    gl::glClearColor(0.06f, 0.07f, 0.09f, 1.f);
    gl::glClear(gl::GL_COLOR_BUFFER_BIT);
    app.endFrame();
  }
}
}  // namespace

int main() {
  ExampleApp app;
  if (!app.init("Rayrai Rolling Shutter", 1300, 560)) return 1;
  ImGui::GetIO().IniFilename = nullptr;
  int result = 0;
  try {
    run(app);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    result = 1;
  }
  app.shutdown();
  return result;
}

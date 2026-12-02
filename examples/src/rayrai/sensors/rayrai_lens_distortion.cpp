// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
// One scene through three lenses: an ideal pinhole, an OpenCV plumb_bob (barrel) lens and an
// equidistant fisheye. RaiSim's CPU lens model projects the checkerboard corners on top.
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "raisim/World.hpp"
#include "raisim/sensors/RGBSensor.hpp"
#include "rayrai/example_common.hpp"
#include "rayrai_example_compat.hpp"
#include "rayrai_example_utils.hpp"

namespace {
constexpr int kWidth = 480, kHeight = 300;
constexpr double kPinholeFov = 1.5, kFisheyeFov = 2.8;
constexpr int kColumns = 24, kRows = 12;
constexpr double kSquare = 0.25, kWallX = 2.5;
const glm::vec3 kEye(0.f, 0.f, 1.5f);

using RgbProperties = raisim::RGBCamera::RGBCameraProperties;

struct LensView {
  std::string name;
  RgbProperties properties;
};

RgbProperties cameraProperties(double hFov) {
  RgbProperties properties;
  properties.width = kWidth;
  properties.height = kHeight;
  properties.clipNear = 0.05;
  properties.clipFar = 50.0;
  properties.hFOV = hFov;
  return properties;
}

std::vector<LensView> makeLenses() {
  std::vector<LensView> lenses;
  const RgbProperties pinhole = cameraProperties(kPinholeFov);
  lenses.push_back({"Ideal pinhole", pinhole});

  RgbProperties barrel = pinhole;
  const auto k = raisim::resolveCameraIntrinsics(pinhole.lens, kWidth, kHeight, kPinholeFov);
  barrel.lens.setOpenCvPinhole(k.fx, k.fy, k.cx, k.cy, {-0.3, 0.09, 0.001, -0.0005, 0.0});
  lenses.push_back({"plumb_bob (barrel)", barrel});

  RgbProperties fisheye = cameraProperties(kFisheyeFov);
  fisheye.lens.setModel("fisheye");
  const auto f = raisim::resolveCameraIntrinsics(fisheye.lens, kWidth, kHeight, kFisheyeFov);
  fisheye.lens.setOpenCvFisheye(f.fx, f.fy, f.cx, f.cy, 0.034, 0.0071, -0.0021, 0.0002);
  lenses.push_back({"Equidistant fisheye", fisheye});
  return lenses;
}

void buildScene(raisim::World& world) {
  world.addGround()->setAppearance("0.42,0.45,0.48,1.0");
  for (int column = 0; column < kColumns; ++column) {
    for (int row = 0; row < kRows; ++row) {
      auto* square = world.addBox(0.02, kSquare, kSquare, 1.0);
      square->setBodyType(raisim::BodyType::STATIC);
      square->setPosition(kWallX, (column - 0.5 * kColumns + 0.5) * kSquare, (row + 0.5) * kSquare);
      square->setAppearance((column + row) % 2 == 0 ? "0.92,0.92,0.9,1.0" : "0.08,0.08,0.1,1.0");
    }
  }
  auto* sphere = world.addSphere(0.4, 1.0);
  sphere->setBodyType(raisim::BodyType::STATIC);
  sphere->setPosition(1.3, -0.9, 0.4);
  sphere->setAppearance("0.9,0.25,0.15,1.0");
  auto* cylinder = world.addCylinder(0.25, 1.2, 1.0);
  cylinder->setBodyType(raisim::BodyType::STATIC);
  cylinder->setPosition(1.5, 1.0, 0.6);
  cylinder->setAppearance("0.2,0.55,0.95,1.0");
}

std::vector<glm::vec3> checkerboardCorners() {
  std::vector<glm::vec3> corners;
  for (int column = 1; column < kColumns; ++column)
    for (int row = 1; row < kRows; ++row)
      corners.emplace_back(kWallX - 0.01, (column - 0.5 * kColumns) * kSquare, row * kSquare);
  return corners;
}

void aim(raisin::Camera& camera) {
  camera.position = kEye;
  camera.front = {1.f, 0.f, 0.f};
  camera.up = camera.worldUp = {0.f, 0.f, 1.f};
  camera.right = glm::cross(camera.front, camera.up);
  camera.target = camera.position + camera.front;
}

std::string formatCoefficients(const std::vector<double>& coefficients) {
  if (coefficients.empty()) return "D = [] (no distortion)";
  std::string text = "D =";
  char value[32];
  for (const double c : coefficients) {
    std::snprintf(value, sizeof(value), " %.4g", c);
    text += value;
  }
  return text;
}

// Draws the corners where RaiSim's CPU lens model images them, over an image drawn at origin.
void drawProjections(const LensView& view, const raisin::Camera& camera,
                     const std::vector<glm::vec3>& corners, ImVec2 origin, ImVec2 size) {
  const auto& p = view.properties;
  const auto intrinsics = raisim::resolveCameraIntrinsics(p.lens, p.width, p.height, p.hFOV);
  const double maxAngle = raisim::fisheyeMaxRayAngle(p.hFOV);
  auto* drawList = ImGui::GetWindowDrawList();
  for (const auto& corner : corners) {
    const glm::vec3 d = corner - camera.position;
    const std::array<double, 3> ray = {glm::dot(camera.right, d), -glm::dot(camera.up, d),
                                       glm::dot(camera.front, d)};
    if (p.lens.isFisheye() && std::atan2(std::hypot(ray[0], ray[1]), ray[2]) > maxAngle) continue;
    double u = 0., v = 0.;
    if (!raisim::cameraRayToPixel(p.lens, intrinsics, ray, u, v)) continue;
    if (u < -0.5 || v < -0.5 || u > p.width - 0.5 || v > p.height - 0.5) continue;
    const ImVec2 point(origin.x + float((u + 0.5) / p.width) * size.x,
                       origin.y + float((v + 0.5) / p.height) * size.y);
    drawList->AddCircleFilled(point, 2.5f, IM_COL32(255, 60, 200, 255));
  }
}

void run(ExampleApp& app) {
  auto world = std::make_shared<raisim::World>();
  buildScene(*world);
  raisin::RayraiWindow viewer(world, kWidth, kHeight);
  viewer.setRenderQualitySettings(raisin::RayraiWindow::defaultRenderQualitySettings(
      raisin::RayraiWindow::RenderQualityPreset::Balanced));
  raisim_examples::setRayraiBackgroundColorRgb255(viewer, {150, 175, 205, 255});
  viewer.setFogDensity(0.f);

  const auto lenses = makeLenses();
  std::vector<std::unique_ptr<raisin::Camera>> cameras;
  for (const auto& lens : lenses) {
    cameras.push_back(std::make_unique<raisin::Camera>(lens.properties));
    aim(*cameras.back());
  }
  const auto corners = checkerboardCorners();
  raisin::RayraiWindow::RenderOverrides overrides;
  overrides.drawCoordinateFrames = false;
  overrides.drawPointClouds = false;
  overrides.drawVisualizationObjects = false;
  overrides.drawWeatherEffects = false;
  overrides.allowTemporalAa = false;
  overrides.allowViewerUpscale = false;
  overrides.allowViewerMsaa = false;

  bool showProjections = true;
  while (!app.quit) {
    app.processEvents();
    if (app.quit) break;
    for (auto& camera : cameras) viewer.renderWithExternalCamera(*camera, overrides);

    app.beginFrame();
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("Lenses", nullptr,
                 ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                     ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings);
    ImGui::TextUnformatted("One pose, three lenses, 480 x 300 each. The renderer remaps a pinhole "
                           "image through RaiSim's lens model.");
    ImGui::Checkbox("CPU projections", &showProjections);
    ImGui::SameLine();
    ImGui::TextUnformatted("(magenta: checkerboard corners projected by raisim::cameraRayToPixel)");
    if (ImGui::BeginTable("Images", 3, ImGuiTableFlags_SizingStretchSame)) {
      for (size_t i = 0; i < lenses.size(); ++i) {
        ImGui::TableNextColumn();
        const auto& lens = lenses[i];
        ImGui::TextUnformatted(lens.name.c_str());
        ImVec2 avail = ImGui::GetContentRegionAvail();
        avail.y -= 3.f * ImGui::GetTextLineHeightWithSpacing();
        const ImVec2 size = raisim_examples::fitToAspect(avail, float(kWidth) / kHeight);
        const ImVec2 origin = ImGui::GetCursorScreenPos();
        ImGui::Image((ImTextureID)(intptr_t)cameras[i]->getFinalTexture(), size, ImVec2(0, 1),
                     ImVec2(1, 0));
        if (showProjections) drawProjections(lens, *cameras[i], corners, origin, size);
        const auto& p = lens.properties;
        const auto k = raisim::cameraMatrix(p.lens, p.width, p.height, p.hFOV);
        ImGui::Text("model %s, hFOV %.2f rad", p.lens.distortionModel().c_str(), p.hFOV);
        ImGui::Text("K: fx %.1f fy %.1f cx %.1f cy %.1f", k[0], k[4], k[2], k[5]);
        const auto coefficients = raisim::cameraDistortionCoefficients(p.lens);
        ImGui::TextUnformatted(formatCoefficients(coefficients).c_str());
      }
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
  if (!app.init("Rayrai Lens Distortion", 1500, 520)) return 1;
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

// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
// Ideal depth next to an Intel RealSense D435 active-stereo depth camera on the same mount, looking
// at glass, a mirror, a dark box and objects that hide the background from the second imager.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "raisim/World.hpp"
#include "raisim/sensors/DepthSensor.hpp"
#include "rayrai/GlStateGuard.hpp"
#include "rayrai/TextureBindingCache.hpp"
#include "rayrai/example_common.hpp"
#include "rayrai_example_compat.hpp"
#include "rayrai_example_utils.hpp"

namespace {
using DepthProperties = raisim::DepthCamera::DepthCameraProperties;
constexpr float kNearColor = 0.2f, kFarColor = 4.0f;

// An RGBA8 image uploaded for ImGui, top row first.
class ImageTexture {
 public:
  ImageTexture() = default;
  ImageTexture(const ImageTexture&) = delete;
  ImageTexture& operator=(const ImageTexture&) = delete;
  ~ImageTexture() { raisin::deleteTextureAndInvalidateCache(texture_); }

  void upload(const std::vector<unsigned char>& rgba, int width, int height) {
    const raisin::ScopedPixelUnpackBufferZero unpackBuffer;
    const raisin::ScopedPixelStore alignment(gl::GL_UNPACK_ALIGNMENT, 1);
    const raisin::ScopedPixelStore rowLength(gl::GL_UNPACK_ROW_LENGTH, 0);
    const raisin::ScopedPixelStore skipRows(gl::GL_UNPACK_SKIP_ROWS, 0);
    const raisin::ScopedPixelStore skipPixels(gl::GL_UNPACK_SKIP_PIXELS, 0);
    gl::GLint binding = 0;
    gl::glGetIntegerv(gl::GL_TEXTURE_BINDING_2D, &binding);
    const bool created = texture_ == 0;
    if (created) gl::glGenTextures(1, &texture_);
    gl::glBindTexture(gl::GL_TEXTURE_2D, texture_);
    if (created || width != width_ || height != height_) {
      gl::glTexParameteri(gl::GL_TEXTURE_2D, gl::GL_TEXTURE_MIN_FILTER, gl::GL_NEAREST);
      gl::glTexParameteri(gl::GL_TEXTURE_2D, gl::GL_TEXTURE_MAG_FILTER, gl::GL_NEAREST);
      gl::glTexImage2D(gl::GL_TEXTURE_2D, 0, gl::GL_RGBA8, width, height, 0, gl::GL_RGBA,
                       gl::GL_UNSIGNED_BYTE, rgba.data());
      width_ = width;
      height_ = height;
    } else {
      gl::glTexSubImage2D(gl::GL_TEXTURE_2D, 0, 0, 0, width, height, gl::GL_RGBA,
                          gl::GL_UNSIGNED_BYTE, rgba.data());
    }
    gl::glBindTexture(gl::GL_TEXTURE_2D, static_cast<gl::GLuint>(binding));
  }

  unsigned int texture() const { return texture_; }

 private:
  unsigned int texture_ = 0;
  int width_ = 0, height_ = 0;
};

std::string rigUrdf() {
  const std::string camera = "<camera horizontal_fov='1.5'><image width='848' height='480'/>"
                             "<clip near='0.195' far='10'/></camera>";
  return "<robot name='rig'><link name='world'/><link name='head'><inertial><mass value='0.1'/>"
         "<inertia ixx='0.001' iyy='0.001' izz='0.001' ixy='0' ixz='0' iyz='0'/></inertial>"
         "<sensor name='ideal' type='depth' update_rate='30'><data/>" + camera + "</sensor>"
         "<sensor name='stereo' type='depth' update_rate='30'><data/>" + camera + "</sensor>"
         "</link><joint name='mount' type='fixed'><origin xyz='0 0 0.8'/><parent link='world'/>"
         "<child link='head'/></joint></robot>";
}

// Gives a camera the D435 preset (848 x 480, its focal length and clip planes) with a depth model.
void applyD435(raisim::DepthCamera& camera, DepthProperties::DepthModel model) {
  auto& properties = camera.getProperties();
  DepthProperties preset = DepthProperties::realSenseD435();
  preset.name = properties.name;
  preset.full_name = properties.full_name;
  preset.depthModel = model;
  properties = preset;
  camera.updateRayDirections();
}

void addPanel(raisim::World& world, const char* material, const char* appearance, double sx,
              double sy, double sz, double x, double y, double z, double yaw) {
  auto* box = world.addBox(sx, sy, sz, 1.0, material);
  box->setBodyType(raisim::BodyType::STATIC);
  box->setPosition(x, y, z);
  box->setOrientation(std::cos(0.5 * yaw), 0.0, 0.0, std::sin(0.5 * yaw));
  box->setAppearance(appearance);
}

void buildScene(raisim::World& world) {
  world.setSensorMaterial("white", raisim::SensorMaterialProperties{0.8, 0., 0., 0.});
  world.setSensorMaterial("glass", raisim::SensorMaterialProperties{0.5, 0., 0.9, 0.});
  world.setSensorMaterial("mirror", raisim::SensorMaterialProperties{0.5, 0., 0., 0.95});
  world.setSensorMaterial("dark", raisim::SensorMaterialProperties{0.03, 0., 0., 0.});
  world.addGround()->setAppearance("0.45,0.47,0.5,1.0");
  addPanel(world, "white", "0.9,0.9,0.88,1.0", 0.1, 8.0, 3.0, 3.0, 0.0, 1.5, 0.0);
  addPanel(world, "white", "0.85,0.45,0.2,1.0", 0.3, 0.4, 0.5, 1.1, 0.35, 0.65, 0.0);
  addPanel(world, "white", "0.3,0.65,0.35,1.0", 0.25, 0.25, 1.4, 1.6, 0.0, 0.7, 0.0);
  addPanel(world, "glass", "0.7,0.85,0.95,0.35", 0.01, 0.6, 0.8, 1.0, -0.45, 0.8, 0.3);
  addPanel(world, "mirror", "0.85,0.86,0.9,1.0", 0.01, 0.7, 0.9, 1.9, 0.95, 0.8, 0.5);
  addPanel(world, "dark", "0.04,0.04,0.05,1.0", 0.4, 0.4, 0.4, 1.7, -1.05, 0.2, 0.2);
}

template <class Sensor>
Sensor* sensorOf(raisim::ArticulatedSystem* robot, const char* name) {
  for (auto* set : robot->getSensorSets())
    if (auto* sensor = set->getSensor<Sensor>(name)) return sensor;
  throw std::runtime_error(std::string("the rig has no sensor ") + name);
}

// Depth from near (red) to far (blue); no return (NaN or 0) is black.
double colorizeDepth(const std::vector<float>& depth, std::vector<unsigned char>& rgba) {
  rgba.assign(depth.size() * 4, 255);
  size_t valid = 0;
  for (size_t i = 0; i < depth.size(); ++i) {
    unsigned char* pixel = rgba.data() + i * 4;
    if (!(std::isfinite(depth[i]) && depth[i] > 0.f)) {
      pixel[0] = pixel[1] = pixel[2] = 0;
      continue;
    }
    ++valid;
    const float t = std::clamp((depth[i] - kNearColor) / (kFarColor - kNearColor), 0.f, 1.f);
    pixel[0] = static_cast<unsigned char>(255.f * (1.f - t));
    pixel[1] = static_cast<unsigned char>(255.f * (1.f - std::abs(2.f * t - 1.f)));
    pixel[2] = static_cast<unsigned char>(255.f * t);
  }
  return depth.empty() ? 0. : 100. * double(valid) / double(depth.size());
}

// Return strength in gray; red where the second imager does not see the point.
void colorizeStrength(const std::vector<float>& strength, std::vector<unsigned char>& rgba) {
  rgba.assign(strength.size() * 4, 255);
  for (size_t i = 0; i < strength.size(); ++i) {
    unsigned char* pixel = rgba.data() + i * 4;
    if (strength[i] < 0.f) {
      pixel[0] = 220;
      pixel[1] = pixel[2] = 30;
      continue;
    }
    const auto gray = static_cast<unsigned char>(255.f * std::clamp(strength[i], 0.f, 1.f));
    pixel[0] = pixel[1] = pixel[2] = gray;
  }
}

void showImage(const char* title, unsigned int texture, bool bottomRowFirst, float cellHeight) {
  ImGui::TextUnformatted(title);
  const ImVec2 avail(ImGui::GetContentRegionAvail().x,
                     cellHeight - ImGui::GetTextLineHeightWithSpacing());
  const ImVec2 size = raisim_examples::fitToAspect(avail, 848.f / 480.f);
  ImGui::Image((ImTextureID)(intptr_t)texture, size, ImVec2(0, bottomRowFirst ? 1.f : 0.f),
               ImVec2(1, bottomRowFirst ? 0.f : 1.f));
}

void run(ExampleApp& app) {
  auto world = std::make_shared<raisim::World>();
  buildScene(*world);
  auto* rig = world->addArticulatedSystem(rigUrdf());
  auto* ideal = sensorOf<raisim::DepthCamera>(rig, "ideal");
  auto* stereo = sensorOf<raisim::DepthCamera>(rig, "stereo");
  applyD435(*ideal, DepthProperties::DepthModel::IDEAL);
  applyD435(*stereo, DepthProperties::DepthModel::ACTIVE_STEREO);

  raisin::RayraiWindow viewer(world, 848, 480);
  viewer.setRenderQualitySettings(raisin::RayraiWindow::defaultRenderQualitySettings(
      raisin::RayraiWindow::RenderQualityPreset::Balanced));
  raisim_examples::setRayraiBackgroundColorRgb255(viewer, {150, 175, 205, 255});
  viewer.setFogDensity(0.f);
  raisin::Camera colorView(*stereo), idealView(*ideal), stereoView(*stereo);
  raisin::RayraiWindow::RenderOverrides overrides;
  overrides.drawCoordinateFrames = false;
  overrides.drawPointClouds = false;
  overrides.drawVisualizationObjects = false;
  overrides.drawWeatherEffects = false;

  ImageTexture idealTexture, stereoTexture, strengthTexture;
  std::vector<unsigned char> rgba;
  while (!app.quit) {
    app.processEvents();
    if (app.quit) break;
    world->integrate();
    viewer.renderWithExternalCamera(*stereo, colorView, overrides);
    viewer.renderDepthPlaneDistance(*ideal, idealView);
    idealView.getRawImage(*ideal);
    viewer.renderDepthPlaneDistance(*stereo, stereoView);
    stereoView.getRawImage(*stereo);
    const double idealValid = colorizeDepth(ideal->getDepthArray(), rgba);
    idealTexture.upload(rgba, 848, 480);
    const double stereoValid = colorizeDepth(stereo->getDepthArray(), rgba);
    stereoTexture.upload(rgba, 848, 480);
    colorizeStrength(stereo->getReturnStrengthArray(), rgba);
    strengthTexture.upload(rgba, 848, 480);

    app.beginFrame();
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("Active stereo", nullptr,
                 ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                     ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings);
    ImGui::Text("RealSense D435 preset, 848 x 480, baseline %.0f mm. Glass (left), mirror "
                "(right), dark box (front left). Depth from %.1f m (red) to %.1f m (blue), black = "
                "no return.",
                1000. * stereo->getProperties().activeStereo.baseline, kNearColor, kFarColor);
    if (ImGui::BeginTable("Images", 2, ImGuiTableFlags_SizingStretchSame)) {
      const float rowHeight = 0.5f * (ImGui::GetContentRegionAvail().y - 8.f);
      ImGui::TableNextRow(0, rowHeight);
      ImGui::TableNextColumn();
      showImage("RGB view of the depth camera", colorView.getFinalTexture(), true, rowHeight);
      ImGui::TableNextColumn();
      char title[96];
      std::snprintf(title, sizeof(title), "IDEAL depth (%.1f%% of pixels have depth)", idealValid);
      showImage(title, idealTexture.texture(), false, rowHeight);
      ImGui::TableNextRow(0, rowHeight);
      ImGui::TableNextColumn();
      std::snprintf(title, sizeof(title), "ACTIVE_STEREO depth (%.1f%% of pixels have depth)",
                    stereoValid);
      showImage(title, stereoTexture.texture(), false, rowHeight);
      ImGui::TableNextColumn();
      showImage("Return strength (red: the second imager does not see the point)",
                strengthTexture.texture(), false, rowHeight);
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
  if (!app.init("Rayrai Active Stereo Depth", 1440, 900)) return 1;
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

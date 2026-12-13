// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
// Compare RGB and thermal images from the same camera and physics snapshot: ANYmal with warm drives,
// a hot pipe, a cold box and a polished sphere that reflects its cooler surroundings.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "example_resources.hpp"
#include "raisim/World.hpp"
#include "raisim/sensors/ThermalSensor.hpp"
#include "rayrai/GlStateGuard.hpp"
#include "rayrai/PhysicsSnapshot.hpp"
#include "rayrai/example_common.hpp"
#include "rayrai_example_compat.hpp"
#include "rayrai_example_utils.hpp"

namespace {
constexpr int kWidth = 640, kHeight = 400;
constexpr double kCold = 270.0, kHot = 345.0;

// Uploads an RGBA8 image into a texture ImGui can draw, preserving the renderer's GL state.
class ImagePreview {
 public:
  ImagePreview() = default;
  ~ImagePreview() { if (texture_) gl::glDeleteTextures(1, &texture_); }
  ImagePreview(const ImagePreview&) = delete;
  ImagePreview& operator=(const ImagePreview&) = delete;

  void upload(const std::vector<unsigned char>& rgba) {
    const raisin::ScopedPixelUnpackBufferZero unpackBuffer;
    gl::GLint binding = 0, alignment = 4;
    gl::glGetIntegerv(gl::GL_TEXTURE_BINDING_2D, &binding);
    gl::glGetIntegerv(gl::GL_UNPACK_ALIGNMENT, &alignment);
    gl::glPixelStorei(gl::GL_UNPACK_ALIGNMENT, 1);
    const bool created = texture_ == 0;
    if (created) gl::glGenTextures(1, &texture_);
    gl::glBindTexture(gl::GL_TEXTURE_2D, texture_);
    if (created) {
      gl::glTexParameteri(gl::GL_TEXTURE_2D, gl::GL_TEXTURE_MIN_FILTER, gl::GL_LINEAR);
      gl::glTexParameteri(gl::GL_TEXTURE_2D, gl::GL_TEXTURE_MAG_FILTER, gl::GL_LINEAR);
      gl::glTexImage2D(gl::GL_TEXTURE_2D, 0, gl::GL_RGBA8, kWidth, kHeight, 0, gl::GL_RGBA,
                       gl::GL_UNSIGNED_BYTE, rgba.data());
    } else {
      gl::glTexSubImage2D(gl::GL_TEXTURE_2D, 0, 0, 0, kWidth, kHeight, gl::GL_RGBA, gl::GL_UNSIGNED_BYTE,
                          rgba.data());
    }
    gl::glBindTexture(gl::GL_TEXTURE_2D, static_cast<gl::GLuint>(binding));
    gl::glPixelStorei(gl::GL_UNPACK_ALIGNMENT, alignment);
  }

  unsigned int texture() const { return texture_; }

 private:
  unsigned int texture_ = 0;
};

raisim::ThermalCamera::ThermalCameraProperties thermalProperties() {
  raisim::ThermalCamera::ThermalCameraProperties properties;
  properties.name = properties.full_name = "thermal";
  properties.width = kWidth;
  properties.height = kHeight;
  properties.clipNear = 0.05;
  properties.clipFar = 60.0;
  properties.hFOV = 1.05;
  properties.noiseStd = 0.05;   // NETD of an uncooled microbolometer [K]
  properties.resolution = 0.01;
  return properties;
}

void run(ExampleApp& app, const std::string& anymalUrdf) {
  auto world = std::make_shared<raisim::World>();
  // #region environment
  world->setThermalEnvironment({293.15, 240.0});  // ambient air and clear sky [K]
  // #endregion environment
  auto* ground = world->addGround();
  ground->setAppearance("0.42,0.44,0.46,1.0");
  ground->setTemperature(296.0);

  auto* anymal = world->addArticulatedSystem(anymalUrdf);
  anymal->setGeneralizedCoordinate({0, 0, 0.58, 1, 0, 0, 0, -0.03, 0.4, -0.8, 0.03, 0.4, -0.8, -0.03, -0.4, 0.8,
                                    0.03, -0.4, 0.8});
  // #region temperatures
  anymal->setTemperature(309.0);  // the base with its battery; the legs take their own
  for (size_t body = 0; body < anymal->getBodyNames().size(); ++body) {
    const std::string& name = anymal->getBodyNames()[body];
    if (name.find("HIP") != std::string::npos) anymal->setBodyTemperature(body, 338.0);           // hip flexion drive
    else if (name.find("THIGH") != std::string::npos) anymal->setBodyTemperature(body, 326.0);    // knee drive
    else if (name.find("SHANK") != std::string::npos) anymal->setBodyTemperature(body, 301.0);
  }
  // #endregion temperatures

  auto* pipe = world->addCylinder(0.12, 2.4, 1.0);
  pipe->setBodyType(raisim::BodyType::STATIC);
  pipe->setPosition(-0.9, -1.2, 0.12);
  pipe->setOrientation(std::sqrt(0.5), std::sqrt(0.5), 0.0, 0.0);
  pipe->setAppearance("0.55,0.32,0.2,1.0");
  pipe->setTemperature(358.0);
  auto* cooler = world->addBox(0.5, 0.4, 0.4, 1.0);
  cooler->setBodyType(raisim::BodyType::STATIC);
  cooler->setPosition(0.9, 1.0, 0.2);
  cooler->setAppearance("0.2,0.45,0.85,1.0");
  cooler->setTemperature(276.0);
  // #region emissivity
  auto* sphere = world->addSphere(0.3, 1.0);
  sphere->setBodyType(raisim::BodyType::STATIC);
  sphere->setPosition(1.1, -0.9, 0.3);
  sphere->setAppearance("0.85,0.85,0.88,1.0");
  sphere->setTemperature(330.0);
  sphere->setEmissivity(0.1);  // polished metal: as warm as a motor, yet it looks like the room
  // #endregion emissivity

  raisin::PhysicsSnapshotCapture capture;
  raisin::RayraiWindow viewer(std::make_shared<raisim::World>(), kWidth, kHeight);
  viewer.setRenderQualitySettings(raisin::RayraiWindow::defaultRenderQualitySettings(
      raisin::RayraiWindow::RenderQualityPreset::Balanced));
  raisim_examples::setRayraiBackgroundColorRgb255(viewer, {30, 34, 42, 255});
  viewer.setFogDensity(0.f);
  viewer.applyPhysicsSnapshot(capture.capture(*world));

  // #region sensor
  raisim::ThermalCamera thermal(thermalProperties(), nullptr, raisim::Vec<3>{0., 0., 0.},
                                raisim::Mat<3, 3>::getIdentity());
  raisin::Camera camera(thermal.getProperties());
  camera.ensureRenderTargets(kWidth, kHeight);
  // #endregion sensor
  raisin::RayraiWindow::RenderOverrides overrides;
  overrides.drawCoordinateFrames = false;
  overrides.drawPointClouds = false;
  overrides.drawVisualizationObjects = false;
  overrides.allowTemporalAa = false;
  overrides.allowViewerUpscale = false;
  overrides.allowViewerMsaa = false;

  std::vector<unsigned char> rgba;
  ImagePreview preview;
  float azimuth = -60.f;
  bool rotate = true;
  while (!app.quit) {
    app.processEvents();
    if (app.quit) break;
    app.beginFrame();
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("RGB and Thermal", nullptr,
                 ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                     ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings);
    ImGui::TextUnformatted("RGB + thermal  |  Same camera, same scene, 640 x 400");
    ImGui::Checkbox("Rotate camera", &rotate);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(240);
    ImGui::SliderFloat("Camera angle", &azimuth, -180.f, 180.f, "%.0f deg");
    if (rotate) {
      azimuth += 12.f * std::min(ImGui::GetIO().DeltaTime, 0.1f);
      if (azimuth > 180.f) azimuth -= 360.f;
    }
    ImGui::Text("Palette: black %.0f K (%.0f C) to white %.0f K (%.0f C).  Hip drives 338 K, pipe 358 K, "
                "cooler 276 K, sky 240 K; the polished sphere is 330 K but emits only 10%%.",
                kCold, kCold - 273.15, kHot, kHot - 273.15);
    ImGui::Separator();

    const float angle = glm::radians(azimuth);
    camera.position = {3.4f * std::cos(angle), 3.4f * std::sin(angle), 1.1f};
    camera.target = {0.f, 0.f, 0.45f};
    camera.front = glm::normalize(camera.target - camera.position);
    camera.right = glm::normalize(glm::cross(camera.front, glm::vec3(0, 0, 1)));
    camera.up = camera.worldUp = glm::normalize(glm::cross(camera.right, camera.front));

    // #region render
    viewer.renderWithExternalCamera(camera, overrides);
    viewer.renderThermal(camera);
    camera.getRawImage(thermal);
    raisim::ThermalCamera::colorize(thermal.getTemperatureImage(), rgba, kCold, kHot);
    // #endregion render
    preview.upload(rgba);

    if (ImGui::BeginTable("Images", 2, ImGuiTableFlags_SizingStretchSame)) {
      for (int column = 0; column < 2; ++column) {
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(column == 0 ? "RGB camera" : "Thermal camera");
        ImGui::BeginChild(column == 0 ? "RGB" : "Thermal");
        const ImVec2 size = raisim_examples::fitToAspect(ImGui::GetContentRegionAvail(), float(kWidth) / kHeight);
        // Rendered RGB has GL's bottom-left origin; the uploaded thermal image is top-left.
        const auto texture = column == 0 ? camera.getFinalTexture() : preview.texture();
        ImGui::Image((ImTextureID)(intptr_t)texture, size, ImVec2(0, column == 0 ? 1 : 0),
                     ImVec2(1, column == 0 ? 0 : 1));
        ImGui::EndChild();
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

int main(int argc, char* argv[]) {
  raisim::World::setActivationKey(exampleRscPath(argv[0], "activation.raisim"));
  ExampleApp app;
  if (!app.init("Rayrai RGB and Thermal", 1320, 600)) return 1;
  ImGui::GetIO().IniFilename = nullptr;
  int result = 0;
  try {
    run(app, exampleRscPath(argv[0], "anymal_c/urdf/anymal.urdf"));
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    result = 1;
  }
  app.shutdown();
  return result;
}

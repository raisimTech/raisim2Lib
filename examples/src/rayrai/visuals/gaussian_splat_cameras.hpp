// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
// The robot cameras of the Gaussian-splat examples: an RGB, a depth and a segmentation camera on an
// arm that orbits the origin, and the panel that shows what they measure.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "raisim/World.hpp"
#include "raisim/sensors/DepthSensor.hpp"
#include "raisim/sensors/RGBSensor.hpp"
#include "raisim/sensors/SegmentationSensor.hpp"
#include "rayrai/CameraFrustum.hpp"
#include "rayrai/GaussianSplatScene.hpp"
#include "rayrai/GlStateGuard.hpp"
#include "rayrai/TextureBindingCache.hpp"
#include "rayrai/example_common.hpp"
#include "rayrai_example_compat.hpp"
#include "rayrai_example_utils.hpp"

namespace gaussian_splat_example {

constexpr int kWidth = 320, kHeight = 240;

class ImageTexture {
 public:
  ImageTexture() = default;
  ImageTexture(const ImageTexture&) = delete;
  ImageTexture& operator=(const ImageTexture&) = delete;
  ~ImageTexture() { raisin::deleteTextureAndInvalidateCache(texture_); }

  void upload(const std::vector<unsigned char>& rgba) {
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
    if (created) {
      gl::glTexParameteri(gl::GL_TEXTURE_2D, gl::GL_TEXTURE_MIN_FILTER, gl::GL_NEAREST);
      gl::glTexParameteri(gl::GL_TEXTURE_2D, gl::GL_TEXTURE_MAG_FILTER, gl::GL_NEAREST);
      gl::glTexImage2D(gl::GL_TEXTURE_2D, 0, gl::GL_RGBA8, kWidth, kHeight, 0, gl::GL_RGBA,
                       gl::GL_UNSIGNED_BYTE, rgba.data());
    } else {
      gl::glTexSubImage2D(gl::GL_TEXTURE_2D, 0, 0, 0, kWidth, kHeight, gl::GL_RGBA,
                          gl::GL_UNSIGNED_BYTE, rgba.data());
    }
    gl::glBindTexture(gl::GL_TEXTURE_2D, static_cast<gl::GLuint>(binding));
  }

  unsigned int texture() const { return texture_; }

 private:
  unsigned int texture_ = 0;
};

struct OrbitSettings {
  double radius = 2.6;
  double height = 1.1;
  double pitch = 0.27;
  float nearColor = 1.f;
  float farColor = 5.f;
};

class OrbitingCameras {
 public:
  OrbitingCameras(raisim::World& world, raisin::RayraiWindow& viewer, const OrbitSettings& settings)
      : viewer_(viewer),
        settings_(settings),
        rig_(world.addArticulatedSystem(rigUrdf(settings))),
        rgb_(sensorOf<raisim::RGBCamera>("rgb")),
        depth_(sensorOf<raisim::DepthCamera>("depth")),
        segmentation_(sensorOf<raisim::SegmentationCamera>("segmentation")),
        rgbView_(*rgb_),
        depthView_(*depth_),
        segmentationView_(*segmentation_),
        frustum_(viewer.addCameraFrustum("rgb_frustum", glm::vec4(0.2f, 0.9f, 1.f, 0.5f))) {
    frustum_->setDetectable(false);
    overrides_.drawCoordinateFrames = false;
    overrides_.drawPointClouds = false;
    overrides_.drawVisualizationObjects = false;
    overrides_.drawWeatherEffects = false;
  }

  void beforeStep() { rig_->setGeneralizedVelocity({double(orbitSpeed_)}); }

  void render() {
    viewer_.renderWithExternalCamera(*rgb_, rgbView_, overrides_);
    viewer_.renderDepthPlaneDistance(*depth_, depthView_);
    depthView_.getRawImage(*depth_);
    viewer_.renderSegmentation(*segmentation_, segmentationView_);
    segmentationView_.getRawImage(*segmentation_);
    frustum_->updateFromCamera(rgbView_);
    colorizeDepth(depth_->getDepthArray());
    depthTexture_.upload(rgba_);
    raisim::SegmentationCamera::colorize(segmentation_->getObjectImage(), rgba_, {0, 0, 0, 255});
    segmentationTexture_.upload(rgba_);
  }

  void showPanel(size_t splats, const std::string& note) {
    ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(360, 700), ImGuiCond_FirstUseEver);
    ImGui::Begin("Robot cameras", nullptr, ImGuiWindowFlags_NoCollapse);
    if (!note.empty()) ImGui::TextWrapped("%s", note.c_str());
    const bool compute = viewer_.gaussianSplatBackend() == raisin::GaussianSplatBackend::COMPUTE;
    ImGui::Text("%zu splats, %s", splats,
                compute ? "compute pipeline" : "transform-feedback pipeline (no compute shaders)");
    ImGui::SliderFloat("Orbit", &orbitSpeed_, -1.f, 1.f, "%.2f rad/s");
    if (ImGui::Combo("Depth", &depthMode_, "Median (first surface)\0Expected (mean)\0")) {
      auto renderSettings = viewer_.gaussianSplatRenderSettings();
      renderSettings.depthMode = depthMode_ == 0 ? raisin::GaussianSplatDepthMode::MEDIAN
                                                 : raisin::GaussianSplatDepthMode::EXPECTED;
      viewer_.setGaussianSplatRenderSettings(renderSettings);
    }
    char depthTitle[64];
    std::snprintf(depthTitle, sizeof(depthTitle), "Depth, %g m (red) to %g m (blue)",
                  settings_.nearColor, settings_.farColor);
    showImage("RGB", rgbView_.getFinalTexture(), true);
    showImage(depthTitle, depthTexture_.texture(), false);
    showImage("Segmentation objects (splats: id 100)", segmentationTexture_.texture(), false);
    ImGui::End();
  }

 private:
  static std::string rigUrdf(const OrbitSettings& settings) {
    const std::string mount = "<origin xyz='" + std::to_string(settings.radius) + " 0 " +
                              std::to_string(settings.height) + "' rpy='0 " +
                              std::to_string(settings.pitch) + " 3.14159265'/>"
                              "<camera horizontal_fov='1.2'><image width='320' height='240'/>"
                              "<clip near='0.05' far='20'/>";
    return "<robot name='rig'><link name='world'/><link name='arm'><inertial><mass value='1'/>"
           "<inertia ixx='0.1' iyy='0.1' izz='0.1' ixy='0' ixz='0' iyz='0'/></inertial>"
           "<sensor name='rgb' type='rgb' update_rate='30'>" + mount + "</camera></sensor>"
           "<sensor name='depth' type='depth' update_rate='30'><data/>" + mount + "</camera></sensor>"
           "<sensor name='segmentation' type='segmentation' update_rate='30'>" + mount +
           "</camera></sensor></link><joint name='orbit' type='continuous'><origin xyz='0 0 0'/>"
           "<axis xyz='0 0 1'/><parent link='world'/><child link='arm'/></joint></robot>";
  }

  template <class Sensor>
  Sensor* sensorOf(const char* name) const {
    for (auto* set : rig_->getSensorSets())
      if (auto* sensor = set->getSensor<Sensor>(name)) return sensor;
    throw std::runtime_error(std::string("the rig has no sensor ") + name);
  }

  void colorizeDepth(const std::vector<float>& depth) {
    rgba_.assign(depth.size() * 4, 255);
    for (size_t i = 0; i < depth.size(); ++i) {
      unsigned char* pixel = rgba_.data() + i * 4;
      if (!(std::isfinite(depth[i]) && depth[i] > 0.f)) {
        pixel[0] = pixel[1] = pixel[2] = 0;
        continue;
      }
      const float t = std::clamp((depth[i] - settings_.nearColor) /
                                     (settings_.farColor - settings_.nearColor), 0.f, 1.f);
      pixel[0] = static_cast<unsigned char>(255.f * (1.f - t));
      pixel[1] = static_cast<unsigned char>(255.f * (1.f - std::abs(2.f * t - 1.f)));
      pixel[2] = static_cast<unsigned char>(255.f * t);
    }
  }

  static void showImage(const char* title, unsigned int texture, bool bottomRowFirst) {
    ImGui::TextUnformatted(title);
    const ImVec2 size = raisim_examples::fitToAspect(
        ImVec2(ImGui::GetContentRegionAvail().x, 1e6f), float(kWidth) / kHeight);
    ImGui::Image((ImTextureID)(intptr_t)texture, size, ImVec2(0, bottomRowFirst ? 1.f : 0.f),
                 ImVec2(1, bottomRowFirst ? 0.f : 1.f));
  }

  raisin::RayraiWindow& viewer_;
  OrbitSettings settings_;
  raisim::ArticulatedSystem* rig_;
  raisim::RGBCamera* rgb_;
  raisim::DepthCamera* depth_;
  raisim::SegmentationCamera* segmentation_;
  raisin::Camera rgbView_, depthView_, segmentationView_;
  std::shared_ptr<raisin::CameraFrustum> frustum_;
  raisin::RayraiWindow::RenderOverrides overrides_;
  ImageTexture depthTexture_, segmentationTexture_;
  std::vector<unsigned char> rgba_;
  float orbitSpeed_ = 0.3f;
  int depthMode_ = 0;
};

}  // namespace gaussian_splat_example

// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
// A Gaussian-splat scene among physics bodies, seen by the viewer and by a robot's RGB, depth and
// segmentation cameras that orbit it. Its splats also collide: a ball dropped on it lands on the
// captured box.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "raisim/World.hpp"
#include "raisim/sensors/DepthSensor.hpp"
#include "raisim/sensors/RGBSensor.hpp"
#include "raisim/sensors/SegmentationSensor.hpp"
#include "rayrai/CameraFrustum.hpp"
#include "rayrai/GaussianSplatCloud.hpp"
#include "rayrai/GaussianSplatCollision.hpp"
#include "rayrai/GaussianSplatScene.hpp"
#include "rayrai/GlStateGuard.hpp"
#include "rayrai/TextureBindingCache.hpp"
#include "rayrai/example_common.hpp"
#include "rayrai_example_compat.hpp"
#include "rayrai_example_utils.hpp"

namespace {
// A captured scene to show instead of the procedural one: an Inria 3DGS .ply, a compressed .ply,
// an .spz or a .splat file, e.g. "/home/me/scenes/garden.ply". Empty draws the procedural scene.
constexpr const char* kSplatFile = "";
constexpr int kWidth = 320, kHeight = 240;
constexpr float kNearColor = 1.f, kFarColor = 5.f;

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

// Cameras on an arm that orbits the origin 2.6 m out, looking back at it.
std::string rigUrdf() {
  const std::string mount = "<origin xyz='2.6 0 1.1' rpy='0 0.27 3.14159265'/>"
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
Sensor* sensorOf(raisim::ArticulatedSystem* robot, const char* name) {
  for (auto* set : robot->getSensorSets())
    if (auto* sensor = set->getSensor<Sensor>(name)) return sensor;
  throw std::runtime_error(std::string("the rig has no sensor ") + name);
}

void colorizeDepth(const std::vector<float>& depth, std::vector<unsigned char>& rgba) {
  rgba.assign(depth.size() * 4, 255);
  for (size_t i = 0; i < depth.size(); ++i) {
    unsigned char* pixel = rgba.data() + i * 4;
    if (!(std::isfinite(depth[i]) && depth[i] > 0.f)) {
      pixel[0] = pixel[1] = pixel[2] = 0;
      continue;
    }
    const float t = std::clamp((depth[i] - kNearColor) / (kFarColor - kNearColor), 0.f, 1.f);
    pixel[0] = static_cast<unsigned char>(255.f * (1.f - t));
    pixel[1] = static_cast<unsigned char>(255.f * (1.f - std::abs(2.f * t - 1.f)));
    pixel[2] = static_cast<unsigned char>(255.f * t);
  }
}

void showImage(const char* title, unsigned int texture, bool bottomRowFirst) {
  ImGui::TextUnformatted(title);
  const ImVec2 size = raisim_examples::fitToAspect(
      ImVec2(ImGui::GetContentRegionAvail().x, 1e6f), float(kWidth) / kHeight);
  ImGui::Image((ImTextureID)(intptr_t)texture, size, ImVec2(0, bottomRowFirst ? 1.f : 0.f),
               ImVec2(1, bottomRowFirst ? 0.f : 1.f));
}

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
  // The splats' solid voxels, hidden from rendering, as a static voxel map.
  raisin::addGaussianSplatCollision(*world, cloud, pose);
  auto* ball = world->addSphere(0.12, 1.0);
  ball->setAppearance("0.95,0.8,0.2,1.0");
  double nextDrop = 0.0;
  auto* rig = world->addArticulatedSystem(rigUrdf());
  auto* rgb = sensorOf<raisim::RGBCamera>(rig, "rgb");
  auto* depth = sensorOf<raisim::DepthCamera>(rig, "depth");
  auto* segmentation = sensorOf<raisim::SegmentationCamera>(rig, "segmentation");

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

  raisin::Camera rgbView(*rgb), depthView(*depth), segmentationView(*segmentation);
  auto frustum = viewer.addCameraFrustum("rgb_frustum", glm::vec4(0.2f, 0.9f, 1.f, 0.5f));
  frustum->setDetectable(false);
  raisin::RayraiWindow::RenderOverrides overrides;
  overrides.drawCoordinateFrames = false;
  overrides.drawPointClouds = false;
  overrides.drawVisualizationObjects = false;
  overrides.drawWeatherEffects = false;

  ImageTexture depthTexture, segmentationTexture;
  std::vector<unsigned char> rgba;
  float orbitSpeed = 0.3f;
  int depthMode = 0;
  const bool compute = viewer.gaussianSplatBackend() == raisin::GaussianSplatBackend::COMPUTE;
  while (!app.quit) {
    app.processEvents();
    if (app.quit) break;
    rig->setGeneralizedVelocity({double(orbitSpeed)});
    if (world->getWorldTime() >= nextDrop) {
      ball->setPosition(-0.75, 0.05, 2.0);
      ball->setVelocity(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
      nextDrop += 3.0;
    }
    world->integrate();
    viewer.renderWithExternalCamera(*rgb, rgbView, overrides);
    viewer.renderDepthPlaneDistance(*depth, depthView);
    depthView.getRawImage(*depth);
    viewer.renderSegmentation(*segmentation, segmentationView);
    segmentationView.getRawImage(*segmentation);
    frustum->updateFromCamera(rgbView);
    colorizeDepth(depth->getDepthArray(), rgba);
    depthTexture.upload(rgba);
    raisim::SegmentationCamera::colorize(segmentation->getObjectImage(), rgba, {0, 0, 0, 255});
    segmentationTexture.upload(rgba);

    app.beginFrame();
    app.renderViewer(viewer);
    ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(360, 700), ImGuiCond_FirstUseEver);
    ImGui::Begin("Robot cameras", nullptr, ImGuiWindowFlags_NoCollapse);
    ImGui::Text("%zu splats, %s", splats,
                compute ? "compute pipeline" : "transform-feedback pipeline (no compute shaders)");
    ImGui::SliderFloat("Orbit", &orbitSpeed, -1.f, 1.f, "%.2f rad/s");
    if (ImGui::Combo("Depth", &depthMode, "Median (first surface)\0Expected (mean)\0")) {
      auto settings = viewer.gaussianSplatRenderSettings();
      settings.depthMode = depthMode == 0 ? raisin::GaussianSplatDepthMode::MEDIAN
                                          : raisin::GaussianSplatDepthMode::EXPECTED;
      viewer.setGaussianSplatRenderSettings(settings);
    }
    showImage("RGB", rgbView.getFinalTexture(), true);
    showImage("Depth, 1 m (red) to 5 m (blue)", depthTexture.texture(), false);
    showImage("Segmentation objects (splats: id 100)", segmentationTexture.texture(), false);
    ImGui::End();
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

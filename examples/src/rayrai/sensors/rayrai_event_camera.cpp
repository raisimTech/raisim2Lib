// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
// An event camera watches a spinning fan and a bouncing ball. It renders a brightness frame every
// 2 ms of simulation and turns the changes between frames into events; the right image shows the
// events of the last 16 ms, blue where a pixel got brighter and red where it got darker.
#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "example_resources.hpp"
#include "raisim/World.hpp"
#include "raisim/sensors/EventSensor.hpp"
#include "rayrai/GlStateGuard.hpp"
#include "rayrai/PhysicsSnapshot.hpp"
#include "rayrai/example_common.hpp"
#include "rayrai_example_compat.hpp"
#include "rayrai_example_utils.hpp"

namespace {
constexpr int kWidth = 480, kHeight = 320;
constexpr double kTimeStep = 0.001;
constexpr int kStepsPerFrame = 2;    // an event frame every 2 ms
constexpr int kFramesPerDisplay = 8;  // 16 ms of events per window frame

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
      gl::glTexParameteri(gl::GL_TEXTURE_2D, gl::GL_TEXTURE_MIN_FILTER, gl::GL_NEAREST);
      gl::glTexParameteri(gl::GL_TEXTURE_2D, gl::GL_TEXTURE_MAG_FILTER, gl::GL_NEAREST);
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

// A fan on a post: a dark hub and two white blades turning about the x axis.
std::string fanUrdf() {
  return "<robot name='fan'><link name='world'/><link name='post'><visual><origin xyz='0 0 0.6'/>"
         "<geometry><cylinder radius='0.04' length='1.2'/></geometry><material name='dark'>"
         "<color rgba='0.1 0.1 0.12 1'/></material></visual></link>"
         "<joint name='mount' type='fixed'><parent link='world'/><child link='post'/>"
         "<origin xyz='0 0.6 0'/></joint>"
         "<link name='rotor'><inertial><mass value='0.5'/><inertia ixx='0.02' iyy='0.01' izz='0.01' ixy='0' "
         "ixz='0' iyz='0'/></inertial><visual><geometry><box size='0.04 0.9 0.12'/></geometry>"
         "<material name='white'><color rgba='0.95 0.95 0.95 1'/></material></visual></link>"
         "<joint name='spin' type='continuous'><parent link='post'/><child link='rotor'/>"
         "<origin xyz='0.06 0 1.2'/><axis xyz='1 0 0'/></joint></robot>";
}

void run(ExampleApp& app) {
  auto world = std::make_shared<raisim::World>();
  world->setTimeStep(kTimeStep);
  world->addGround(0.0, "floor")->setAppearance("0.3,0.3,0.32,1.0");
  auto* wall = world->addBox(0.1, 6.0, 3.0, 1.0);
  wall->setBodyType(raisim::BodyType::STATIC);
  wall->setPosition(-0.6, 0.0, 1.5);
  wall->setAppearance("0.45,0.45,0.48,1.0");
  auto* fan = world->addArticulatedSystem(fanUrdf());
  fan->setPdGains(Eigen::VectorXd::Zero(1), Eigen::VectorXd::Constant(1, 2.0));
  fan->setPdTarget(Eigen::VectorXd::Zero(1), Eigen::VectorXd::Constant(1, 2.0 * 3.14159265358979));
  world->setMaterialPairProp("ball", "floor", 0.6, 0.85, 0.0);
  auto* ball = world->addSphere(0.15, 1.0, "ball");
  ball->setPosition(0.3, -0.7, 1.4);
  ball->setAppearance("0.95,0.85,0.2,1.0");

  raisin::PhysicsSnapshotCapture capture;
  raisin::RayraiWindow viewer(std::make_shared<raisim::World>(), kWidth, kHeight);
  viewer.setRenderQualitySettings(raisin::RayraiWindow::defaultRenderQualitySettings(
      raisin::RayraiWindow::RenderQualityPreset::Balanced));
  viewer.setFogDensity(0.f);

  // #region sensor
  raisim::EventCamera::EventCameraProperties properties;
  properties.name = properties.full_name = "dvs";
  properties.width = kWidth;
  properties.height = kHeight;
  properties.hFOV = 1.0;
  properties.positiveThreshold = properties.negativeThreshold = 0.25;
  properties.thresholdStd = 0.03;        // pixel-to-pixel mismatch
  properties.refractoryPeriod = 0.0005;
  properties.backgroundActivityRate = 0.05;
  raisim::EventCamera dvs(properties, nullptr, raisim::Vec<3>{0., 0., 0.}, raisim::Mat<3, 3>::getIdentity());
  raisin::Camera camera(properties);
  // #endregion sensor
  camera.position = {3.6f, -0.2f, 1.1f};
  camera.target = {0.f, 0.f, 0.9f};
  camera.front = glm::normalize(camera.target - camera.position);
  camera.right = glm::normalize(glm::cross(camera.front, glm::vec3(0, 0, 1)));
  camera.up = camera.worldUp = glm::normalize(glm::cross(camera.right, camera.front));
  raisin::RayraiWindow::RenderOverrides overrides;
  overrides.allowTemporalAa = false;
  overrides.allowViewerUpscale = false;
  overrides.allowViewerMsaa = false;

  std::vector<raisim::EventCamera::Event> recent;
  std::vector<unsigned char> rgba;
  ImagePreview preview;
  size_t on = 0, off = 0;
  while (!app.quit) {
    app.processEvents();
    if (app.quit) break;
    recent.clear();
    on = off = 0;
    for (int frame = 0; frame < kFramesPerDisplay; ++frame) {
      for (int step = 0; step < kStepsPerFrame; ++step) world->integrate();
      // Kick the ball up again once its bounces die out.
      if (ball->getPosition()[2] < 0.16 && std::abs(ball->getLinearVelocity()[2]) < 0.3)
        ball->setVelocity(0., 0., 4.5, 0., 0., 0.);
      // #region frame
      viewer.applyPhysicsSnapshot(capture.capture(*world));
      viewer.renderWithExternalCamera(camera, overrides);
      camera.getRawImage(dvs, world->getWorldTime());
      // #endregion frame
      for (const auto& event : dvs.getEvents()) (event.polarity > 0 ? on : off)++;
      recent.insert(recent.end(), dvs.getEvents().begin(), dvs.getEvents().end());
    }
    raisim::EventCamera::drawEvents(recent, kWidth, kHeight, rgba);
    preview.upload(rgba);

    app.beginFrame();
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("RGB and Events", nullptr,
                 ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                     ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings);
    ImGui::Text("Event camera  |  500 Hz frames, events of the last 16 ms  |  ON (brighter, blue) %zu  OFF "
                "(darker, red) %zu",
                on, off);
    ImGui::Separator();
    if (ImGui::BeginTable("Images", 2, ImGuiTableFlags_SizingStretchSame)) {
      for (int column = 0; column < 2; ++column) {
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(column == 0 ? "RGB camera" : "Event camera");
        ImGui::BeginChild(column == 0 ? "RGB" : "Events");
        const ImVec2 size = raisim_examples::fitToAspect(ImGui::GetContentRegionAvail(), float(kWidth) / kHeight);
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
  if (!app.init("Rayrai RGB and Events", 1100, 460)) return 1;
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

// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
// Ground truth of a turning robot camera: 2D boxes over the rendered color image, segmentation,
// surface normals and optical flow, exported as PNG, Middlebury .flo, KITTI flow and COCO JSON.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "raisim/World.hpp"
#include "raisim/sensors/BoundingBoxes.hpp"
#include "raisim/sensors/GroundTruthIo.hpp"
#include "raisim/sensors/NormalSensor.hpp"
#include "raisim/sensors/OpticalFlowSensor.hpp"
#include "raisim/sensors/RGBSensor.hpp"
#include "raisim/sensors/SegmentationSensor.hpp"
#include "rayrai/GlStateGuard.hpp"
#include "rayrai/PngWriter.hpp"
#include "rayrai/TextureBindingCache.hpp"
#include "rayrai/example_common.hpp"
#include "rayrai_example_compat.hpp"
#include "rayrai_example_utils.hpp"

namespace {
constexpr int kWidth = 256, kHeight = 160;
constexpr float kPi = 3.14159265358979323846f;
using Flow = raisim::OpticalFlowCamera;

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

std::string rigUrdf() {
  const std::string mount = "<origin xyz='0 0 0' rpy='0 0.2 0'/><camera horizontal_fov='1.3'>"
                            "<image width='256' height='160'/><clip near='0.05' far='30'/>";
  return "<robot name='rig'><link name='world'/><link name='eye'><inertial><mass value='1'/>"
         "<inertia ixx='0.01' iyy='0.01' izz='0.01' ixy='0' ixz='0' iyz='0'/></inertial>"
         "<sensor name='rgb' type='rgb' update_rate='30'>" + mount + "</camera></sensor>"
         "<sensor name='segmentation' type='segmentation' update_rate='30'>" + mount +
         "<segmentation type='panoptic'/></camera></sensor>"
         "<sensor name='normal' type='normal' update_rate='30'>" + mount +
         "<normal frame='camera'/></camera></sensor>"
         "<sensor name='flow' type='optical_flow' update_rate='30'>" + mount + "</camera></sensor>"
         "</link><joint name='yaw' type='continuous'><origin xyz='0 0 1.2'/><axis xyz='0 0 1'/>"
         "<parent link='world'/><child link='eye'/></joint></robot>";
}

template <class Sensor>
Sensor* sensorOf(raisim::ArticulatedSystem* robot, const char* name) {
  for (auto* set : robot->getSensorSets())
    if (auto* sensor = set->getSensor<Sensor>(name)) return sensor;
  throw std::runtime_error(std::string("the rig has no sensor ") + name);
}

template <class Body>
Body* placeStatic(Body* body, int32_t label, const char* appearance, double x, double y, double z) {
  body->setBodyType(raisim::BodyType::STATIC);
  body->setPosition(x, y, z);
  body->setAppearance(appearance);
  body->setSegmentationLabel(label);
  return body;
}

std::array<unsigned char, 3> hsvToRgb(float hue, float saturation, float value) {
  const float h = 6.f * (hue - std::floor(hue));
  const int sector = static_cast<int>(h) % 6;
  const float f = h - std::floor(h);
  const float p = value * (1.f - saturation);
  const float q = value * (1.f - saturation * f);
  const float t = value * (1.f - saturation * (1.f - f));
  const std::array<std::array<float, 3>, 6> rgb = {{{value, t, p}, {q, value, p}, {p, value, t},
                                                    {p, q, value}, {t, p, value}, {value, p, q}}};
  const auto& c = rgb[size_t(sector)];
  return {static_cast<unsigned char>(255.f * c[0]), static_cast<unsigned char>(255.f * c[1]),
          static_cast<unsigned char>(255.f * c[2])};
}

// Hue shows the direction a point came from, saturation its distance up to fullScale pixels.
// Pixels without valid flow are dark; points hidden in the previous capture are half as bright.
void colorizeFlow(const Flow& camera, float fullScale, std::vector<unsigned char>& rgba) {
  const auto& flow = camera.getFlowArray();
  const auto& mask = camera.getMaskArray();
  constexpr uint8_t kValid = Flow::kHit | Flow::kHasHistory | Flow::kInFrame;
  rgba.assign(mask.size() * 4, 255);
  for (size_t i = 0; i < mask.size(); ++i) {
    unsigned char* pixel = rgba.data() + 4 * i;
    if ((mask[i] & kValid) != kValid) {
      pixel[0] = pixel[1] = 25;
      pixel[2] = 30;
      continue;
    }
    const float dx = flow[2 * i], dy = flow[2 * i + 1];
    const float hue = std::atan2(dy, dx) / (2.f * kPi);
    const float saturation = std::min(1.f, std::hypot(dx, dy) / fullScale);
    const auto color = hsvToRgb(hue, saturation, (mask[i] & Flow::kVisible) ? 1.f : 0.5f);
    std::copy(color.begin(), color.end(), pixel);
  }
}

void colorizeNormals(const std::vector<float>& normals, std::vector<unsigned char>& rgba) {
  const size_t pixels = normals.size() / 3;
  rgba.assign(pixels * 4, 255);
  for (size_t i = 0; i < pixels; ++i) {
    const float* n = normals.data() + 3 * i;
    const bool background = n[0] == 0.f && n[1] == 0.f && n[2] == 0.f;
    for (size_t axis = 0; axis < 3; ++axis)
      rgba[4 * i + axis] = background ? 0 : static_cast<unsigned char>(127.5f * (n[axis] + 1.f));
  }
}

std::string exportGroundTruth(const raisim::World& world, raisim::RGBCamera& rgb,
                              const raisin::Camera& rgbView,
                              const raisim::SegmentationCamera& segmentation,
                              const raisim::NormalCamera& normal, const Flow& flow) {
  const auto folder = std::filesystem::temp_directory_path() / "raisim_ground_truth";
  std::filesystem::create_directories(folder);
  rgbView.getRawImage(rgb);
  const auto& bgra = rgb.getImageBuffer();
  std::vector<unsigned char> rgba(bgra.begin(), bgra.end());
  for (size_t i = 0; i < rgba.size(); i += 4) std::swap(rgba[i], rgba[i + 2]);
  if (!raisin::writeRgbaPng(folder / "rgb.png", kWidth, kHeight, rgba.data()))
    throw std::runtime_error("cannot write " + (folder / "rgb.png").string());
  raisim::writeMiddleburyFlow((folder / "flow.flo").string(), kWidth, kHeight, flow.getFlowArray());
  raisim::writeKittiFlowPng((folder / "flow_kitti.png").string(), kWidth, kHeight,
                            flow.getFlowArray(), flow.getMaskArray());
  raisim::writeNormalPng((folder / "normals.png").string(), kWidth, kHeight,
                         normal.getNormalArray());
  std::vector<raisim::CocoCategory> categories;
  const auto& names = world.getSegmentationClassNames();
  for (size_t label = 1; label < names.size(); ++label)
    if (!names[label].empty()) categories.push_back({int32_t(label), names[label]});
  raisim::writeCocoDetectionJson((folder / "instances.json").string(),
                                 {raisim::makeCocoImage(segmentation, 1, "rgb.png")}, categories);
  return folder.string();
}

void drawBoxes(const std::vector<raisim::BoundingBox2D>& boxes, const raisim::World& world,
               int32_t skipLabel, ImVec2 origin, ImVec2 size) {
  auto* drawList = ImGui::GetWindowDrawList();
  const float sx = size.x / kWidth, sy = size.y / kHeight;
  for (const auto& box : boxes) {
    if (box.label == skipLabel) continue;
    const auto color = raisim::SegmentationCamera::colorOf(box.label);
    const ImU32 imColor = IM_COL32(color[0], color[1], color[2], 255);
    const ImVec2 min(origin.x + box.xMin * sx, origin.y + box.yMin * sy);
    drawList->AddRect(min, ImVec2(origin.x + box.xMax * sx, origin.y + box.yMax * sy), imColor, 0.f,
                      0, 2.f);
    const std::string text = world.getSegmentationClassName(box.label) + " #" +
                             std::to_string(box.objectId);
    drawList->AddText(ImVec2(min.x + 2.f, min.y + 1.f), imColor, text.c_str());
  }
}

ImVec2 showImage(const char* title, unsigned int texture, bool bottomRowFirst, float cellHeight,
                 ImVec2& origin) {
  ImGui::TextUnformatted(title);
  const ImVec2 avail(ImGui::GetContentRegionAvail().x,
                     cellHeight - ImGui::GetTextLineHeightWithSpacing());
  const ImVec2 size = raisim_examples::fitToAspect(avail, float(kWidth) / kHeight);
  origin = ImGui::GetCursorScreenPos();
  ImGui::Image((ImTextureID)(intptr_t)texture, size, ImVec2(0, bottomRowFirst ? 1.f : 0.f),
               ImVec2(1, bottomRowFirst ? 0.f : 1.f));
  return size;
}

void run(ExampleApp& app) {
  auto world = std::make_shared<raisim::World>();
  world->setTimeStep(1.0 / 60.0);
  const int32_t floorClass = world->addSegmentationClass("floor");
  const int32_t crateClass = world->addSegmentationClass("crate");
  const int32_t ballClass = world->addSegmentationClass("ball");
  const int32_t pillarClass = world->addSegmentationClass("pillar");
  auto* ground = world->addGround();
  ground->setAppearance("0.42,0.45,0.48,1.0");
  ground->setSegmentationLabel(floorClass);
  placeStatic(world->addBox(0.6, 0.6, 0.6, 1.0), crateClass, "0.85,0.45,0.2,1.0", 3.2, -1.2, 0.3);
  placeStatic(world->addCylinder(0.2, 2.0, 1.0), pillarClass, "0.3,0.65,0.4,1.0", 4.5, 1.4, 1.0);
  placeStatic(world->addCylinder(0.2, 2.0, 1.0), pillarClass, "0.3,0.65,0.4,1.0", 5.5, -0.5, 1.0);
  auto* movingCrate =
      placeStatic(world->addBox(0.6, 0.6, 0.6, 1.0), crateClass, "0.2,0.5,0.95,1.0", 3.5, 0., 0.3);
  auto* ball =
      placeStatic(world->addSphere(0.35, 1.0), ballClass, "0.95,0.8,0.15,1.0", 2.4, 0., 0.35);

  auto* rig = world->addArticulatedSystem(rigUrdf());
  auto* rgb = sensorOf<raisim::RGBCamera>(rig, "rgb");
  auto* segmentation = sensorOf<raisim::SegmentationCamera>(rig, "segmentation");
  auto* normal = sensorOf<raisim::NormalCamera>(rig, "normal");
  auto* flow = sensorOf<Flow>(rig, "flow");

  raisin::RayraiWindow viewer(world, kWidth, kHeight);
  viewer.setRenderQualitySettings(raisin::RayraiWindow::defaultRenderQualitySettings(
      raisin::RayraiWindow::RenderQualityPreset::Balanced));
  raisim_examples::setRayraiBackgroundColorRgb255(viewer, {150, 175, 205, 255});
  viewer.setFogDensity(0.f);
  raisin::Camera rgbView(*rgb);
  raisin::RayraiWindow::RenderOverrides overrides;
  overrides.drawCoordinateFrames = false;
  overrides.drawPointClouds = false;
  overrides.drawVisualizationObjects = false;
  overrides.drawWeatherEffects = false;

  ImageTexture segmentationTexture, normalTexture, flowTexture;
  std::vector<unsigned char> rgba;
  std::vector<raisim::BoundingBox2D> boxes;
  float flowScale = 6.f;
  std::string exportMessage;
  while (!app.quit) {
    app.processEvents();
    if (app.quit) break;
    const double t = world->getWorldTime();
    rig->setGeneralizedCoordinate({0.35 * std::sin(0.5 * t)});
    movingCrate->setPosition(3.5, 1.5 * std::sin(0.8 * t), 0.3);
    movingCrate->setOrientation(std::cos(0.35 * t), 0., 0., std::sin(0.35 * t));
    ball->setPosition(2.4 + 0.5 * std::cos(1.1 * t), -0.3 + 0.5 * std::sin(1.1 * t), 0.35);
    world->integrate();

    segmentation->update(*world);
    normal->update(*world);
    flow->update(*world);
    viewer.renderWithExternalCamera(*rgb, rgbView, overrides);
    raisim::computeBoundingBoxes2D(*segmentation, boxes);
    raisim::SegmentationCamera::colorize(segmentation->getLabelImage(), rgba, {0, 0, 0, 255});
    segmentationTexture.upload(rgba);
    colorizeNormals(normal->getNormalArray(), rgba);
    normalTexture.upload(rgba);
    colorizeFlow(*flow, flowScale, rgba);
    flowTexture.upload(rgba);

    app.beginFrame();
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("Ground truth", nullptr,
                 ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                     ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings);
    ImGui::SetNextItemWidth(220);
    ImGui::SliderFloat("Flow for full color", &flowScale, 0.5f, 20.f, "%.1f px");
    ImGui::SameLine();
    if (ImGui::Button("Export to temp dir")) {
      try {
        exportMessage = "Wrote rgb.png, flow.flo, flow_kitti.png, normals.png and "
                        "instances.json to " +
                        exportGroundTruth(*world, *rgb, rgbView, *segmentation, *normal, *flow);
      } catch (const std::exception& error) {
        exportMessage = std::string("Export failed: ") + error.what();
      }
      std::cout << exportMessage << '\n';
    }
    ImGui::SameLine();
    ImGui::TextUnformatted(exportMessage.c_str());
    if (ImGui::BeginTable("Images", 2, ImGuiTableFlags_SizingStretchSame)) {
      const float rowHeight = 0.5f * (ImGui::GetContentRegionAvail().y - 8.f);
      ImVec2 origin;
      ImGui::TableNextRow(0, rowHeight);
      ImGui::TableNextColumn();
      const ImVec2 size = showImage("RGB (rayrai) with tight 2D boxes", rgbView.getFinalTexture(),
                                    true, rowHeight, origin);
      drawBoxes(boxes, *world, floorClass, origin, size);
      ImGui::TableNextColumn();
      showImage("Segmentation labels", segmentationTexture.texture(), false, rowHeight, origin);
      ImGui::TableNextRow(0, rowHeight);
      ImGui::TableNextColumn();
      showImage("Normals in the camera frame, (n + 1) / 2", normalTexture.texture(), false,
                rowHeight, origin);
      ImGui::TableNextColumn();
      showImage("Backward optical flow: hue = direction, saturation = length",
                flowTexture.texture(), false, rowHeight, origin);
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
  if (!app.init("Rayrai Ground Truth", 1200, 820)) return 1;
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

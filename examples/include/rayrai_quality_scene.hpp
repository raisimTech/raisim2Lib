#pragma once

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <glm/gtc/constants.hpp>
#include <glm/gtc/quaternion.hpp>

#include "example_resources.hpp"
#include "raisim/World.hpp"
#include "rayrai/BeveledMesh.hpp"
#include "rayrai/CameraRig.hpp"
#include "rayrai/RoboticsMaterials.hpp"
#include "rayrai/example_common.hpp"

namespace quality_scene {

using Window = raisin::RayraiWindow;
using Part = std::shared_ptr<raisin::Visuals>;
using Vec = glm::vec3;
using Material = raisin::Material;
constexpr float kTau = glm::two_pi<float>();
constexpr Vec kUp{0.f, 0.f, 1.f};

inline Material paint(Vec color, float metallic = 0.f, float roughness = .5f) {
  return Material::pbr("Finish", glm::vec4(color, 1.f), metallic, roughness);
}

inline Material glow(Vec color, float brightness) {
  auto material = paint(color);
  material.emissiveFactor = color;
  material.emissiveStrength = brightness;
  return material;
}

inline void rotate(const Part& part, float angle, Vec axis = kUp) {
  const auto q = glm::angleAxis(angle, axis);
  part->setOrientation(q.w, q.x, q.y, q.z);
}

inline glm::quat gltfOrientation(float yaw = 0.f) {
  return glm::angleAxis(yaw, kUp) * glm::angleAxis(kTau / 4.f, Vec{1, 0, 0});
}

inline void orientModel(const Part& part, float yaw) {
  const auto q = gltfOrientation(yaw);
  part->setOrientation(q.w, q.x, q.y, q.z);
}

class Scene {
 public:
  explicit Scene(std::shared_ptr<raisim::World> world) : viewer(std::move(world), 1280, 800) {
    viewer.setLinearHdrRenderingEnabled(true);
    viewer.setRenderQualityPreset(raisin::RenderQualityPreset::Ultra);
  }

  Part model(char* binary, const std::string& path, Vec position = Vec(0.f), float yaw = 0.f) {
    auto part = viewer.addVisualMesh(path, exampleRscPath(binary, path));
    part->setPosition(position);
    orientModel(part, yaw);
    return part;
  }

  Part mesh(const raisin::VisualMeshList& geometry, Vec position, const Material& material) {
    auto part = viewer.addVisualCustomMesh(nextName(), geometry, glm::vec4(1.f), false);
    part->setPosition(position);
    part->setMaterialOverride(material);
    return part;
  }

  Part box(Vec position, Vec size, const Material& material, float radius = 0.f) {
    if (radius > 0.f) return mesh(raisin::beveledBox(size, radius), position, material);
    auto part = viewer.addVisualBox(nextName(), size.x, size.y, size.z);
    part->setPosition(position);
    part->setMaterialOverride(material);
    return part;
  }

  Part disk(Vec center, float radius, float height, const Material& material, float bevel) {
    return mesh(raisin::beveledCylinder(radius, height, bevel, 4, 128), center, material);
  }

  void light(Vec position, Vec target, glm::vec2 size, Vec color) {
    Window::AdditionalLight panel;
    panel.type = raisin::LightType::AREA;
    panel.position = position;
    panel.direction = glm::normalize(target - position);
    panel.areaRight = glm::normalize(glm::cross(panel.direction, kUp));
    panel.areaUp = glm::cross(panel.areaRight, panel.direction);
    panel.areaSize = size;
    panel.diffuse = color;
    panel.specular = color * .65f;
    panel.linear = panel.quadratic = 0.f;
    panel.castsShadows = false;
    panels.push_back(panel);
  }

  raisin::RoboticsMaterials finishes;
  Window viewer;
  std::vector<Window::AdditionalLight> panels;

 private:
  std::string nextName() { return "Part " + std::to_string(++count_); }
  int count_ = 0;
};

template <typename Build>
int run(int argc, char** argv, const char* title, Build build, std::string_view extraUsage = {}) {
  bool baseline = false, paused = false, guided = true;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--baseline") baseline = true;
    else if (arg == "--still") paused = true;
    else {
      std::cerr << "Usage: " << argv[0] << " [--baseline] [--still]" << extraUsage << '\n';
      return 2;
    }
  }
  ExampleApp app;
  if (!app.init(title, 1280, 800)) return 1;
  ImGui::GetIO().IniFilename = nullptr;
  {
    auto world = std::make_shared<raisim::World>();
    Scene scene(world);
    scene.viewer.setAsyncMeshLoadingEnabled(false);
    auto animate = build(scene, *world);
    auto& viewer = scene.viewer;
    const auto enhanced = viewer.getRenderQualitySettings();
    auto neutral = Window::defaultRenderQualitySettings(raisin::RenderQualityPreset::Balanced);
    neutral.backgroundColorRgb255 = enhanced.backgroundColorRgb255;
    neutral.proceduralSkyBackgroundEnabled = enhanced.proceduralSkyBackgroundEnabled;
    neutral.mainLightDirection = enhanced.mainLightDirection;
    neutral.shadowOrthoHalfSize = enhanced.shadowOrthoHalfSize;
    neutral.shadowCenterOffset = enhanced.shadowCenterOffset;
    neutral.reflectiveGround = false;
    neutral.waterScreenSpaceReflections = false;
    const auto compare = [&] {
      viewer.setRenderQualitySettings(baseline ? neutral : enhanced);
      if (!baseline) {
        for (const auto& panel : scene.panels) viewer.addAdditionalLight(panel);
      }
      SDL_SetWindowTitle(app.window, (std::string(title) + (baseline ? " | Neutral" : " | Enhanced") +
                                    " | B compare   P pause   C camera").c_str());
    };
    compare();
    float time = 0.f;
    while (!app.quit) {
      app.processEvents();
      if (app.quit) break;
      app.beginFrame();
      if (ImGui::IsKeyPressed(ImGuiKey_B, false)) {
        baseline = !baseline;
        compare();
      }
      if (ImGui::IsKeyPressed(ImGuiKey_P, false)) paused = !paused;
      if (ImGui::IsKeyPressed(ImGuiKey_C, false)) guided = !guided;
      const float dt = paused ? 0.f : app.capture.active() ? 1.f / 30.f : std::min(.1f, ImGui::GetIO().DeltaTime);
      const auto shot = animate(time, dt);
      if (guided) shot.apply(viewer.getCamera());
      app.renderViewer(viewer);
      app.endFrame();
      time += dt;
    }
  }
  app.shutdown();
  return 0;
}

}  // namespace quality_scene

#pragma once

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <string_view>
#include <vector>

#include "raisim/World.hpp"
#include "rayrai/CameraRig.hpp"
#include "rayrai/PhysicsSnapshot.hpp"
#include "rayrai/example_common.hpp"

namespace contact_demo {

inline void plot(const char* label, const std::vector<float>& samples, float low, float high) {
  ImGui::TextUnformatted(label);
  if (samples.empty()) return;
  ImGui::PushID(ImGui::TableGetColumnIndex());
  ImGui::PlotLines("##trace", samples.data(), static_cast<int>(samples.size()), 0, nullptr,
                   low, high, ImVec2(-1, 80));
  ImGui::PopID();
}

template <class Scene>
int run(int argc, char** argv, const char* title, const raisin::CameraShot& shot) {
  Scene scene;
  if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
    for (int pass = 0; pass < 2; ++pass) {
      scene.reset();
      for (int i = 0; i < Scene::steps; ++i) scene.step(i);
      if (!scene.check()) {
        std::cerr << title << " failed its physics check on run " << pass + 1 << '\n';
        return 1;
      }
    }
    return 0;
  }

  scene.reset();
  ExampleApp app;
  if (!app.init(title, 1152, 720)) return 1;
  ImGui::GetIO().IniFilename = nullptr;
  raisin::PhysicsSnapshotCapture capture;
  auto viewer = std::make_unique<raisin::RayraiWindow>(std::make_shared<raisim::World>(), 1152, 720);
  viewer->setRenderQualityPreset(raisin::RenderQualityPreset::Balanced);
  viewer->setEnvironmentPreset(raisin::EnvironmentPreset::StudioDark, shot.subject,
                               glm::length(shot.eye - shot.subject) * .5f);
  shot.apply(viewer->getCamera());

  int step = 0;
  bool paused = false;
  while (!app.quit) {
    app.processEvents();
    if (app.quit) break;
    if (!paused) {
      const int end = std::min(step + Scene::stepsPerFrame, Scene::steps);
      for (; step < end; ++step) scene.step(step);
    }
    viewer->applyPhysicsSnapshot(capture.capture(scene.world));
    app.beginFrame();
    app.renderViewer(*viewer);

    const auto size = ImGui::GetIO().DisplaySize;
    ImGui::SetNextWindowPos({0, size.y}, ImGuiCond_Always, {0, 1});
#ifdef __EMSCRIPTEN__
    constexpr float footerHeight = 40.f;
#else
    constexpr float footerHeight = 0.f;
#endif
    ImGui::SetNextWindowSize({size.x, 182.f + footerHeight});
    ImGui::Begin("Contact", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove);
    ImGui::Text("%s    /    %.1f ms", title, step * scene.world.getTimeStep() * 1000.);
    ImGui::SameLine();
    bool restart = ImGui::Button("Replay");
    if (step < Scene::steps) {
      ImGui::SameLine();
      if (ImGui::Button(paused ? "Resume" : "Pause")) paused = !paused;
    }
    ImGui::Separator();
    if (ImGui::BeginTable("Measurements", 3, ImGuiTableFlags_BordersInnerV)) {
      ImGui::TableNextColumn();
      restart |= scene.panel(*viewer);
      ImGui::EndTable();
    }
    ImGui::End();
    app.endFrame();
    if (restart) {
      scene.reset();
      step = 0;
      paused = false;
    }
  }
  viewer.reset();
  app.shutdown();
  return 0;
}

}

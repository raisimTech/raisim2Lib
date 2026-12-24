// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
#pragma once

#include "rayrai/RayraiWindow.hpp"
#include "rayrai/TextureBindingCache.hpp"
#include "rayrai/example_common.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace path_example {
inline int samplesPerFrame(const ExampleApp& app) {
#ifdef __EMSCRIPTEN__
  return 1;
#else
  return app.capture.active() ? 16 : 2;
#endif
}

inline void beginPanel(const char* title) {
  ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
  ImGui::SetNextWindowSize(ImVec2(340, 0), ImGuiCond_FirstUseEver);
  ImGui::SetNextWindowCollapsed(ImGui::GetIO().DisplaySize.x < 760, ImGuiCond_FirstUseEver);
  ImGui::Begin(title);
  ImGui::PushItemWidth(150);
}

inline void render(ExampleApp& app, raisin::RayraiWindow& viewer) {
#ifdef __EMSCRIPTEN__
  auto viewport = app.beginViewport();
  const float scale = std::min(1.f, 640.f / std::max(viewport.width, viewport.height));
  viewport.width = std::max(1, int(viewport.width * scale));
  viewport.height = std::max(1, int(viewport.height * scale));
  viewport.x *= scale;
  viewport.y *= scale;
  app.endViewport(viewer, viewport);
#else
  app.renderViewer(viewer);
#endif
}

inline bool controls(const raisin::RayraiWindow& viewer, raisin::RenderQualitySettings& q) {
  ImGui::Text("Accumulated %d paths per pixel", viewer.pathTracingSampleCount());
  bool changed = ImGui::Checkbox("Path tracing", &q.pathTracingEnabled);
  changed |= ImGui::SliderInt("Paths per frame", &q.pathTracingSamples, 1, 16);
  changed |= ImGui::SliderInt("Bounces", &q.pathTracingMaxBounces, 1, 24);
#ifndef __EMSCRIPTEN__
  changed |= ImGui::Checkbox("Denoise", &q.pathTracingDenoise);
#endif
  return changed;
}

struct Textures {
  Textures() = default;
  Textures(const Textures&) = delete;
  Textures& operator=(const Textures&) = delete;
  std::vector<unsigned> ids;
  ~Textures() {
    for (auto id : ids) raisin::deleteTextureAndInvalidateCache(id);
  }

  template <typename Sample>
  unsigned make(int w, int h, Sample sample) {
    std::vector<unsigned char> pixels(size_t(w) * h * 4);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        glm::vec3 c = glm::clamp(sample((x + .5f) / w, (y + .5f) / h), 0.f, 1.f);
        for (int i = 0; i < 3; ++i) pixels[(y * w + x) * 4 + i] = static_cast<unsigned char>(255 * c[i] + .5f);
        pixels[(y * w + x) * 4 + 3] = 255;
      }
    raisin::ScopedTextureBindingRestore restore;
    unsigned id;
    gl::glGenTextures(1, &id);
    ids.push_back(id);
    gl::glBindTexture(gl::GL_TEXTURE_2D, id);
    gl::glTexImage2D(gl::GL_TEXTURE_2D, 0, gl::GL_RGBA8, w, h, 0, gl::GL_RGBA, gl::GL_UNSIGNED_BYTE,
                     pixels.data());
    gl::glGenerateMipmap(gl::GL_TEXTURE_2D);
    if (gl::glGetError() != gl::GL_NO_ERROR) throw std::runtime_error("Could not upload procedural texture");
    return id;
  }
};

inline void benchmark(raisin::RayraiWindow& viewer, raisin::RenderQualitySettings q, int batchSize) {
  using Clock = std::chrono::steady_clock;
  const auto render = [&] {
    viewer.update(1280, 800, false, 0, 0, false);
    gl::glFinish();
  };
  auto& camera = viewer.getCamera();
  const glm::vec3 start = camera.position;
  for (bool trace : {false, true}) {
    q.pathTracingEnabled = trace;
    q.pathTracingSamples = 1;
    viewer.setPathTracingSettings(q);
    std::array<double, 3> runs;
    for (auto& ms : runs) {
      std::array<double, 128> times;
      for (int i = -24; i < int(times.size()); ++i) {
        camera.position = start + glm::vec3(.018f * std::sin(.098f * i), 0, 0);
        auto t = Clock::now();
        render();
        if (i >= 0) times[i] = std::chrono::duration<double, std::milli>(Clock::now() - t).count();
        if (viewer.pathTracingSampleCount() != int(trace))
          throw std::runtime_error("Unexpected path count during camera motion");
      }
      std::sort(times.begin(), times.end());
      ms = (times[63] + times[64]) * .5;
    }
    std::sort(runs.begin(), runs.end());
    std::cout << (trace ? "One path per pixel" : "Raster") << "  " << runs[1] << " ms  " << 1000 / runs[1]
              << " FPS" << std::endl;
  }
  camera.position = start;
  q.pathTracingSamples = batchSize;
  viewer.setPathTracingSettings(q);
  auto t = Clock::now();
  for (int paths = 0; paths < q.pathTracingMaxSamples; paths += q.pathTracingSamples) {
    render();
    if (viewer.pathTracingSampleCount() != std::min(paths + q.pathTracingSamples, q.pathTracingMaxSamples))
      throw std::runtime_error("Unexpected accumulation for still frame");
  }
  std::cout << q.pathTracingMaxSamples << " paths per pixel  "
            << std::chrono::duration<double, std::milli>(Clock::now() - t).count() << " ms" << std::endl;
}
}

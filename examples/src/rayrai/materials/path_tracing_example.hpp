// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
#pragma once

#include "rayrai/RayraiWindow.hpp"
#include "rayrai/TextureBindingCache.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace path_example {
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

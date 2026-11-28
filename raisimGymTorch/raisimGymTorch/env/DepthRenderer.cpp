//----------------------------//
// This file is part of RaiSim//
// Copyright 2020, RaiSim Tech//
//----------------------------//

#include "DepthRenderer.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include <SDL.h>

#include "VideoRecorder.hpp"
#include "raisim/World.hpp"
#include "raisim/sensors/DepthSensor.hpp"
#include "rayrai/RayraiWindow.hpp"
#include "rayrai/SensorBatchRenderer.hpp"

namespace raisim {

struct DepthRenderer::Impl {
  SDL_Window* window = nullptr;
  SDL_GLContext context = nullptr;
  std::unique_ptr<raisin::SensorBatchRenderer> renderer;
  std::string status = "not started";

  ~Impl() {
    if (context == nullptr) return;
    SDL_Window* previousWindow = SDL_GL_GetCurrentWindow();
    SDL_GLContext previousContext = SDL_GL_GetCurrentContext();
    makeCurrent();
    renderer.reset();
    SDL_GL_DeleteContext(context);
    if (window != nullptr) SDL_DestroyWindow(window);
    if (previousContext != nullptr && previousContext != context && previousWindow != nullptr &&
        previousWindow != window)
      raisin::RayraiWindow::makeOffscreenContextCurrent(previousWindow, previousContext);
  }

  void makeCurrent() {
    if (SDL_GL_GetCurrentContext() != context)
      raisin::RayraiWindow::makeOffscreenContextCurrent(window, context);
  }
};

DepthRenderer::DepthRenderer() : impl_(std::make_unique<Impl>()) {}
DepthRenderer::~DepthRenderer() = default;

bool DepthRenderer::start() {
  if (impl_->renderer) return true;
  if (!openGlAvailable(impl_->status)) return false;
  raisin::RayraiWindow::createOffscreenGlContext(impl_->window, impl_->context,
                                                 "raisimgym_depth");
  impl_->makeCurrent();
  impl_->renderer = std::make_unique<raisin::SensorBatchRenderer>();
  impl_->status = "rendering";
  return true;
}

void DepthRenderer::addWorld(World& world, const std::vector<DepthCamera*>& cameras) {
  if (!impl_->renderer) throw std::logic_error("DepthRenderer::addWorld() before start()");
  impl_->makeCurrent();
  const size_t index = impl_->renderer->addWorld(world);
  for (auto* camera : cameras) impl_->renderer->addDepthCamera(index, *camera);
  if (impl_->renderer->depthGroups().size() > 1)
    throw std::invalid_argument("every depth camera must have the same resolution");
}

void DepthRenderer::capture(std::size_t world) { impl_->renderer->capture(world); }

void DepthRenderer::render(float* depth, std::size_t size) {
  if (cameraCount() == 0) throw std::logic_error("DepthRenderer::render() without depth cameras");
  impl_->makeCurrent();
  impl_->renderer->render();
  const auto& images = impl_->renderer->depthGroups().front().depth;
  if (size != images.size())
    throw std::invalid_argument("the depth array holds " + std::to_string(size) +
                                " values instead of " + std::to_string(images.size()));
  std::memcpy(depth, images.data(), size * sizeof(float));
}

std::size_t DepthRenderer::cameraCount() const {
  return impl_->renderer ? impl_->renderer->depthCameraCount() : 0;
}

int DepthRenderer::width() const {
  return cameraCount() ? impl_->renderer->depthGroups().front().width : 0;
}

int DepthRenderer::height() const {
  return cameraCount() ? impl_->renderer->depthGroups().front().height : 0;
}

const std::string& DepthRenderer::status() const { return impl_->status; }

}  // namespace raisim

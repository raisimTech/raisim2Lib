//----------------------------//
// This file is part of RaiSim//
// Copyright 2020, RaiSim Tech//
//----------------------------//

#ifndef SRC_RAISIMGYM_DEPTHRENDERER_HPP
#define SRC_RAISIMGYM_DEPTHRENDERER_HPP

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace raisim {

class World;
class DepthCamera;

/// Renders the depth cameras of every environment together on the GPU, with rayrai's
/// SensorBatchRenderer, in an OpenGL context of its own.
///
/// Every camera must have the same resolution. Images are noise-free optical depths in
/// meters, 0 where nothing was hit, each starting at its top row.
class DepthRenderer {
 public:
  DepthRenderer();
  ~DepthRenderer();
  DepthRenderer(const DepthRenderer&) = delete;
  DepthRenderer& operator=(const DepthRenderer&) = delete;

  /// Create the OpenGL context. Returns false, with the reason in status(), when none can be
  /// created.
  bool start();
  /// Add an environment's World and its cameras, in the order their images are written.
  void addWorld(World& world, const std::vector<DepthCamera*>& cameras);
  /// Capture a World's render state and camera poses. Different Worlds may be captured from
  /// different threads at once, but not while render() runs.
  void capture(std::size_t world);
  /// Render every camera and copy the images, camera after camera, into `depth`.
  void render(float* depth, std::size_t size);

  [[nodiscard]] std::size_t cameraCount() const;
  [[nodiscard]] int width() const;
  [[nodiscard]] int height() const;
  [[nodiscard]] const std::string& status() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace raisim

#endif  // SRC_RAISIMGYM_DEPTHRENDERER_HPP

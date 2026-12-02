// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
// Appearance randomization of many environments rendered together: every World draws a new light,
// background and object colors per episode, while its depth images stay exactly the same.
#include <SDL.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "raisim/World.hpp"
#include "raisim/sensors/DepthSensor.hpp"
#include "raisim/sensors/RGBSensor.hpp"
#include "rayrai/PngWriter.hpp"
#include "rayrai/RayraiWindow.hpp"
#include "rayrai/SensorBatchRenderer.hpp"

namespace {
constexpr int kWorlds = 8, kEpisodes = 4;
constexpr int kWidth = 160, kHeight = 120;
using Batch = raisin::SensorBatchRenderer;

struct Environment {
  std::unique_ptr<raisim::World> world;
  raisim::RGBCamera* rgb = nullptr;
  raisim::DepthCamera* depth = nullptr;
};

std::string rigUrdf() {
  const std::string mount = "<origin xyz='0 0 0' rpy='0 0.35 0'/><camera horizontal_fov='1.2'>"
                            "<image width='160' height='120'/><clip near='0.05' far='20'/>"
                            "</camera>";
  return "<robot name='rig'><link name='world'/><link name='eye'><inertial><mass value='1'/>"
         "<inertia ixx='0.01' iyy='0.01' izz='0.01' ixy='0' ixz='0' iyz='0'/></inertial>"
         "<sensor name='rgb' type='rgb' update_rate='30'>" + mount + "</sensor>"
         "<sensor name='depth' type='depth' update_rate='30'><data/>" + mount + "</sensor>"
         "</link><joint name='mount' type='fixed'><origin xyz='0 0 1.2'/><parent link='world'/>"
         "<child link='eye'/></joint></robot>";
}

template <class Body>
void placeStatic(Body* body, const char* appearance, double x, double y, double z) {
  body->setBodyType(raisim::BodyType::STATIC);
  body->setPosition(x, y, z);
  body->setAppearance(appearance);
}

Environment makeEnvironment() {
  Environment env;
  env.world = std::make_unique<raisim::World>();
  auto& world = *env.world;
  world.addGround()->setAppearance("0.55,0.55,0.52,1.0");
  placeStatic(world.addBox(0.6, 0.6, 0.6, 1.0), "0.85,0.2,0.15,1.0", 2.6, -0.7, 0.3);
  placeStatic(world.addSphere(0.35, 1.0), "0.95,0.8,0.15,1.0", 2.2, 0.5, 0.35);
  placeStatic(world.addCylinder(0.25, 1.4, 1.0), "0.15,0.45,0.9,1.0", 3.5, 0.9, 0.7);
  placeStatic(world.addBox(0.4, 1.2, 0.3, 1.0), "0.2,0.7,0.35,1.0", 3.2, -0.1, 0.15);
  auto* rig = world.addArticulatedSystem(rigUrdf());
  for (auto* set : rig->getSensorSets()) {
    if (auto* rgb = set->getSensor<raisim::RGBCamera>("rgb")) env.rgb = rgb;
    if (auto* depth = set->getSensor<raisim::DepthCamera>("depth")) env.depth = depth;
  }
  if (!env.rgb || !env.depth) throw std::runtime_error("the rig has no cameras");
  return env;
}

Batch::AppearanceRandomization randomization() {
  Batch::AppearanceRandomization r;
  r.seed = 2026;
  r.lightDirectionMaxAngle = 0.6f;
  r.lightIntensityScale = Batch::Distribution::logUniform(0.5f, 2.0f);
  r.lightTemperature = Batch::Distribution::uniform(3000.f, 9000.f);
  r.ambientScale = Batch::Distribution::uniform(0.5f, 1.5f);
  r.backgroundMix = Batch::Distribution::uniform(0.f, 0.8f);
  r.hueShift = Batch::Distribution::uniform(-0.15f, 0.15f);
  r.saturationScale = Batch::Distribution::normal(1.f, 0.25f, 0.4f, 1.6f);
  r.valueScale = Batch::Distribution::uniform(0.7f, 1.3f);
  r.colorMix = Batch::Distribution::uniform(0.f, 0.35f);
  return r;
}

void printAppearance(uint64_t episode, const Batch::AppearanceSample& sample) {
  const auto& l = sample.lighting;
  std::printf("episode %llu, world 0: light direction (%.2f, %.2f, %.2f), light color "
              "(%.2f, %.2f, %.2f), ambient (%.2f, %.2f, %.2f), background (%.2f, %.2f, %.2f)\n",
              static_cast<unsigned long long>(episode), l.lightDirection[0], l.lightDirection[1],
              l.lightDirection[2], l.lightColor[0], l.lightColor[1], l.lightColor[2], l.ambient[0],
              l.ambient[1], l.ambient[2], l.background[0], l.background[1], l.background[2]);
}

void render(const std::filesystem::path& out) {
  std::vector<Environment> environments;
  for (int i = 0; i < kWorlds; ++i) environments.push_back(makeEnvironment());
  Batch batch;
  for (auto& env : environments) {
    const size_t world = batch.addWorld(*env.world);
    batch.addRgbCamera(world, *env.rgb);
    batch.addDepthCamera(world, *env.depth);
  }
  batch.setAppearanceRandomization(randomization());

  std::vector<unsigned char> grid(size_t(kWorlds) * kWidth * kEpisodes * kHeight * 4);
  std::vector<float> firstDepth;
  float largestDepthChange = 0.f;
  for (uint64_t episode = 0; episode < uint64_t(kEpisodes); ++episode) {
    for (size_t world = 0; world < environments.size(); ++world) {
      batch.randomizeAppearance(world, episode);
      batch.capture(world);
    }
    batch.render();
    printAppearance(episode, batch.appearance(0));

    const auto& rgb = batch.rgbGroups().front();
    const size_t imageBytes = size_t(kWidth) * kHeight * 4;
    for (size_t image = 0; image < rgb.cameras.size(); ++image) {
      const size_t column = rgb.cameras[image];
      for (int row = 0; row < kHeight; ++row) {
        const unsigned char* source =
            rgb.bgra.data() + image * imageBytes + size_t(row) * kWidth * 4;
        unsigned char* target =
            grid.data() + ((episode * kHeight + row) * kWorlds + column) * kWidth * 4;
        for (int x = 0; x < kWidth; ++x) {
          target[4 * x] = source[4 * x + 2];
          target[4 * x + 1] = source[4 * x + 1];
          target[4 * x + 2] = source[4 * x];
          target[4 * x + 3] = 255;
        }
      }
    }
    const auto& depth = batch.depthGroups().front().depth;
    if (firstDepth.empty()) firstDepth = depth;
    for (size_t i = 0; i < depth.size(); ++i)
      largestDepthChange = std::max(largestDepthChange, std::abs(depth[i] - firstDepth[i]));
  }
  const auto file = out / "domain_randomization.png";
  if (!raisin::writeRgbaPng(file, kWorlds * kWidth, kEpisodes * kHeight, grid.data()))
    throw std::runtime_error("Cannot write " + file.string());
  std::cout << "Saved " << file.string() << ": rows are episodes 0 to " << kEpisodes - 1
            << ", columns are Worlds 0 to " << kWorlds - 1 << '\n'
            << "Largest depth change between episodes: " << largestDepthChange << " m\n";
}
}  // namespace

int main() {
  const auto out = std::filesystem::current_path();
  SDL_Window* window = nullptr;
  SDL_GLContext context = nullptr;
  int result = 0;
  try {
    raisin::RayraiWindow::createOffscreenGlContext(window, context, "domain randomization");
    render(out);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    result = 1;
  }
  if (context) SDL_GL_DeleteContext(context);
  if (window) SDL_DestroyWindow(window);
  SDL_Quit();
  return result;
}

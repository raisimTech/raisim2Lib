// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
#include "glass_geometry.hpp"
#include "path_tracing_example.hpp"
#include "rayrai/Visuals.hpp"
#include "rayrai/example_common.hpp"
#include <array>
#include <cmath>
#include <utility>
#include <iostream>
#include <string>

namespace {
using namespace raisin;
using Vec = glm::vec3;

Vec windowPane(float u, float v) {
  const float x = u - .5f, y = v - .5f;
  const float r = std::sqrt(x * x + y * y);
  const float petals = std::cos(6.f * std::atan2(y, x));
  const float border = .23f + .08f * petals;
  if (std::abs(r - border) < .014f || std::abs(r - .085f) < .008f ||
      std::abs(r - .37f) < .012f || (r > border && petals < -.965f))
    return Vec(0);
  if (r < .085f) return {1.f, .7f, .25f};
  if (r < border) return {1.f, .25f, .04f};
  return r < .37f ? Vec(.012f, .22f, .95f) : Vec(.04f, .67f, .63f);
}

void run(ExampleApp& app, bool benchmark, bool projected, bool raster) {
  raisim::World world;
  path_example::Textures textures;
  RayraiWindow viewer(world, 1280, 800, RayraiWindow::ThreadingMode::SingleThread);
  auto q = RenderQualitySettings::preset(RenderQualityPreset::High);
  q.pathTracingEnabled = !raster;
  q.pathTracingSamples = 2;
  q.pathTracingMaxSamples = 4096;
  q.pathTracingMaxBounces = 10;
  q.proceduralSkyBackgroundEnabled = q.addViewerFillLights = q.reflectiveGround = false;
  q.autoExposureEnabled = q.bloomEnabled = q.depthOfFieldEnabled = q.heightFogEnabled = false;
  q.fogDensity = 0;
  q.depthOfFieldFocusDistance = 7.8f;
  q.volumetricFogEnabled = q.volumetricLightingEnabled = projected;
  q.volumetricLocalLightStrength = .85f;
  q.volumetricFogDensity = .025f;
  q.volumetricFogNoiseStrength = 0.f;
  q.volumetricFogAnisotropy = .2f;
  q.mainLightAmbient = {.045f, .06f, .09f};
  q.mainLightDiffuse = q.mainLightSpecular = Vec(0);
  q.pbrExposure = 1.f;
  AdditionalLight spot;
  spot.type = LightType::SPOT;
  spot.position = {-3.8f, -3.f, 3.2f};
  spot.direction = glm::normalize(Vec(0.f, .5f, 1.3f) - spot.position);
  spot.spotInnerCos = .91f;
  spot.spotOuterCos = .84f;
  spot.projectorStrength = 1.f;
  float intensity = 10.f;
  const auto updateLighting = [&] {
    viewer.setRenderQualitySettings(q);
    if (projected) {
      if (!spot.projectorMap) spot.projectorMap = textures.make(512, 512, windowPane);
      spot.diffuse = spot.specular = Vec(intensity);
      viewer.addAdditionalLight(spot);
    }
  };
  updateLighting();
  viewer.setLinearHdrRenderingEnabled(true);

  const auto paint = [](Vec c, float metal, float roughness) {
    return Material::pbr("finish", {c,1}, metal, roughness);
  };
  const auto place = [](const auto& v, Vec p, const Material& m) {
    v->setPosition(p.x, p.y, p.z);
    v->setMaterialOverride(m);
    v->setDetectable(true);
    return v;
  };
  const auto box = [&](std::string name, Vec p, Vec size, const Material& m) {
    return place(viewer.addVisualBox(name, size.x, size.y, size.z, glm::vec4(1)), p, m);
  };
  const auto mesh = [&](std::string name, Vec p, const glass_example::Geometry& g, const Material& m) {
    return place(viewer.addVisualCustomMesh(name, g.meshes(), glm::vec4(1)), p, m);
  };
  const auto brass = paint({.9f,.53f,.17f}, 1, .21f);
  const auto porcelain = paint({.81f,.76f,.69f}, 0, .26f);
  const auto slate = paint({.038f,.064f,.094f}, .24f, .35f);
  const auto teal = paint({.017f,.22f,.195f}, .32f, .24f);
  const auto glass = Material::glass("lagoon", 1, {.13f,.8f,.86f}, .85f, .015f);
  box("floor", {0,0,-.08f}, {16,16,.16f}, slate);
  box("wall", {0,3.25f,3}, {18,.2f,8}, slate);
  for (int i = -32; i <= 32; ++i)
    box("flute" + std::to_string(i), {.19f*i,3.10f,3}, {.125f,.15f,7}, i % 12 ? slate : brass);
  const auto pedestal = [&](std::string name, Vec p, float r, float h, const Material& m) {
    mesh(name, p, glass_example::lathe({{0,0},{r,0},{r,h-.025f},{r-.025f,h},{0,h}}, 128), m);
    mesh(name + " trim", p, glass_example::lathe({{r,.045f},{r+.004f,.045f},{r+.004f,.064f},{r,.064f}}, 128), brass);
  };
  pedestal("left", {-1.74f,.24f,0}, .9f, .57f, porcelain);
  pedestal("center", {0,.66f,0}, 1.07f, .86f, teal);
  pedestal("right", {1.72f,-.14f,0}, .91f, .28f, porcelain);
  auto ring = mesh("ring", {0,.66f,1.83f}, glass_example::torus(.725f,.245f,128,48), brass);
  const auto tilt = glm::angleAxis(-.4f, Vec(0,0,1)) * glm::angleAxis(1.5707963f, Vec(1,0,0));
  ring->setOrientation(tilt.w, tilt.x, tilt.y, tilt.z);
  place(viewer.addVisualSphere("jade", .745), {-1.74f,.24f,1.315f}, glass);
  place(viewer.addVisualSphere("gold", .33), {-.83f,-1.04f,.33f}, brass);
  auto pearl = place(viewer.addVisualSphere("pearl", .32), {.05f,.22f,1.18f}, porcelain);
  auto coral = place(viewer.addVisualSphere("coral", .64), {1.72f,-.14f,.92f}, paint({.72f,.084f,.025f}, .22f, .22f));
  mesh("bangle", {1.72f,-.14f,.42f}, glass_example::torus(.68f,.14f,128,36), glass);

  float panelPower = projected ? .16f : 1.f;
  const auto softbox = [&](std::string name, Vec p, Vec size, Vec emission) {
    auto m = paint(Vec(0), 0, 1);
    m.emissiveFactor = emission * panelPower;
    return std::make_pair(box(name, p, size, m), emission);
  };
  const std::array panels = {
    softbox("warm key", {-3.4f,-1.6f,4.1f}, {2.7f,3,.04f}, {14,11,8}),
    softbox("cool rim", {3.8f,.5f,2.5f}, {.04f,2.5f,4}, {5,8,12}),
    softbox("fill", {.5f,-8,2.4f}, {6,.04f,1.6f}, {4,4.25f,5}),
    softbox("cove", {0,2.88f,.08f}, {10,.08f,.12f}, {8,3.5f,1})
  };
  viewer.updateObjectLists();
  auto& camera = viewer.getCamera();
  camera.position = {.85f,-7.1f,3.06f};
  camera.target = {0,0,1.22f};
  camera.front = glm::normalize(camera.target - camera.position);
  camera.up = camera.worldUp = {0,0,1};
  camera.yaw = glm::degrees(std::atan2(camera.front.y, camera.front.x));
  camera.pitch = glm::degrees(std::asin(camera.front.z));
  camera.zoom = 29.f;
  camera.nearPlane = camera.zNear = .05f;
  camera.farPlane = camera.zFar = 100;
  camera.setCameraFixedTarget(false);
  camera.setCameraFixedDistance(false);
  if (benchmark) return path_example::benchmark(viewer, q, 2);
  bool finishes = false;
  bool wax = false;
  while (!app.quit) {
    app.processEvents();
    app.beginFrame();
    app.renderViewer(viewer);
    ImGui::Begin("Vulkan path tracing");
    ImGui::Text("Accumulated %d paths per pixel", viewer.pathTracingSampleCount());
    bool changed = ImGui::Checkbox("Path tracing", &q.pathTracingEnabled);
    changed |= ImGui::SliderInt("Paths per frame", &q.pathTracingSamples, 1, 16);
    changed |= ImGui::SliderInt("Bounces", &q.pathTracingMaxBounces, 1, 24);
    changed |= ImGui::Checkbox("Denoise", &q.pathTracingDenoise);
    changed |= ImGui::SliderFloat("Aperture radius (m)", &q.pathTracingApertureRadius, 0.f, .25f);
    if (q.pathTracingApertureRadius > 0.f &&
        ImGui::SliderFloat("Focus (m)", &q.depthOfFieldFocusDistance, 3.f, 14.f))
      camera.setDOFParams(q.depthOfFieldFocusDistance, 0, 0);
    bool atmosphere = ImGui::Checkbox("Volumetric fog", &q.volumetricFogEnabled);
    if (q.volumetricFogEnabled) {
      atmosphere |= ImGui::SliderFloat("Density", &q.volumetricFogDensity, 0.f, .12f);
      atmosphere |= ImGui::SliderFloat("Anisotropy", &q.volumetricFogAnisotropy, -.85f, .85f);
    }
    if (ImGui::SliderFloat("Panel brightness", &panelPower, 0.f, 1.5f)) {
      for (const auto& [panel, emission] : panels) {
        auto m = paint(Vec(0), 0, 1);
        m.emissiveFactor = emission * panelPower;
        panel->setMaterialOverride(m);
      }
    }
    bool lightChanged = ImGui::Checkbox("Patterned spotlight", &projected);
    if (projected) {
      lightChanged |= ImGui::SliderFloat("Spot intensity", &intensity, 0.f, 40.f);
      lightChanged |= ImGui::SliderFloat("Pattern strength", &spot.projectorStrength, 0.f, 1.f);
    }
    if (atmosphere || lightChanged) {
      q.volumetricLightingEnabled = q.volumetricFogEnabled;
      updateLighting();
    } else if (changed) {
      viewer.setPathTracingSettings(q);
    }
    bool changeMaterials = ImGui::Checkbox("Brushed brass, iridescence and lacquer", &finishes);
    changeMaterials |= ImGui::Checkbox("Translucent wax sphere", &wax);
    if (changeMaterials) {
      auto metal = brass;
      auto shell = porcelain;
      auto lacquer = paint({.72f,.084f,.025f}, .22f, .22f);
      if (finishes) {
        metal.anisotropyFactor = .92f;
        metal.roughnessFactor = .32f;
        shell.iridescenceFactor = 1.f;
        shell.iridescenceThickness = 550.f;
        shell.metallicFactor = .65f;
        lacquer.clearcoatFactor = 1.f;
        lacquer.clearcoatRoughnessFactor = .1f;
      }
      if (wax) {
        lacquer = paint({.98f,.74f,.43f}, 0, .34f);
        lacquer.subsurfaceScatteringStrength = .96f;
        lacquer.subsurfaceTransmittanceDepth = .3f;
        lacquer.subsurfaceTransmittanceColor = {.98f,.78f,.48f};
      }
      ring->setMaterialOverride(metal);
      pearl->setMaterialOverride(shell);
      coral->setMaterialOverride(lacquer);
    }
    ImGui::End();
    app.endFrame();
  }
}
}

int main(int argc, char** argv) {
  bool benchmark = false, projected = false, raster = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--benchmark") benchmark = true;
    else if (arg == "--projector") projected = true;
    else if (arg == "--raster") raster = true;
    else {
      std::cerr << "Usage: rayrai_path_tracing [--projector] [--benchmark | --raster]\n";
      return 2;
    }
  }
  if (benchmark && raster) {
    std::cerr << "The benchmark already includes raster rendering.\n";
    return 2;
  }
  ExampleApp app;
  if (!app.init("Rayrai path tracing", 1280, 800, !benchmark)) return 1;
  SDL_GL_SetSwapInterval(0);
  try {
    run(app, benchmark, projected, raster);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    app.shutdown();
    return 1;
  }
  app.shutdown();
  return 0;
}

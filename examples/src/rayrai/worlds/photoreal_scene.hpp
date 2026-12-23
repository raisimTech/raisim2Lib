// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
#pragma once

// A photoreal world loaded from a .rscene file with an ANYmal C standing in it, shared by
// rayrai_city and rayrai_warehouse. RaiSim builds the scene's colliders, props and loose bodies
// from the file; the .rscene reader creates no articulated systems, so the robot is added here.

#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "example_resources.hpp"
#include "rayrai/example_common.hpp"
#include "rayrai_loading_progress.hpp"

namespace photoreal_scene {

struct Scene {
  const char* program;  ///< Executable name, for the usage line.
  const char* title;    ///< Window title.
  const char* file;     ///< The .rscene file, relative to rsc.
  const char* name;     ///< "city": the loading overlay.
  double robotX, robotY, robotYaw;  ///< A spot the scene keeps free of props [m, rad].
};

inline raisim::ArticulatedSystem* addStandingAnymal(raisim::World& world, const std::string& urdf, const Scene& scene) {
  raisim::ArticulatedSystemOption options;
  options.convexifyCollisionMeshes = true;
  auto* anymal = world.addArticulatedSystem(urdf, "", {}, raisim::CollisionGroup(1), raisim::CollisionGroup(-1), options);
  anymal->setName("anymal");
  Eigen::VectorXd gc(anymal->getGeneralizedCoordinateDim()), gv(anymal->getDOF());
  gc << scene.robotX, scene.robotY, 0.56, std::cos(scene.robotYaw / 2), 0, 0, std::sin(scene.robotYaw / 2), 0.03, 0.4,
      -0.8, -0.03, 0.4, -0.8, 0.03, -0.4, 0.8, -0.03, -0.4, 0.8;
  gv.setZero();
  Eigen::VectorXd pGain = Eigen::VectorXd::Zero(anymal->getDOF());
  Eigen::VectorXd dGain = Eigen::VectorXd::Zero(anymal->getDOF());
  pGain.tail(12).setConstant(200.0);
  dGain.tail(12).setConstant(10.0);
  anymal->setState(gc, gv);
  anymal->setControlMode(raisim::ControlMode::PD_PLUS_FEEDFORWARD_TORQUE);
  anymal->setPdGains(pGain, dGain);
  anymal->setPdTarget(gc, gv);
  anymal->setGeneralizedForce(Eigen::VectorXd::Zero(anymal->getDOF()));
  return anymal;
}

inline void dressFloor(raisin::RayraiWindow& viewer, const Scene& scene) {
  const bool city = std::string(scene.name) == "city";
  const glm::vec3 origin(scene.robotX, scene.robotY, 0.f);
  for (int i = -12; i < 95; ++i) {
    const float t = i * .27f;
    const float wander = .28f * std::sin(t * .52f);
    for (float side : {-1.f, 1.f}) {
      raisin::ProjectedDecal d;
      d.center = origin + glm::vec3(city ? t : -t, side * (city ? .82f : .48f) + wander, .006f);
      d.halfExtents = {.16f, city ? .096f : .063f, .026f};
      const float angle = (city ? 1.f : -1.f) * .146f * std::cos(t * .52f);
      d.orientation = glm::mat3(glm::rotate(glm::mat4(1.f), angle, glm::vec3(0, 0, 1)));
      d.color = {.018f, .014f, .011f, .078f + .045f * std::sin(i * 1.79f + side)};
      d.edgeFade = .58f;
      viewer.addProjectedDecal(d);
    }
  }
  if (!city) {
    for (int i = 0; i < 28; ++i) {
      raisin::ProjectedDecal d;
      d.center = {7.4f - i * .95f, -1.32f, .003f};
      d.halfExtents = {.27f, .035f, .016f};
      d.color = {.84f, .5f, .025f, .58f};
      viewer.addProjectedDecal(d);
    }
  }
}

inline void recordFootprints(raisin::RayraiWindow& viewer, raisim::ArticulatedSystem& robot,
                             std::vector<glm::vec3>& marks) {
  for (const auto& contact : robot.getContacts()) {
    const auto& p = contact.getPosition();
    if (std::abs(p[2]) > .025 || !contact.getImpulsePtr() || contact.getImpulse()[2] < .025) continue;
    const glm::vec3 point(p[0], p[1], 0.f);
    const auto index = contact.getlocalBodyIndex();
    if (index >= marks.size() || glm::distance(marks[index], point) < .08f) continue;
    marks[index] = point;
    raisin::ProjectedDecal mark;
    mark.center = point;
    mark.halfExtents = {.056f, .047f, .018f};
    mark.edgeFade = .72f;
    mark.color = {.024f, .018f, .014f, .34f};
    viewer.addProjectedDecal(mark);
  }
}

inline void lightWarehouse(raisin::RayraiWindow& viewer) {
  viewer.clearAdditionalLights();
  auto& key = viewer.getLight();
  key.ambient = {.055f, .071f, .097f};
  key.diffuse = {6.4f, 4.65f, 2.87f};
  key.specular = key.diffuse * .32f;
  key.spotInnerCos = std::cos(glm::radians(13.f));
  key.spotOuterCos = std::cos(glm::radians(31.f));
  const auto panel = [&](glm::vec3 center, glm::vec2 size, glm::vec3 color) {
    raisin::AdditionalLight light;
    light.type = raisin::LightType::AREA;
    light.position = center;
    light.direction = {0.f, 0.f, -1.f};
    light.areaSize = size;
    light.diffuse = color;
    light.specular = color * .33f;
    light.castsShadows = false;
    viewer.addAdditionalLight(light);
  };
  for (int row = -2; row <= 2; ++row)
    panel({-10.215f, 7.08f * row, 9.19f}, {31.57f, 2.f}, {.68f, 1.12f, 1.85f});
  for (int bay = -1; bay <= 1; ++bay)
    panel({19.5f, 10.5f * bay, 9.19f}, {18.f, 7.f}, {2.15f, 1.86f, 1.53f});
  for (float x : {-22.f, -13.f, -4.f, 5.f, 12.f}) {
    raisin::AdditionalLight fill;
    fill.type = raisin::LightType::POINT;
    fill.position = {x, 0.f, 3.7f};
    fill.diffuse = x > 0.f ? glm::vec3(2.05f, 1.69f, 1.36f) : glm::vec3(1.25f, 1.53f, 1.86f);
    fill.specular = fill.diffuse * .09f;
    fill.quadratic = .15f;
    fill.castsShadows = false;
    viewer.addAdditionalLight(fill);
  }
  for (float x : {-22.f, -10.f, 2.f}) {
    raisin::AdditionalLight spot;
    spot.type = raisin::LightType::SPOT;
    spot.position = {x, 0.f, 9.16f};
    spot.direction = {0.f, 0.f, -1.f};
    spot.spotInnerCos = std::cos(glm::radians(9.f));
    spot.spotOuterCos = std::cos(glm::radians(30.f));
    spot.diffuse = {3.8f, 5.8f, 8.4f};
    spot.specular = spot.diffuse * .4f;
    spot.castsShadows = false;
    viewer.addAdditionalLight(spot);
  }
}

inline bool configureSurfaces(auto& viewer, const Scene& scene, bool weathered, bool live, bool bundled) {
  if constexpr (requires { viewer.setSurfaceAndBounceSettings(viewer.getRenderQualitySettings()); }) {
    const bool city = std::string(scene.name) == "city";
    auto q = viewer.getRenderQualitySettings();
    if (weathered) {
      q.surfaceVariation = city ? .45f : .18f;
      q.surfaceDust = .04f;
      q.surfaceStaining = city ? .65f : 0.f;
      q.surfaceFeatureSize = 1.6f;
      if (bundled) {
        if (!city) lightWarehouse(viewer);
        dressFloor(viewer, scene);
      }
    }
    q.cameraIrradianceStrength = live ? 1.f : 0.f;
    q.cameraIrradianceRadius = 2.35f;
    viewer.setSurfaceAndBounceSettings(q);
    if (weathered && city) {
      auto rain = viewer.defaultWeatherSettings(raisin::WeatherPreset::Rain);
      rain.wetness = .92f;
      rain.visibilityMeters = 1100.f;
      rain.fogDensity = .003f;
      rain.lensDropletsEnabled = false;
      viewer.setWeatherSettings(rain);
    }
    return true;
  } else {
    std::cerr << "--weathered and --live-gi require Rayrai with surface and bounce settings.\n";
    return false;
  }
}

/// Shows the scene; --scene FILE loads another .rscene file.
inline int run(int argc, char* argv[], const Scene& scene) {
  bool weathered = false, live = false;
  const std::filesystem::path bundled = exampleRscPath(argv[0], scene.file);
  auto file = bundled;
  for (int i = 1; i < argc; ++i) {
    const std::string option = argv[i];
    if (option == "--weathered")
      weathered = true;
    else if (option == "--live-gi")
      live = true;
    else if (option == "--scene" && i + 1 < argc)
      file = argv[++i];
    else {
      std::cerr << "Usage: " << scene.program << " [--scene FILE.rscene] [--weathered] [--live-gi]\n";
      return 2;
    }
  }
  auto world = std::make_shared<raisim::World>(file.string());
  auto* robot = addStandingAnymal(*world, exampleRscPath(argv[0], "anymal_c/urdf/anymal.urdf"), scene);

  ExampleApp app;
  if (!app.init(scene.title, 1280, 800)) return 1;
  ImGui::GetIO().IniFilename = nullptr;
  {
    // The window applies the world's scene.
    raisin::RayraiWindow viewer(world, 1280, 800);
    std::vector<glm::vec3> marks(robot->getBodyNames().size(), glm::vec3(1.e6f));
    if ((weathered || live) && !configureSurfaces(viewer, scene, weathered, live, file == bundled)) return 2;
    // Meshes load asynchronously by default, so this line changes nothing; it shows the
    // switch. setAsyncMeshLoadingEnabled(false) loads the scene's meshes before it returns.
    viewer.setAsyncMeshLoadingEnabled(true);
    RayraiLoadingProgress loading("Loading " + std::string(scene.name) + " assets");
    loading.update(viewer.pendingAsyncMeshLoadCount());
    while (!app.quit) {
      app.processEvents();
      if (app.quit) break;
      // Physics starts once the meshes are loaded: eight 2 ms steps per frame.
      if (!loading.visible()) {
        for (int step = 0; step < 8; ++step) world->integrate();
        if (weathered) {
          recordFootprints(viewer, *robot, marks);
          viewer.setWeatherAnimationTimeSeconds(world->getWorldTime());
        }
      }
      app.beginFrame();
      app.renderViewer(viewer);
      loading.update(viewer.pendingAsyncMeshLoadCount());
      loading.draw();
      app.endFrame();
    }
  }  // Release graphics resources before closing the OpenGL context.
  app.shutdown();
  return 0;
}

}  // namespace photoreal_scene

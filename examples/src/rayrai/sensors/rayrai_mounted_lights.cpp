#include <cmath>
#include <memory>
#include <string>

#include "example_resources.hpp"
#include "raisim/World.hpp"
#include "rayrai/Camera.hpp"
#include "rayrai/Material.hpp"
#include "rayrai/example_common.hpp"
#include "rayrai_example_compat.hpp"
#include "rayrai_example_utils.hpp"

int main(int argc, char* argv[]) {
  ExampleApp app;
  if (!app.init("Mounted lights", 1280, 720)) return 1;
  auto world = std::make_shared<raisim::World>();
  world->addGround();
  const auto box = [&](double x, double y, double z, double w, double d, double h, const char* color) {
    auto* object = world->addBox(w, d, h, 1.);
    object->setBodyType(raisim::BodyType::STATIC);
    object->setPosition(x, y, z);
    object->setAppearance(color);
  };
  box(3.2, 0., 1.5, 0.1, 9., 3., "0.42,0.48,0.56,1");
  box(0., 2., 1.5, 7., 0.1, 3., "0.25,0.32,0.39,1");
  for (int i = -4; i <= 4; ++i)
    box(3.12, 0.75 * i, 1.5, 0.06, 0.045, 3., "0.14,0.19,0.26,1");
  for (double y : {-0.78, 0.78}) {
    box(1., y, 0.003, 4., 0.04, 0.006, "0.96,0.58,0.08,1");
    for (double x : {1.7, 2.35})
      box(x, y * 1.5, 0.36, 0.56, 0.55, 0.72, "0.16,0.31,0.48,1");
  }
  for (double y : {-0.46, 0.46}) {
    auto* post = world->addCylinder(0.08, 0.82, 1.);
    post->setBodyType(raisim::BodyType::STATIC);
    post->setAppearance("0.98,0.40,0.04,1");
    post->setPosition(2.4, y, 0.41);
    for (double z : {0.59, 0.72}) {
      auto* stripe = world->addCylinder(0.081, 0.055, 1.);
      stripe->setBodyType(raisim::BodyType::STATIC);
      stripe->setAppearance("0.08,0.08,0.09,1");
      stripe->setPosition(2.4, y, z);
    }
  }

  auto* robot = world->addArticulatedSystem(exampleRscPath(argv[0], "go1/generated_go1_d455.urdf"));
  auto* sensor = robot->getSensorSet("d455_front")->getSensor<raisim::RGBCamera>("color");
  raisim::LightDefinition left;
  left.name = "left";
  left.link = "d455_front";
  left.position = {0.02, 0.065, -0.02};
  left.color = {1., 0.82, 0.58};
  left.range = 5.;
  left.innerConeAngle = 0.12;
  left.outerConeAngle = 0.32;
  raisim::rpyToRotMat_intrinsic({0., 0.13, 0.16}, left.orientation);
  auto right = left;
  right.name = "right";
  right.position[1] *= -1.;
  raisim::rpyToRotMat_intrinsic({0., 0.13, -0.16}, right.orientation);
  robot->setLights({left, right});

  raisin::RayraiWindow viewer(world, 1280, 720);
  viewer.setAsyncMeshLoadingEnabled(false);
  auto settings = raisin::RayraiWindow::defaultRenderQualitySettings(raisin::RenderQualityPreset::High);
  settings.mainLightAmbient = {0.025f, 0.033f, 0.055f};
  settings.mainLightDiffuse = {0.15f, 0.22f, 0.36f};
  settings.mainLightSpecular = {0.05f, 0.07f, 0.12f};
  settings.pbrEnvironmentIntensity = 0.1f;
  settings.addViewerFillLights = false;
  settings.proceduralSkyBackgroundEnabled = false;
  settings.shadowedLightBudget = 3;
  viewer.setRenderQualitySettings(settings);
  auto& view = viewer.getCamera();
  view.position = {-1.35f, -1.63f, 1.12f};
  view.yaw = 37.f;
  view.pitch = -17.f;
  raisin::Camera rgb(*sensor);
  auto mast = viewer.addVisualBox("mast", 0.025, 0.04, 0.105, {0.22f, 0.25f, 0.28f, 1.f});
  auto bracket = viewer.addVisualBox("bracket", 0.17, 0.04, 0.025, {0.22f, 0.25f, 0.28f, 1.f});
  auto beacon = viewer.addVisualSphere("beacon", 0.026, {1.f, 0.f, 0.f, 1.f});
  auto status = viewer.addVisualBox("status", 0.015, 0.09, 0.014, {0.f, 1.f, 0.f, 1.f});
  const auto red = raisin::Material::unlitColor("red", {1.f, 0.01f, 0.01f, 1.f});
  const auto dark = raisin::Material::unlitColor("dark", {0.09f, 0.f, 0.f, 1.f});
  const auto green = raisin::Material::unlitColor("green", {0.f, 1.f, 0.45f, 1.f});
  const auto amber = raisin::Material::unlitColor("amber", {1.f, 0.44f, 0.f, 1.f});
  bool leftOn = true, rightOn = true;
  bool sweep = argc > 1 && std::string(argv[1]) == "--sweep";
  float intensity = 2.5f, yaw = 0.f;
  while (!app.quit) {
    app.processEvents();
    if (app.quit) break;
    if (sweep) yaw = static_cast<float>(17. * std::sin(2. * M_PI * ImGui::GetTime() / 5.));
    const double angle = yaw * M_PI / 180.;
    const double height = 0.213 * (std::cos(0.67) + std::cos(0.63)) + 0.02;
    robot->setGeneralizedCoordinate({0., 0., height, std::cos(angle / 2), 0., 0., std::sin(angle / 2),
                                    0., 0.67, -1.3, 0., 0.67, -1.3, 0., 0.67, -1.3, 0., 0.67, -1.3});
    robot->setLightEnabled("left", leftOn);
    robot->setLightEnabled("right", rightOn);
    for (size_t i = 0; i < 2; ++i) robot->setLightIntensity(i, intensity);
    const auto mount = [&](const auto& visual, double x, double z) {
      visual->setPosition(x * std::cos(angle), x * std::sin(angle), height + z);
      visual->setOrientation(std::cos(angle / 2), 0., 0., std::sin(angle / 2));
    };
    mount(mast, 0.12, 0.11);
    mount(bracket, 0.195, 0.155);
    mount(beacon, -0.17, 0.079);
    beacon->setMaterialOverride(std::fmod(ImGui::GetTime(), 1.) < 0.5 ? red : dark);
    mount(status, -0.229, 0.03);
    status->setMaterialOverride((leftOn || rightOn) && intensity > 0.f ? green : amber);
    viewer.renderWithExternalCamera(*sensor, rgb, {});
    rgb.getRawImage(*sensor);
    app.beginFrame();
    app.renderViewer(viewer);
    ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(340, 308), ImGuiCond_FirstUseEver);
    ImGui::Begin("Inspection camera", nullptr, ImGuiWindowFlags_NoCollapse);
    ImGui::Checkbox("Left", &leftOn);
    ImGui::SameLine();
    ImGui::Checkbox("Right", &rightOn);
    ImGui::SameLine();
    ImGui::Checkbox("Sweep", &sweep);
    ImGui::SliderFloat("Intensity", &intensity, 0.f, 6.f);
    if (ImGui::SliderFloat("Yaw", &yaw, -35.f, 35.f, "%.1f deg")) sweep = false;
    const auto& properties = sensor->getProperties();
    raisim_examples::drawFittedImage(rgb.getFinalTexture(), float(properties.width) / properties.height, 0);
    ImGui::End();
    app.endFrame();
  }
  return 0;
}

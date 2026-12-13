#include "rayrai_quality_scene.hpp"

int main(int argc, char** argv) {
  using namespace quality_scene;
  const auto end = std::remove_if(argv + 1, argv + argc, [](std::string_view arg) { return arg == "--anymal"; });
  const bool anymal = end != argv + argc;
  const char* title = anymal ? "ANYmal | Studio portrait" : "Robot dog | Studio portrait";
  return run(static_cast<int>(end - argv), argv, title, [&](Scene& s, raisim::World& world) {
    if (anymal) {
      auto* robot = world.addArticulatedSystem(exampleRscPath(argv[0], "anymal_c/urdf/anymal.urdf"));
      robot->setGeneralizedCoordinate({0., 0., .54, 1., 0., 0., 0., .03, .4, -.8, -.03, .4, -.8,
                                       .03, -.4, .8, -.03, -.4, .8});
      raisim::Vec<3> foot;
      robot->getFramePosition(robot->getFrameIdxByLinkName("LF_FOOT"), foot);
      robot->setBasePos({0., 0., .54 - foot[2] + .009});
    } else {
      s.model(argv[0], "rayrai/showcase/robot_dog.glb", {0, 0, .002f}, 2.97f);
    }
    s.viewer.setEnvironmentPreset(raisin::EnvironmentPreset::StudioDark, {0.f, 0.f, .32f}, .85f);
    auto q = s.viewer.getRenderQualitySettings();
    q.autoExposureEnabled = false;
    q.pbrExposure = .58f;
    q.pbrEnvironmentIntensity = .38f;
    q.mainLightAmbient = {.035f, .04f, .055f};
    q.contactShadowsEnabled = true;
    q.viewerVignetteStrength = .24f;
    q.bloomEnabled = true;
    q.bloomStrength = .1f;
    q.depthOfFieldEnabled = true;
    q.depthOfFieldFocusRange = .9f;
    q.depthOfFieldMaxRadius = 3.f;
    s.viewer.setRenderQualitySettings(q);

    const auto amber = glow({1.f, .28f, .035f}, 4.f);
    const auto graphite = paint({.045f, .06f, .08f}, .42f, .49f);
    const auto steel = s.finishes.material(raisin::Finish::BrushedSteel);
    s.disk({0, 0, -.16f}, .87f, .18f, graphite, .02f);
    s.disk({0, 0, -.078f}, .865f, .015f, amber, .003f);
    s.disk({0, 0, -.044f}, .88f, .056f, steel, .009f);
    s.disk({0, 0, -.012f}, .875f, .026f, graphite, .008f);
    s.box({0, 0, -.32f}, {14.f, 14.f, .14f}, graphite);
    const auto tick = raisin::beveledBox({.06f, .006f, .002f}, .0006f);
    for (int i = 0; i < 72; ++i) {
      const float a = kTau * i / 72.f;
      rotate(s.mesh(tick, {.79f * std::cos(a), .79f * std::sin(a), .002f}, i % 6 ? steel : amber), a);
    }
    const auto slat = raisin::beveledBox({.095f, .18f, 3.f}, .01f);
    for (int i = -28; i <= 28; ++i) {
      const float a = .8f + i * .07f;
      const bool lit = std::abs(i) == 9 || std::abs(i) == 11;
      rotate(s.mesh(slat, {-1.95f * std::sin(a), 1.95f * std::cos(a), 1.22f},
                    lit ? amber : graphite), a);
    }
    s.light({-.9f, .4f, .95f}, {0.f, 0.f, .4f}, {.7f, .9f}, {9.f, 2.7f, .65f});
    return [](float t, float) {
      const float a = -.84f + .29f * std::sin(kTau * t / 8.f);
      return raisin::CameraShot{{2.52f * std::cos(a), 2.52f * std::sin(a), .87f}, {0, 0, .305f}, 27.f};
    };
  }, " [--anymal]");
}

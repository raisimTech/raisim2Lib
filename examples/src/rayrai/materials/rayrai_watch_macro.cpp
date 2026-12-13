#include "rayrai_quality_scene.hpp"

int main(int argc, char** argv) {
  using namespace quality_scene;
  return run(argc, argv, "Wristwatch | Macro lighting", [&](Scene& s, raisim::World&) {
    s.viewer.setEnvironmentPreset(raisin::EnvironmentPreset::StudioDark, {0, 0, .1f}, 1.f);
    auto q = s.viewer.getRenderQualitySettings();
    q.autoExposureEnabled = false;
    q.pbrExposure = .48f;
    q.shadowOrthoHalfSize = 2.4f;
    q.shadowCenterOffset = 3.35f;
    q.pbrEnvironmentIntensity = .41f;
    q.viewerVignetteStrength = .33f;
    q.contactShadowsEnabled = true;
    q.contactShadowsLength = .045f;
    q.depthOfFieldEnabled = true;
    q.depthOfFieldFocusRange = .56f;
    q.depthOfFieldMaxRadius = 6.f;
    s.viewer.setRenderQualitySettings(q);
    s.box({0, 0, -3.36f}, {18, 18, .24f}, paint({.006f, .014f, .022f}, .25f, .45f));
    s.model(argv[0], "rayrai/showcase/watch_case.glb");
    const auto hours = s.model(argv[0], "rayrai/showcase/watch_hour.glb");
    const auto minutes = s.model(argv[0], "rayrai/showcase/watch_minute.glb");
    const auto sweep = s.model(argv[0], "rayrai/showcase/watch_second.glb");
    const auto counter = s.model(argv[0], "rayrai/showcase/watch_counter.glb", {.00575f, -.39314f, 0});
    s.light({1.8f, 1.2f, 1.3f}, {0, 0, 0}, {.7f, 2.1f}, {4.f, 1.95f, .97f});
    return [hours, minutes, sweep, counter](float t, float) {
      const float elapsed = 9.f * 60.f + 20.4f + t;
      orientModel(hours, -kTau * (10.f + elapsed / 3600.f) / 12.f);
      orientModel(minutes, -kTau * elapsed / 3600.f);
      orientModel(sweep, -kTau * elapsed / 60.f);
      orientModel(counter, -kTau * (.58f + t / 60.f));
      const float a = -.33f + .38f * std::sin(kTau * t / 8.f);
      return raisin::CameraShot{{2.f * std::sin(a), -2.f * std::cos(a), 2.75f}, {0, 0, 0}, 37.f};
    };
  });
}

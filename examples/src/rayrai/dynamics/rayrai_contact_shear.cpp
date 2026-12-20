#include "contact_demo.hpp"

namespace {

const raisin::CameraShot fullPad{{-.24f, -.49f, .20f}, {0.f, 0.f, -.005f}, 28.f};
const raisin::CameraShot corner{{-.119f, -.275f, .08f}, {-.09975f, -.1f, -.001f}, 1.5f};

struct Shear {
  static constexpr int steps = 600, stepsPerFrame = 3, release = 300;
  raisim::World world;
  raisim::Box* pad;
  float push = 2.f;
  bool closeUp = false;
  std::vector<float> travel, shear;

  Shear() {
    world.setTimeStep(.001);
    world.setSleepingEnabled(false);
    world.setContactTrackingEnabled(true);
    world.addGround(0., "floor");
    world.setMaterialPairAreaCompliance("pad", "floor", 250000., 2500., .04);
    world.setMaterialPairTangentialCompliance("pad", "floor", 1000., 10.);
    pad = world.addBox(.2, .2, .06, 1., "pad");
    pad->setAppearance("0.04,0.79,0.61,1");
  }

  void reset() {
    world.clearContactHistory();
    pad->setPosition(0., 0., .03);
    pad->setOrientation(1., 0., 0., 0.);
    pad->setVelocity(0., 0., 0., 0., 0., 0.);
    for (int i = 0; i < 500; ++i) world.integrate();
    travel.clear();
    shear.clear();
  }

  void step(int i) {
    if (i < release) pad->setExternalForce(0, {push, 0., 0.});
    world.integrate();

    double elastic = 0.;
    const auto& points = pad->getContacts();
    for (const auto& point : points) {
      const auto history = world.getContactHistory(point.getIndexContactProblem()).value();
      elastic += (point.isObjectA() ? 1. : -1.) * history.elasticDisplacement[0];
    }
    travel.push_back(1000. * pad->getPosition()[0]);
    shear.push_back(points.size() ? 1000. * elastic / points.size() : 0.);
  }

  bool panel(raisin::RayraiWindow& viewer) {
    ImGui::Text("1 kg pad    /    0.04 m^2 footprint");
    ImGui::Text("%s    /    release at 300 ms", travel.size() < release ? "Pushing" : "Released");
    bool changed = ImGui::SliderFloat("Push (N)", &push, .5f, 3.f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::Text("Normal compression    %.3f mm", 1000. * (.03 - pad->getPosition()[2]));
    if (ImGui::Checkbox("Magnify front left corner", &closeUp))
      (closeUp ? corner : fullPad).apply(viewer.getCamera());
    ImGui::TableNextColumn();
    ImGui::Text("Centre    %.3f mm", travel.back());
    contact_demo::plot("Horizontal displacement (mm)", travel, -.4f, 1.2f);
    ImGui::TableNextColumn();
    ImGui::Text("Elastic shear    %.3f mm", shear.back());
    contact_demo::plot("Mean contact deflection (mm)", shear, -.4f, 1.2f);
    return changed;
  }

  bool check() const {
    const double compression = 1000. * (.03 - pad->getPosition()[2]);
    std::cout << "Compression (mm) " << compression << "\nShear at release and end (mm) "
              << shear[release - 1] << " " << shear.back() << '\n';
    return pad->getContacts().size() == 4 && std::abs(compression - .981) < .01 &&
           std::abs(shear[release - 1] - .5) < .01 && std::abs(shear.back()) < .01;
  }
};

}

int main(int argc, char** argv) {
  return contact_demo::run<Shear>(argc, argv, "Push and release", fullPad);
}

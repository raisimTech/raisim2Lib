#include <array>
#include "contact_demo.hpp"

namespace {

struct Drop {
  static constexpr int steps = 2200, stepsPerFrame = 10;
  static constexpr double dt = .0005;
  raisim::World world;
  std::array<raisim::Sphere*, 3> balls;
  std::array<double, 3> peakDepth{};
  std::vector<float> linearForce, nonlinearForce;
  float stiffness = 3000.f, damping = 10.f;

  Drop() {
    world.setTimeStep(dt);
    world.setSleepingEnabled(false);
    world.addGround(0., "floor");
    balls = {world.addSphere(.1, 1., "hard"), world.addSphere(.1, 1., "linear"),
             world.addSphere(.1, 1., "nonlinear")};
    balls[0]->setAppearance("0.33,0.43,0.99,1");
    balls[1]->setAppearance("0.04,0.79,0.61,1");
    balls[2]->setAppearance("1,0.50,0.10,1");
    world.setMaterialPairCompliance("nonlinear", "floor", 30000., .65,
                                    raisim::ContactCompliance::Model::HuntCrossley);
  }

  void reset() {
    world.setMaterialPairCompliance("linear", "floor", stiffness, damping);
    for (int i = 0; i < 3; ++i) {
      balls[i]->setPosition((i - 1) * .34, 0., .22);
      balls[i]->setVelocity(0., 0., 0., 0., 0., 0.);
    }
    peakDepth.fill(0.);
    linearForce.clear();
    nonlinearForce.clear();
  }

  static float normalForce(raisim::Sphere& ball) {
    double impulse = 0.;
    for (const auto& point : ball.getContacts()) impulse += point.getImpulse()[2];
    return static_cast<float>(impulse / dt);
  }

  void step(int) {
    world.integrate();
    for (int i = 0; i < 3; ++i)
      peakDepth[i] = std::max(peakDepth[i], 1000. * (.1 - balls[i]->getPosition()[2]));
    linearForce.push_back(normalForce(*balls[1]));
    nonlinearForce.push_back(normalForce(*balls[2]));
  }

  bool panel(raisin::RayraiWindow&) {
    ImGui::Text("Left   /   Hard contact");
    ImGui::Text("Peak overlap   %.2f mm", peakDepth[0]);
    ImGui::Spacing();
    ImGui::Text("Adjust the middle sphere");
    bool changed = ImGui::SliderFloat("N/m", &stiffness, 1500.f, 12000.f, "%.0f", ImGuiSliderFlags_AlwaysClamp);
    changed |= ImGui::SliderFloat("N s/m", &damping, 0.f, 50.f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::TableNextColumn();
    ImGui::Text("Middle   /   Linear     %.2f mm peak", peakDepth[1]);
    ImGui::Text("Peak force   %.1f N", *std::max_element(linearForce.begin(), linearForce.end()));
    contact_demo::plot("Normal force (0 - 200 N)", linearForce, 0.f, 200.f);
    ImGui::TableNextColumn();
    ImGui::Text("Right   /   Hunt-Crossley     %.2f mm peak", peakDepth[2]);
    ImGui::Text("Peak force   %.1f N", *std::max_element(nonlinearForce.begin(), nonlinearForce.end()));
    contact_demo::plot("Normal force (0 - 200 N)", nonlinearForce, 0.f, 200.f);
    return changed;
  }

  bool check() const {
    const auto linear = *std::max_element(linearForce.begin(), linearForce.end());
    const auto nonlinear = *std::max_element(nonlinearForce.begin(), nonlinearForce.end());
    std::cout << "Peak overlap (mm) " << peakDepth[0] << " " << peakDepth[1] << " " << peakDepth[2]
              << "\nSoft peak forces (N) " << linear << " " << nonlinear << '\n';
    return peakDepth[0] < 1. && std::abs(peakDepth[1] - 26.88) < .1 &&
           std::abs(peakDepth[2] - 21.33) < .1 && std::abs(linear - 82.) < 1. &&
           std::abs(nonlinear - 115.25) < 1.;
  }
};

}

int main(int argc, char** argv) {
  return contact_demo::run<Drop>(argc, argv, "Sphere drop", {{0.f, -1.6f, .38f}, {0.f, 0.f, .055f}, 25.f});
}

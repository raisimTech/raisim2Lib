#include "contact_demo.hpp"

namespace {

struct Corners {
  static constexpr int steps = 1000, stepsPerFrame = 5;
  static constexpr double dt = .001;
  raisim::World world;
  raisim::Box* block;
  float left = 500.f, right = 5000.f;
  double leftLoad = 0., rightLoad = 0.;
  std::vector<float> leftDepth, rightDepth;

  Corners() {
    world.setTimeStep(dt);
    world.setSleepingEnabled(false);
    world.addGround(0., "floor");
    block = world.addBox(.4, .2, .1, 2., "block");
    block->setAppearance("0.98,0.52,0.12,1");
  }

  void reset() {
    block->setPosition(0., 0., .051);
    block->setOrientation(1., 0., 0., 0.);
    block->setVelocity(0., 0., 0., 0., 0., 0.);
    leftDepth.clear();
    rightDepth.clear();
  }

  void step(int) {
    world.integrate1();
    for (const auto& point : block->getContacts()) {
      const double stiffness = point.getPosition()[0] < 0. ? left : right;
      world.setContactCompliance(point.getIndexContactProblem(), stiffness, 30.);
    }
    world.integrate2();

    leftLoad = rightLoad = 0.;
    for (const auto& point : block->getContacts()) {
      const double force = point.getImpulse()[2] / dt;
      if (point.getPosition()[0] < 0.) leftLoad += force;
      else rightLoad += force;
    }
    const auto rotation = block->getRotationMatrix();
    const double centre = block->getPosition()[2] - .05 * rotation(2, 2);
    leftDepth.push_back(1000. * std::max(0., .2 * rotation(2, 0) - centre));
    rightDepth.push_back(1000. * std::max(0., -.2 * rotation(2, 0) - centre));
  }

  bool panel(raisin::RayraiWindow&) {
    ImGui::Text("Stiffness per corner (N/m)");
    bool changed = ImGui::SliderFloat("Left", &left, 300.f, 6000.f, "%.0f", ImGuiSliderFlags_AlwaysClamp);
    changed |= ImGui::SliderFloat("Right", &right, 300.f, 6000.f, "%.0f", ImGuiSliderFlags_AlwaysClamp);
    if (ImGui::Button("Swap sides")) {
      std::swap(left, right);
      changed = true;
    }
    ImGui::TableNextColumn();
    ImGui::Text("Left    %.2f N    %.2f mm", leftLoad, leftDepth.back());
    contact_demo::plot("Left edge overlap (mm)", leftDepth, 0.f, 25.f);
    ImGui::TableNextColumn();
    ImGui::Text("Right    %.2f N    %.2f mm", rightLoad, rightDepth.back());
    contact_demo::plot("Right edge overlap (mm)", rightDepth, 0.f, 25.f);
    return changed;
  }

  bool check() const {
    std::cout << "Edge overlap (mm) " << leftDepth.back() << " " << rightDepth.back()
              << "\nEdge loads (N) " << leftLoad << " " << rightLoad << '\n';
    return block->getContacts().size() == 4 && std::abs(leftLoad + rightLoad - 19.62) < .05 &&
           std::abs(.002 * left * leftDepth.back() - leftLoad) < .05 &&
           std::abs(.002 * right * rightDepth.back() - rightLoad) < .05;
  }
};

}

int main(int argc, char** argv) {
  return contact_demo::run<Corners>(argc, argv, "Per-contact stiffness",
                                    {{0.f, -.86f, .135f}, {0.f, 0.f, 0.f}, 23.f});
}

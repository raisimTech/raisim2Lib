// This file is part of RaiSim. You must obtain a valid license from RaiSim Tech
// Inc. prior to usage.
// Three identical arms track the same target with the same PD gains. Their commands reach the
// joints 0 ms (green), 15 ms (yellow) and 30 ms (red) after they are set; the translucent spheres
// mark where the target puts each tip. The delayed arms lag behind and ring.

#include <array>
#include <cmath>
#include <cstdio>
#include <string>

#include "example_resources.hpp"
#include "raisim/RaisimServer.hpp"
#include "rayrai_tcp_viewer_hint.hpp"

namespace {

constexpr double kTimeStep = 0.001;
constexpr double kPi = 3.14159265358979323846;
constexpr double kLink = 0.5;
constexpr double kHeight = 1.6;

std::string arm(const std::string& rgba) {
  const std::string material = "<material name='paint'><color rgba='" + rgba + "'/></material>";
  const auto link = [&](const std::string& name) {
    return "<link name='" + name + "'><inertial><origin xyz='0 0 -0.25'/><mass value='1'/>"
           "<inertia ixx='0.021' iyy='0.021' izz='0.001' ixy='0' ixz='0' iyz='0'/></inertial>"
           "<visual><origin xyz='0 0 -0.25'/><geometry><box size='0.06 0.06 0.5'/></geometry>" + material +
           "</visual></link>";
  };
  return "<robot name='arm'><link name='world'/>"
         "<link name='mount'><visual><geometry><box size='0.2 0.2 0.1'/></geometry></visual></link>"
         "<joint name='fix' type='fixed'><parent link='world'/><child link='mount'/></joint>" +
         link("upper") + link("lower") +
         "<joint name='shoulder' type='continuous'><parent link='mount'/><child link='upper'/>"
         "<axis xyz='0 1 0'/></joint><joint name='elbow' type='continuous'><parent link='upper'/>"
         "<child link='lower'/><origin xyz='0 0 -0.5'/><axis xyz='0 1 0'/></joint></robot>";
}

// The target: a swing of both joints.
Eigen::Vector2d target(double t) {
  return {0.9 * std::sin(2.0 * kPi * 0.6 * t), 0.7 * std::sin(2.0 * kPi * 0.9 * t + 0.6)};
}

}  // namespace

int main(int argc, char* argv[]) {
  raisim::World::setActivationKey(exampleRscPath(argv[0], "activation.raisim"));
  raisim::World world;
  world.setTimeStep(kTimeStep);
  world.addGround();

  const std::array<double, 3> delays = {0.0, 0.015, 0.03};
  const std::array<std::string, 3> colors = {"0.2 0.8 0.3 1", "0.95 0.8 0.1 1", "0.9 0.2 0.15 1"};
  std::array<raisim::ArticulatedSystem*, 3> arms{};
  std::array<raisim::Visuals*, 3> tips{};
  raisim::RaisimServer server(&world);
  for (size_t i = 0; i < arms.size(); ++i) {
    arms[i] = world.addArticulatedSystem(arm(colors[i]));
    arms[i]->setName("arm_" + std::to_string(i));
    arms[i]->setBasePos({0.0, 0.8 * (double(i) - 1.0), kHeight});
    arms[i]->setPdGains(Eigen::Vector2d(120.0, 60.0), Eigen::Vector2d(6.0, 3.0));
    arms[i]->setPdTarget(Eigen::Vector2d::Zero(), Eigen::Vector2d::Zero());
    // #region delay
    arms[i]->setCommandDelay(delays[i]);
    // #endregion delay
    tips[i] = server.addVisualSphere("target_tip_" + std::to_string(i), 0.05, 1.0, 1.0, 1.0, 0.35);
  }
  server.launchServer();
  raisim_examples::warnIfNoClientConnected(server);

  std::array<double, 3> squaredError{};
  for (int step = 0; step < 10000000; ++step) {
    RS_TIMED_LOOP(int(kTimeStep * 1e6))
    const double time = world.getWorldTime();
    const Eigen::Vector2d q = target(time);
    const Eigen::Vector2d dq = (target(time + 1e-4) - q) / 1e-4;
    server.lockVisualizationServerMutex();
    for (size_t i = 0; i < arms.size(); ++i) {
      arms[i]->setPdTarget(q, dq);
      const double x = kLink * (std::sin(q[0]) + std::sin(q[0] + q[1]));
      const double z = kHeight - kLink * (std::cos(q[0]) + std::cos(q[0] + q[1]));
      tips[i]->setPosition(-x, 0.8 * (double(i) - 1.0), z);
      const Eigen::VectorXd e = arms[i]->getGeneralizedCoordinate().e() - q;
      squaredError[i] += e.squaredNorm();
    }
    world.integrate();
    server.unlockVisualizationServerMutex();
    if ((step + 1) % 3000 == 0) {
      std::printf("RMS joint error over 3 s:  0 ms %.3f rad   15 ms %.3f rad   30 ms %.3f rad\n",
                  std::sqrt(squaredError[0] / 3000.0), std::sqrt(squaredError[1] / 3000.0),
                  std::sqrt(squaredError[2] / 3000.0));
      squaredError = {};
    }
  }

  server.killServer();
  return 0;
}

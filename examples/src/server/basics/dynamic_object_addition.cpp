// This file is part of RaiSim. You must obtain a valid license from RaiSim Tech
// Inc. prior to usage.

#include <cmath>

#include "example_resources.hpp"
#include "raisim/RaisimServer.hpp"
#include "raisim/World.hpp"
#include "rayrai_tcp_viewer_hint.hpp"

int main(int argc, char* argv[]) {
  /// create raisim world
  double dt = 0.003;

  raisim::World world;
  world.setTimeStep(dt);
  world.setERP(world.getTimeStep(), world.getTimeStep());

  /// create objects
  auto ground = world.addGround();

  std::vector<raisim::ArticulatedSystem*> anymals;

  /// ANYmal joint PD controller
  Eigen::VectorXd jointNominalConfig(19), jointVelocityTarget(18);
  Eigen::VectorXd jointPgain(18), jointDgain(18);
  jointPgain.setZero();
  jointDgain.setZero();
  jointVelocityTarget.setZero();
  jointPgain.tail(12).setConstant(200.0);
  jointDgain.tail(12).setConstant(10.0);

  const size_t N = 1;
  raisim::ArticulatedSystemOption options;
  options.convexifyCollisionMeshes = true;

  for (size_t i = 0; i < N; i++) {
    for (size_t j = 0; j < N; j++) {
      jointNominalConfig << double(2 * i), double(j), 0.54, 1.0, 0.0, 0.0, 0.0, 0.03, 0.4, -0.8, -0.03, 0.4, -0.8, 0.03,
          -0.4, 0.8, -0.03, -0.4, 0.8;
      anymals.push_back(world.addArticulatedSystem(exampleRscPath(argv[0], "anymal/urdf/anymal.urdf"), "", {}, raisim::CollisionGroup(1), raisim::CollisionGroup(-1), options));
      anymals.back()->setGeneralizedCoordinate(jointNominalConfig);
      anymals.back()->setGeneralizedForce(Eigen::VectorXd::Zero(anymals.back()->getDOF()));
      anymals.back()->setControlMode(raisim::ControlMode::PD_PLUS_FEEDFORWARD_TORQUE);
      anymals.back()->setPdGains(jointPgain, jointDgain);
      anymals.back()->setPdTarget(jointNominalConfig, jointVelocityTarget);
      anymals.back()->setName("anymal" + std::to_string(j + i * N));
    }
  }

  anymals.back()->printOutBodyNamesInOrder();

  /// launch raisim server
  raisim::RaisimServer server(&world);
  server.launchServer();
  raisim_examples::warnIfNoClientConnected(server);
  /// throw balls
  int interval = 600;
  int numBalls = 10;
  int j = 0;
  int previousStep = -1;

  for (;;) {
    RS_TIMED_LOOP(int(world.getTimeStep() * 1e6))
    // integrateWorldThreadSafe(callback) runs the callback inside the world mutex,
    // after interaction / sim-control requests are applied, before world.integrate().
    // The viewer can pause/step/apply-force this loop without the user code changing.
    server.integrateWorldThreadSafe([&]() {
      const int step = static_cast<int>(std::lround(world.getWorldTime() / world.getTimeStep()));
      if (step == previousStep) return;
      previousStep = step;
      if (step % interval == 0 && j < numBalls) {
        auto* ball = world.addSphere(0.1, 1.0);
        ball->setPosition(0, -2, 0.8);
        ball->setVelocity(0, 10, 0, 0, 0, 0);
        ball->setAppearance("red");
        j++;
      }
    });
  }

  server.killServer();
}

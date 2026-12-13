// A running simulation that an AI agent can inspect, edit and look at through the Model Context
// Protocol: the window shows the World, and an MCP client connects to
// http://127.0.0.1:8765/mcp (for example `claude mcp add --transport http raisim
// http://127.0.0.1:8765/mcp`).
#include <algorithm>
#include <chrono>
#include <iostream>
#include <memory>

#include "example_resources.hpp"
#include "raisim/World.hpp"
#include "raisim/mcp/McpServer.hpp"
#include "raisim/mcp/WorldTools.hpp"
#include "rayrai/McpRenderTools.hpp"
#include "rayrai/example_common.hpp"
#include "rayrai_example_compat.hpp"

int main(int argc, char* argv[]) {
  ExampleApp app;
  if (!app.init("rayrai_mcp_server", 1280, 720)) return -1;

  auto world = std::make_shared<raisim::World>();
  world->setTimeStep(0.002);
  world->addGround(0.0, "ground")->setName("ground");
  auto* robot = world->addArticulatedSystem(exampleRscPath(argv[0], "anymal_c/urdf/anymal.urdf"));
  robot->setName("anymal");
  Eigen::VectorXd nominal(robot->getGeneralizedCoordinateDim());
  nominal << 0, 0, 0.54, 1, 0, 0, 0, 0.03, 0.4, -0.8, -0.03, 0.4, -0.8, 0.03, -0.4, 0.8, -0.03, -0.4, 0.8;
  robot->setGeneralizedCoordinate(nominal);
  robot->setPdGains(Eigen::VectorXd::Constant(robot->getDOF(), 50.0), Eigen::VectorXd::Constant(robot->getDOF(), 0.5));
  robot->setPdTarget(nominal, Eigen::VectorXd::Zero(robot->getDOF()));
  for (int i = 0; i < 3; ++i) {
    auto* box = world->addBox(0.3, 0.3, 0.3, 2.0);
    box->setPosition(1.5, -0.6 + 0.6 * i, 0.15);
    box->setName("box" + std::to_string(i));
    box->setAppearance(i == 0 ? "red" : i == 1 ? "green" : "blue");
  }

  auto viewer = std::make_shared<raisin::RayraiWindow>(world, 1280, 720);
  viewer->setRenderQualitySettings(
      raisin::RayraiWindow::defaultRenderQualitySettings(raisin::RayraiWindow::RenderQualityPreset::Balanced));
  viewer->getCamera().setTargetObject(robot);

  // #region server
  raisim::mcp::McpServer mcp("raisim-example");
  mcp.setInstructions("A live RaiSim simulation of an ANYmal robot and three boxes; it runs in real "
                      "time, so step only to fast-forward. Use render_image to look at it.");
  raisim::mcp::addWorldTools(mcp, *world);
  raisin::addMcpRenderTools(mcp, *viewer, *world);
  if (!mcp.listen(8765)) {
    std::cerr << "[rayrai_mcp_server] " << mcp.lastError() << "\n";
    return 1;
  }
  std::cout << "[rayrai_mcp_server] MCP endpoint: http://127.0.0.1:" << mcp.port() << "/mcp\n";
  // #endregion server

  // #region loop
  auto last = std::chrono::steady_clock::now();
  double owed = 0.0;
  while (!app.quit) {
    app.processEvents();
    if (app.quit) break;
    mcp.poll(0.0);
    const auto now = std::chrono::steady_clock::now();
    owed = std::min(owed + std::chrono::duration<double>(now - last).count(), 0.1);
    last = now;
    for (; owed >= world->getTimeStep(); owed -= world->getTimeStep()) world->integrate();
    app.beginFrame();
    app.renderViewer(*viewer);
    app.endFrame();
  }
  // #endregion loop

  mcp.close();
  viewer.reset();
  app.shutdown();
  return 0;
}

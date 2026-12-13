// This file is part of RaiSim. You must obtain a valid license from RaiSim Tech
// Inc. prior to usage.
// A drone flies figure eights with a GNSS receiver, a barometer and a magnetometer. Blue dots are
// the GNSS fixes, the yellow ring is the height the barometer reads, and the green arrow is the
// heading the magnetometer reads.

#include <cmath>
#include <cstdio>

#include "drone_flight.hpp"
#include "example_resources.hpp"
#include "raisim/RaisimServer.hpp"
#include "raisim/sensors/NavigationSensors.hpp"
#include "rayrai_tcp_viewer_hint.hpp"

namespace {

// #region sensors
const char* kSensors = R"xml(
  <sensor name="gnss" type="gnss" update_rate="5" latency="0.1">
    <origin xyz="0 0 0.05"/>
    <horizontal_position noise_std="0.3" drift_std="0.8" drift_correlation_time="20"/>
    <vertical_position noise_std="0.6" drift_std="1.5" drift_correlation_time="20"/>
    <horizontal_velocity noise_std="0.05"/>
    <vertical_velocity noise_std="0.1"/>
  </sensor>
  <sensor name="barometer" type="barometer" update_rate="50">
    <noise noise_std="1.5" drift_std="3" drift_correlation_time="60" resolution="0.25"/>
  </sensor>
  <sensor name="magnetometer" type="magnetometer" update_rate="100" bias="2e-6 -1e-6 0">
    <noise noise_std="2e-7" resolution="5e-8"/>
  </sensor>)xml";
// #endregion sensors

constexpr int kTrail = 40;

}  // namespace

int main(int argc, char* argv[]) {
  namespace flight = raisim_examples::drone_flight;
  raisim::World::setActivationKey(exampleRscPath(argv[0], "activation.raisim"));

  flight::Scene scene(kSensors);
  auto& world = scene.world();
  // #region world
  world.setGeodeticReference({47.3769, 8.5417, 408.0, 0.0});  // Zurich, x east, y north
  world.setMagneticField({0.0, 2.1e-5, -4.3e-5});              // [T] in the world frame
  // #endregion world
  auto* set = scene.drone()->getSensorSet("base");
  auto* gnss = set->getSensor<raisim::GnssReceiver>("gnss");
  auto* barometer = set->getSensor<raisim::Barometer>("barometer");
  auto* magnetometer = set->getSensor<raisim::Magnetometer>("magnetometer");

  raisim::RaisimServer server(&world);
  auto* pad = server.addVisualCylinder("pad", 0.45, 0.004, 0.95, 0.75, 0.1, 1.0);
  pad->setPosition(0.0, 0.0, 0.002);
  auto* fixes = server.addInstancedVisuals("gnss_fixes", raisim::Shape::Sphere, {0.04, 0.04, 0.04},
                                           {0.2, 0.5, 1.0, 1.0}, {0.2, 0.5, 1.0, 1.0});
  auto* ring = server.addVisualCylinder("barometer_height", 0.35, 0.01, 1.0, 0.8, 0.1, 0.6);
  auto* compass = server.addVisualArrow("magnetometer_heading", 0.02, 0.5, 0.1, 0.9, 0.3, 1.0);
  server.launchServer();
  server.focusOn(scene.drone());
  raisim_examples::warnIfNoClientConnected(server);

  const double padAltitude = world.getGeodeticReference().altitude;
  double lastFix = -1.0;
  size_t nextFix = 0;
  for (int i = 0; i < 10000000; ++i) {
    RS_TIMED_LOOP(int(flight::kTimeStep * 1e6))
    server.lockVisualizationServerMutex();
    scene.step();

    // #region readings
    if (gnss->getUpdateTimeStamp() > lastFix) {
      lastFix = gnss->getUpdateTimeStamp();
      const raisim::Vec<3> fix = raisim::geodesy::geodeticToWorld(world.getGeodeticReference(),
                                                                  gnss->getGeodeticPosition());
      // The newest fix replaces the oldest of the trail.
      if (fixes->count() < size_t(kTrail))
        fixes->addInstance(fix.e());
      else
        fixes->setPosition(nextFix, fix.e());
      nextFix = (nextFix + 1) % size_t(kTrail);
    }
    const double height = barometer->getPressureAltitude() - padAltitude;
    // The field points north (world y); in the sensor frame (x forward, y left) its direction is
    // 90 degrees minus the yaw. Tilt is ignored, so the heading wobbles in turns.
    const auto& field = magnetometer->getMagneticField();
    const double heading = 0.5 * flight::kPi - std::atan2(field.y(), field.x());
    // #endregion readings

    const auto& position = scene.drone()->getBasePosition();
    ring->setPosition(position[0], position[1], height);
    compass->setPosition(position[0], position[1], position[2] + 0.25);
    // Arrows point along z; turn this one to point along the heading.
    const Eigen::Quaterniond arrow(Eigen::AngleAxisd(heading, Eigen::Vector3d::UnitZ()) *
                                   Eigen::AngleAxisd(0.5 * flight::kPi, Eigen::Vector3d::UnitY()));
    compass->setOrientation(arrow.w(), arrow.x(), arrow.y(), arrow.z());
    server.unlockVisualizationServerMutex();

    if (i % 2000 == 0)
      std::printf("t %5.1f s  GNSS %.6f N %.6f E %.1f m  barometer %.1f Pa (%.2f m)  true height %.2f m\n",
                  world.getWorldTime(), gnss->getGeodeticPosition().latitude, gnss->getGeodeticPosition().longitude,
                  gnss->getGeodeticPosition().altitude, barometer->getPressure(), height, position[2]);
  }

  server.killServer();
  return 0;
}

//----------------------------//
// This file is part of RaiSim//
// Copyright 2020, RaiSim Tech//
//----------------------------//

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "VectorizedEnvironment.hpp"

namespace {

class CameraCountEnvironment : public raisim::RaisimGymEnv {
 public:
  CameraCountEnvironment(const std::string& resourceDir, const Yaml::Node& cfg, bool)
      : RaisimGymEnv(resourceDir, cfg), cameras_(size_t(cameraCounts[created++]), nullptr) {
    world_ = std::make_unique<raisim::World>();
    obDim_ = 1;
    actionDim_ = 1;
    rewards_ = raisim::Reward({"alive"});
  }

  void init() final {}
  void reset() final {}
  void observe(Eigen::Ref<EigenVec> ob) final { ob.setZero(); }
  float step(const Eigen::Ref<EigenVec>&) final { return 0.f; }
  bool isTerminalState(float&) final { return false; }
  std::vector<raisim::DepthCamera*> depthCameras() { return cameras_; }

  static inline std::vector<int> cameraCounts;
  static inline size_t created = 0;

 private:
  std::vector<raisim::DepthCamera*> cameras_;
};

int failures = 0;

void expectRenderDepthThrows(const std::vector<int>& cameraCounts, const std::string& message) {
  CameraCountEnvironment::cameraCounts = cameraCounts;
  CameraCountEnvironment::created = 0;
  raisim::VectorizedEnvironment<CameraCountEnvironment> environments(
      "", "num_envs: " + std::to_string(cameraCounts.size()) +
              "\nnum_threads: 1\nsimulation_dt: 0.001\ncontrol_dt: 0.01\n");
  EigenRowMajorMat depth(Eigen::Index(cameraCounts.size()), 1);
  std::string error = "nothing";
  try {
    environments.renderDepth(depth);
  } catch (const std::runtime_error& thrown) {
    error = thrown.what();
  }
  if (error != message) {
    std::cerr << "FAILED: expected \"" << message << "\", got " << error << std::endl;
    ++failures;
  }
}

}  // namespace

int main() {
#ifdef RAISIMGYM_WITH_SENSOR_BATCH
  expectRenderDepthThrows({0, 0}, "this environment has no depth cameras");
  // Three cameras in all, as many as three environments with one camera each.
  expectRenderDepthThrows({1, 2, 0}, "every environment must have the same number of depth cameras");
  if (failures == 0) std::cout << "depth_camera_count_test passed" << std::endl;
  return failures == 0 ? 0 : 1;
#else
  std::cout << "depth_camera_count_test skipped: built without SensorBatchRenderer" << std::endl;
  return 0;
#endif
}

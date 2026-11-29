//----------------------------//
// This file is part of RaiSim//
// Copyright 2020, RaiSim Tech//
//----------------------------//

#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>

#include "VectorizedEnvironment.hpp"

namespace {

class IdleEnvironment : public raisim::RaisimGymEnv {
 public:
  IdleEnvironment(const std::string& resourceDir, const Yaml::Node& cfg, bool) : RaisimGymEnv(resourceDir, cfg) {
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
};

}  // namespace

int main() {
#ifdef KMP_VERSION_MAJOR
  if (std::getenv("KMP_BLOCKTIME") || std::getenv("OMP_WAIT_POLICY")) {
    std::cout << "openmp_test skipped: the environment sets the OpenMP wait policy" << std::endl;
    return 0;
  }
  raisim::VectorizedEnvironment<IdleEnvironment> environments(
      "", "num_envs: 4\nnum_threads: 2\nsimulation_dt: 0.001\ncontrol_dt: 0.01\n");
  if (kmp_get_blocktime() != 1) {
    std::cerr << "FAILED: libomp threads sleep after " << kmp_get_blocktime() << " ms, expected 1 ms" << std::endl;
    return 1;
  }
  std::cout << "openmp_test passed" << std::endl;
#else
  std::cout << "openmp_test skipped: not built against LLVM's OpenMP runtime" << std::endl;
#endif
  return 0;
}

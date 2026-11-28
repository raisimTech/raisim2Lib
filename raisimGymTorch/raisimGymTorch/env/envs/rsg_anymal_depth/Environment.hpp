//----------------------------//
// This file is part of RaiSim//
// Copyright 2020, RaiSim Tech//
//----------------------------//

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include "../../RaisimGymEnv.hpp"
#include "raisim/sensors/DepthSensor.hpp"

namespace raisim {

/// ANYmal C following velocity commands over rough terrain, with its front depth camera.
///
/// Training has two stages. runner.py trains a teacher with PPO on proprioception and the
/// terrain heights around the robot, which a real robot cannot sense directly. student.py then
/// trains a student that sees proprioception and depth images to act as the teacher does
/// (DAgger). VectorizedEnvironment::renderDepth() renders the depth images of every environment
/// at once on the GPU.
///
/// Observation: the first kProprioDim entries are what the student also sees (gravity direction,
/// base velocities, command, joint positions and velocities, previous action); the rest are
/// kScanPoints terrain heights below the base, on a grid around it that turns with its heading.
///
/// Every environment draws its height map at each reset from a pool of terrains per type
/// (terrain/types) and curriculum level, harder at higher levels. It keeps a level for each type,
/// so that each kind of terrain gets harder only as the robot masters it: after an episode, a robot
/// that walked kLevelUpDistance from its spawn point moves up a level on that type; one that
/// covered less than half of its commanded distance moves down. Beyond the highest level it goes to
/// a random level.
class ENVIRONMENT : public RaisimGymEnv {

 public:
  static constexpr bool kStaticSchedule = true;
  /// physics steps already synchronize with RaisimServer through its mutex
  static constexpr bool kParallelizeVisualEnvironment = true;
  static constexpr int kProprioDim = 48;

  explicit ENVIRONMENT(const std::string& resourceDir, const Yaml::Node& cfg, bool visualizable) :
      RaisimGymEnv(resourceDir, cfg) {
    world_ = std::make_unique<World>();
    world_->setSleepingEnabled(false);

    const auto& terrain = cfg["terrain"];
    READ_YAML(double, terrainSize_, terrain["size"])
    READ_YAML(double, terrainResolution_, terrain["resolution"])
    READ_YAML(int, levelCount_, terrain["levels"])
    READ_YAML(int, variantsPerType_, terrain["variants_per_type"])
    READ_YAML(int, minInitialLevel_, terrain["min_initial_level"])
    READ_YAML(int, maxInitialLevel_, terrain["max_initial_level"])
    READ_YAML(int, terrainSeed_, terrain["seed"])
    READ_YAML(bool, curriculum_, terrain["curriculum"])
    READ_YAML(double, maxRoughness_, terrain["max_roughness"])
    READ_YAML(double, maxStep_, terrain["max_step"])
    READ_YAML(double, maxBlock_, terrain["max_block"])
    READ_YAML(double, maxStair_, terrain["max_stair"])
    READ_YAML(double, maxSlope_, terrain["max_slope"])
    READ_YAML(double, maxGap_, terrain["max_gap"])
    for (size_t i = 0; i < terrain["types"].Size(); ++i) {
      const auto name = terrain["types"][i].As<std::string>();
      const auto found = std::find(kTerrainNames.begin(), kTerrainNames.end(), name);
      RSFATAL_IF(found == kTerrainNames.end(), "unknown terrain type " << name)
      terrainTypes_.push_back(TerrainType(found - kTerrainNames.begin()));
    }
    levels_.assign(terrainTypes_.size(), 0);
    RSFATAL_IF(levelCount_ < 2 || variantsPerType_ < 1 || terrainTypes_.empty(),
               "terrain needs 2 levels, 1 variant per type and 1 type at least")
    RSFATAL_IF(terrainSize_ <= 4. * kEdgeMargin, "terrain/size must exceed " << 4. * kEdgeMargin << " m")
    std::ostringstream key;
    key << std::setprecision(17) << terrainSize_ << ' ' << terrainResolution_ << ' ' << levelCount_ << ' '
        << terrainSeed_ << ' ' << maxRoughness_ << ' ' << maxStep_ << ' ' << maxBlock_ << ' ' << maxStair_ << ' '
        << maxSlope_ << ' ' << maxGap_;
    for (const auto type : terrainTypes_) key << ' ' << type;
    terrainKey_ = key.str();
    /// the widest gap from rim to rim (its walls slope over one sample), and a sample to spare
    clearanceReach_ = maxGap_ + 2. * terrainResolution_;

    const auto& command = cfg["command"];
    READ_YAML(double, commandMax_[0], command["forward"])
    READ_YAML(double, commandMax_[1], command["lateral"])
    READ_YAML(double, commandMax_[2], command["yaw_rate"])
    READ_YAML(double, commandMinForward_, command["min_forward"])
    READ_YAML(double, standingProbability_, command["standing_probability"])
    READ_YAML(double, commandScale_, command["initial_scale"])
    READ_YAML(double, maxTime_, cfg["max_time"])
    READ_YAML(double, actionScale_, cfg["action_scale"])
    READ_YAML(double, noiseScale_, cfg["observation_noise"])
    READ_YAML(double, pushInterval_, cfg["push_interval"])
    READ_YAML(double, pushSpeed_, cfg["push_speed"])
    READ_YAML(double, frictionRange_[0], cfg["friction"]["min"])
    READ_YAML(double, frictionRange_[1], cfg["friction"]["max"])
    READ_YAML(double, airTimeTarget_, cfg["gait"]["air_time"])
    READ_YAML(double, clearanceTarget_, cfg["gait"]["foot_clearance"])
    READ_YAML(double, nominalHeight_, cfg["gait"]["base_height"])
    READ_YAML(double, costScale_, cfg["gait"]["initial_cost_scale"])

    const std::string robotDirectory = resourceDir_ + "/anymal_c";
    anymal_ = world_->addArticulatedSystem(
        sharedRobot(robotUrdf(robotDirectory + "/urdf/anymal.urdf", cfg["depth"]), robotDirectory),
        CollisionGroup(1), CollisionGroup(-1));
    anymal_->setName("anymal");
    anymal_->setControlMode(ControlMode::PD_PLUS_FEEDFORWARD_TORQUE);
    depthCamera_ = anymal_->getSensorSet("depth_camera_front_camera_parent")->getSensor<DepthCamera>("depth");

    const int gvDim = int(anymal_->getDOF());
    nJoints_ = gvDim - 6;
    gcInit_.setZero(anymal_->getGeneralizedCoordinateDim());
    gcInit_ << 0, 0, 0.56, 1.0, 0.0, 0.0, 0.0,
        0.03, 0.4, -0.8, -0.03, 0.4, -0.8, 0.03, -0.4, 0.8, -0.03, -0.4, 0.8;
    nominalJoints_ = gcInit_.tail(nJoints_);
    pTarget_ = gcInit_;
    vTarget_.setZero(gvDim);

    double pGain, dGain, torqueLimit;
    READ_YAML(double, pGain, cfg["p_gain"])
    READ_YAML(double, dGain, cfg["d_gain"])
    READ_YAML(double, torqueLimit, cfg["torque_limit"])
    Eigen::VectorXd jointPgain = Eigen::VectorXd::Zero(gvDim), jointDgain = Eigen::VectorXd::Zero(gvDim);
    jointPgain.tail(nJoints_).setConstant(pGain);
    jointDgain.tail(nJoints_).setConstant(dGain);
    anymal_->setPdGains(jointPgain, jointDgain);
    anymal_->setGeneralizedForce(Eigen::VectorXd::Zero(gvDim));
    Eigen::VectorXd upper = Eigen::VectorXd::Constant(gvDim, torqueLimit);
    upper.head(6).setConstant(std::numeric_limits<double>::max());
    anymal_->setActuationLimits(upper, -upper);

    obDim_ = kProprioDim + kScanPoints;
    actionDim_ = nJoints_;
    obDouble_.setZero(obDim_);
    /// uniform observation noise amplitudes: none on the command and the previous action
    noiseAmplitude_.setZero(obDim_);
    noiseAmplitude_ << Eigen::Vector3d::Constant(0.05), Eigen::Vector3d::Constant(0.1), Eigen::Vector3d::Constant(0.2),
        Eigen::Vector3d::Zero(), Eigen::VectorXd::Constant(nJoints_, 0.01), Eigen::VectorXd::Constant(nJoints_, 1.5),
        Eigen::VectorXd::Zero(nJoints_), Eigen::VectorXd::Constant(kScanPoints, 0.05);
    noiseAmplitude_ *= noiseScale_;

    rewards_.initializeFromConfigurationFile(cfg["reward"]);

    for (const std::string leg : {"LF", "RF", "LH", "RH"}) {
      feet_.push_back(anymal_->getBodyIdx(leg + "_SHANK"));
      thighs_.push_back(anymal_->getBodyIdx(leg + "_THIGH"));
      footFrames_.push_back(anymal_->getFrameIdxByName(leg + "_shank_fixed_" + leg + "_FOOT"));
    }

    if (visualizable) {
      server_ = std::make_unique<RaisimServer>(world_.get());
      server_->launchServer();
      server_->focusOn(anymal_);
    }
  }

  void init() final {}

  void setSeed(int seed) final {
    gen_.seed(uint32_t(seed));
    const int highest = std::clamp(maxInitialLevel_, 0, levelCount_ - 1);
    std::uniform_int_distribution<int> initial(std::clamp(minInitialLevel_, 0, highest), highest);
    for (auto& level : levels_) level = initial(gen_);
    terrainResource_ = nullptr;
    reset();
  }

  std::vector<DepthCamera*> depthCameras() { return {depthCamera_}; }

  void reset() final {
    if (terrainResource_ != nullptr) {
      const auto& gc = anymal_->getGeneralizedCoordinate();
      episodeLevel_ = levels_[terrainIndex_];
      episodeDistance_ = (gc.e().head<2>() - spawn_).norm();
      episodeFell_ = fallen_;
      episodeTerrain_ = terrainIndex_;
      if (curriculum_) updateLevel(levels_[terrainIndex_]);
    }
    const int variant = std::uniform_int_distribution<int>(0, variantsPerType_ * int(terrainTypes_.size()) - 1)(gen_);
    terrainIndex_ = variant % int(terrainTypes_.size());
    replaceTerrain(sharedTerrain(levels_[terrainIndex_], variant));

    std::uniform_real_distribution<double> unit(-1., 1.);
    const double x = kSpawnRange * unit(gen_), y = kSpawnRange * unit(gen_), yaw = kPi * unit(gen_);
    const double c = std::cos(yaw), s = std::sin(yaw);
    double ground = terrain_->getHeight(x, y);
    for (double fx : {-kFootX, kFootX})
      for (double fy : {-kFootY, kFootY})
        ground = std::max(ground, terrain_->getHeight(x + c * fx - s * fy, y + s * fx + c * fy));

    Eigen::VectorXd gc = gcInit_;
    gc[0] = x;
    gc[1] = y;
    gc[2] += ground;
    gc[3] = std::cos(0.5 * yaw);
    gc[6] = std::sin(0.5 * yaw);
    anymal_->setState(gc, Eigen::VectorXd::Zero(nJoints_ + 6));
    anymal_->setPdTarget(gcInit_, vTarget_);
    spawn_ = commandedPosition_ = {x, y};
    commandedYaw_ = yaw;
    time_ = 0.;
    std::uniform_real_distribution<double> friction(frictionRange_[0], frictionRange_[1]);
    world_->setDefaultMaterial(friction(gen_), 0., 0.);
    nextPushTime_ = pushInterval_ * std::uniform_real_distribution<double>(0.5, 1.)(gen_);
    sampleCommand();
    action_.setZero(nJoints_);
    rawAction_.setZero(nJoints_);
    previousRawAction_.setZero(nJoints_);
    previousJointVelocity_.setZero(nJoints_);
    footAirTime_.setZero();
    footApex_.setZero();
    footDescent_.setZero();
    /// spawned standing: the first contacts are not touchdowns
    footContact_.fill(true);
    fallen_ = false;
    updateObservation();
  }

  float step(const Eigen::Ref<EigenVec>& action) final {
    previousRawAction_ = rawAction_;
    rawAction_ = action.cast<double>();
    action_ = rawAction_.cwiseMax(-kActionClip).cwiseMin(kActionClip);
    pTarget_.tail(nJoints_) = nominalJoints_ + actionScale_ * action_;
    anymal_->setPdTarget(pTarget_, vTarget_);
    commandedYaw_ += command_[2] * control_dt_;
    const double c = std::cos(commandedYaw_), s = std::sin(commandedYaw_);
    commandedPosition_ += control_dt_ * Eigen::Vector2d(c * command_[0] - s * command_[1],
                                                        s * command_[0] + c * command_[1]);

    for (int i = 0; i < int(control_dt_ / simulation_dt_ + 1e-10); i++) {
      if (server_) server_->lockVisualizationServerMutex();
      world_->integrate();
      if (server_) server_->unlockVisualizationServerMutex();
      trackFootDescent();
    }
    time_ += control_dt_;
    if (time_ >= nextCommandTime_ - kTimeTolerance) sampleCommand();
    if (pushInterval_ > 0. && time_ >= nextPushTime_ - kTimeTolerance) push();

    updateObservation();
    recordRewards();
    /// A step whose costs exceed its rewards counts kNegativeRewardScale of its sum: the costs still
    /// shape the gait there, as they would not with legged_gym's only_positive_rewards, and stumbling
    /// on still costs less than the termination penalty, so ending an episode early does not pay.
    const float reward = rewards_.sum();
    return reward > 0.f ? reward : float(kNegativeRewardScale) * reward;
  }

  void observe(Eigen::Ref<EigenVec> ob) final { ob = obDouble_.cast<float>(); }

  bool isTerminalState(float& terminalReward) final {
    terminalReward = fallen_ ? float(kTerminalReward) : 0.f;
    const auto& gc = anymal_->getGeneralizedCoordinate();
    const double edge = 0.5 * terrainSize_ - kEdgeMargin;
    return fallen_ || time_ >= maxTime_ - kTimeTolerance || std::abs(gc[0]) > edge || std::abs(gc[1]) > edge;
  }

  /// Called once per training iteration by runner.py: every cost (the penalties and the style
  /// costs) approaches its full weight as cost_scale^(0.997^iterations), and the sampled commands
  /// their full range more slowly, as command/initial_scale^(0.999^iterations).
  void curriculumUpdate() final {
    costScale_ = std::pow(costScale_, kCostCurriculumRate);
    commandScale_ = std::pow(commandScale_, kCommandCurriculumRate);
  }

  /// Logged per environment by the runners (VectorizedEnvironment::getStatistics()). terrainLevel
  /// is the curriculum level of the current episode's terrain type.
  /// episode* describe the latest finished episode: its curriculum level, the distance the robot
  /// walked from its spawn point, whether it fell, and its terrain (an index into terrain/types).
  /// power, baseHeight, hipSplay and footSlip describe the current step: mechanical power of the
  /// joints (W), base height above the terrain below it (m), mean hip abduction away from the
  /// nominal stance (rad) and mean horizontal speed of the feet in contact (m/s). swingHeight and
  /// touchdownSpeed average the legs' latest steps: the highest foot clearance (above the ground
  /// the foot clears, see swingGround(), m) and the downward foot speed just before the touchdown
  /// (m/s).
  static std::vector<std::string> statisticNames() {
    return {"terrainLevel", "commandSpeed", "forwardSpeed", "episodeLevel", "episodeDistance", "episodeFell",
            "episodeTerrain", "power", "baseHeight", "hipSplay", "footSlip", "swingHeight", "touchdownSpeed"};
  }
  void statistics(Eigen::Ref<EigenVec> values) const {
    values << float(levels_[terrainIndex_]), float(command_.head<2>().norm()), float(bodyLinearVel_[0]),
        float(episodeLevel_), float(episodeDistance_), episodeFell_ ? 1.f : 0.f, float(episodeTerrain_), float(power_),
        float(baseHeight_), float(hipSplay_), float(footSlip_), float(swingApex_.mean()), float(touchdownSpeed_.mean());
  }

 private:
  void sampleCommand() {
    std::uniform_real_distribution<double> unit(0., 1.);
    if (unit(gen_) < standingProbability_) {
      command_.setZero();
    } else {
      command_[0] = commandMinForward_ + (commandMax_[0] - commandMinForward_) * unit(gen_);
      command_[1] = commandMax_[1] * (2. * unit(gen_) - 1.);
      command_[2] = commandMax_[2] * (2. * unit(gen_) - 1.);
      command_ *= commandScale_;
    }
    nextCommandTime_ = time_ + kCommandPeriod;
  }

  void push() {
    Eigen::VectorXd gv = anymal_->getGeneralizedVelocity().e();
    std::uniform_real_distribution<double> speed(-pushSpeed_, pushSpeed_);
    gv[0] += speed(gen_);
    gv[1] += speed(gen_);
    anymal_->setGeneralizedVelocity(gv);
    nextPushTime_ = time_ + pushInterval_;
  }

  /// Compares the distance walked with the distance the commands would have taken the robot, which
  /// is shorter than the commanded path on a turn.
  void updateLevel(int& level) {
    const double commanded = (commandedPosition_ - spawn_).norm();
    if (episodeDistance_ > kLevelUpDistance) {
      ++level;
    } else if (episodeDistance_ < 0.5 * commanded && level > 0) {
      --level;
    }
    if (level >= levelCount_) level = std::uniform_int_distribution<int>(0, levelCount_ - 1)(gen_);
  }

  void updateObservation() {
    const auto& gc = anymal_->getGeneralizedCoordinate();
    const auto& gv = anymal_->getGeneralizedVelocity();
    Vec<4> quat;
    Mat<3, 3> rot;
    quat.e() = gc.e().segment<4>(3);
    quatToRotMat(quat, rot);
    bodyLinearVel_ = rot.e().transpose() * gv.e().segment<3>(0);
    bodyAngularVel_ = rot.e().transpose() * gv.e().segment<3>(3);
    gravity_ = rot.e().row(2).transpose();

    const double yaw = std::atan2(rot.e()(1, 0), rot.e()(0, 0));
    const double c = std::cos(yaw), s = std::sin(yaw);
    obDouble_.head(kProprioDim) << gravity_, bodyLinearVel_, bodyAngularVel_, command_,
        gc.e().tail(nJoints_) - nominalJoints_, gv.e().tail(nJoints_), action_;
    for (int ix = 0, point = kProprioDim; ix < kScanX; ++ix)
      for (int iy = 0; iy < kScanY; ++iy, ++point) {
        const double dx = kScanBack + kScanSpacing * ix, dy = kScanSpacing * (iy - kScanY / 2);
        const double ground = terrain_->getHeight(gc[0] + c * dx - s * dy, gc[1] + s * dx + c * dy);
        obDouble_[point] = std::clamp(gc[2] - kNominalHeight - ground, -1., 1.);
      }
    if (noiseScale_ > 0.) {
      std::uniform_real_distribution<double> unit(-1., 1.);
      for (Eigen::Index i = 0; i < obDim_; ++i) obDouble_[i] += noiseAmplitude_[i] * unit(gen_);
    }
  }

  /// Also detects falls: the base tilted beyond kMaxTilt or touching anything.
  void recordRewards() {
    const double dt = control_dt_;
    const auto& gc = anymal_->getGeneralizedCoordinate();
    const Eigen::VectorXd jointVelocity = anymal_->getGeneralizedVelocity().e().tail(nJoints_);
    const Eigen::VectorXd torque = anymal_->getGeneralizedForce().e().tail(nJoints_);

    fallen_ = gravity_[2] < kMaxTilt;
    std::array<bool, 4> contact{};
    int thighContacts = 0;
    for (auto& c : anymal_->getContacts()) {
      if (c.skip() || c.isSelfCollision()) continue;
      const size_t body = c.getlocalBodyIndex();
      fallen_ |= body == 0;
      for (size_t leg = 0; leg < 4; ++leg) {
        contact[leg] |= body == feet_[leg];
        thighContacts += body == thighs_[leg];
      }
    }

    const bool moving = command_.head<2>().norm() >= 0.1;
    double airTime = 0., slip = 0., clearance = 0., impact = 0.;
    int stance = 0;
    for (size_t leg = 0; leg < 4; ++leg) {
      Vec<3> position, velocity;
      anymal_->getFramePosition(footFrames_[leg], position);
      anymal_->getFrameVelocity(footFrames_[leg], velocity);
      const double horizontalSpeed = std::hypot(velocity[0], velocity[1]);
      footAirTime_[leg] += dt;
      if (contact[leg] && !footContact_[leg]) {
        airTime += footAirTime_[leg] - airTimeTarget_;
        impact += footDescent_[leg] * footDescent_[leg];
        /// a foot that left the ground for one control step only (a contact lost for a moment) took no step
        if (footAirTime_[leg] > 2.5 * dt) {
          swingApex_[leg] = footApex_[leg];
          touchdownSpeed_[leg] = footDescent_[leg];
        }
      }
      if (contact[leg]) {
        footAirTime_[leg] = footApex_[leg] = 0.;
        slip += horizontalSpeed * horizontalSpeed;
        ++stance;
      } else {
        const double height = position[2] - swingGround(position[0], position[1], velocity[0], velocity[1]);
        footApex_[leg] = std::max(footApex_[leg], height);
        clearance += std::pow(height - clearanceTarget_, 2) * horizontalSpeed;
      }
      footContact_[leg] = contact[leg];
    }
    /// trotting: one diagonal pair of feet (LF and RH, or RF and LH) supports the robot
    const bool trot = moving && contact[0] == contact[3] && contact[1] == contact[2] && contact[0] != contact[1];

    double hipDeviation = 0., posture = 0.;
    hipSplay_ = 0.;
    for (int hip = 0; hip < nJoints_; hip += 3) {
      const double deviation = gc[7 + hip] - nominalJoints_[hip];
      hipDeviation += deviation * deviation;
      hipSplay_ += 0.25 * std::abs(deviation);
      for (int joint = hip + 1; joint < hip + 3; ++joint)
        posture += std::pow(gc[7 + joint] - nominalJoints_[joint], 2);
    }
    power_ = torque.cwiseProduct(jointVelocity).cwiseAbs().sum();
    baseHeight_ = gc[2] - terrain_->getHeight(gc[0], gc[1]);
    footSlip_ = stance ? std::sqrt(slip / stance) : 0.;

    /// Above 1 m/s, the velocity error is relative to the commanded speed, and the costs, which grow
    /// with speed, count per commanded meter (like a cost of transport). Otherwise standing still
    /// pays more than walking a little slower than a fast command. Scaling the tracking reward up
    /// with speed instead would make a fall cheap next to running fast.
    const double speedScale = std::max(1., command_.head<2>().norm());
    const double linearError = (command_.head<2>() - bodyLinearVel_.head<2>()).squaredNorm();
    rewards_.record("trackLinearVelocity", std::exp(-linearError / (0.25 * speedScale * speedScale)) * dt);
    rewards_.record("trackYawRate", std::exp(-std::pow(command_[2] - bodyAngularVel_[2], 2) / 0.25) * dt);
    rewards_.record("footAirTime", moving ? airTime * dt : 0.);
    rewards_.record("trot", trot ? dt : 0.);
    /// Every cost grows with costScale_. At full weight from the start, the costs of the exploring
    /// policy exceed what walking could earn almost everywhere, and standing still is its cheapest
    /// improvement.
    const double cost = costScale_ * dt / speedScale;
    rewards_.record("verticalVelocity", cost * bodyLinearVel_[2] * bodyLinearVel_[2]);
    rewards_.record("rollPitchRate", cost * bodyAngularVel_.head<2>().squaredNorm());
    rewards_.record("torque", cost * torque.squaredNorm());
    rewards_.record("jointAcceleration", cost * ((jointVelocity - previousJointVelocity_) / dt).squaredNorm());
    /// on the policy's raw output, so that outputs beyond the clip are not free
    rewards_.record("actionRate", cost * (rawAction_ - previousRawAction_).squaredNorm());
    rewards_.record("thighContact", cost * thighContacts);
    rewards_.record("orientation", cost * gravity_.head<2>().squaredNorm());
    rewards_.record("energy", cost * power_);
    rewards_.record("hipDeviation", cost * hipDeviation);
    rewards_.record("posture", cost * posture);
    rewards_.record("baseHeight", cost * std::pow(baseHeight_ - nominalHeight_, 2));
    rewards_.record("footSlip", cost * slip);
    rewards_.record("footClearance", cost * clearance);
    rewards_.record("footImpact", cost * impact);
    previousJointVelocity_ = jointVelocity;
  }

  /// The downward speed of every foot without contact after the latest physics step, so that a
  /// touchdown is judged by the speed just before it.
  void trackFootDescent() {
    std::array<bool, 4> contact{};
    for (auto& c : anymal_->getContacts())
      if (!c.skip() && !c.isSelfCollision())
        for (size_t leg = 0; leg < 4; ++leg) contact[leg] |= c.getlocalBodyIndex() == feet_[leg];
    for (size_t leg = 0; leg < 4; ++leg) {
      if (contact[leg]) continue;
      Vec<3> velocity;
      anymal_->getFrameVelocity(footFrames_[leg], velocity);
      footDescent_[leg] = std::max(0., -velocity[2]);
    }
  }

  /// The ground a swing foot at (x, y) moving at (vx, vy) clears: the ground below it (see
  /// groundBelow()) or kLookAhead ahead of it, whichever is higher, so that a foot rising to the
  /// step ahead does not count as too high.
  double swingGround(double x, double y, double vx, double vy) const {
    const double ground = groundBelow(x, y), speed = std::hypot(vx, vy);
    if (speed < 1e-6) return ground;
    return std::max(ground, terrain_->getHeight(x + kLookAhead * vx / speed, y + kLookAhead * vy / speed));
  }

  /// The ground below (x, y), or the lower rim of a gap there: the lower of the heights
  /// clearanceReach_ away on either side, along either axis, if it lies more than half a gap depth
  /// higher. A step up or down is not a gap, as one side of it is low, and neither is a shallow pit.
  double groundBelow(double x, double y) const {
    const double r = clearanceReach_, ground = terrain_->getHeight(x, y);
    const double rim = std::max(std::min(terrain_->getHeight(x - r, y), terrain_->getHeight(x + r, y)),
                                std::min(terrain_->getHeight(x, y - r), terrain_->getHeight(x, y + r)));
    return rim > ground + 0.5 * kGapDepth ? rim : ground;
  }

  /// Terrain `variant` of curriculum `level`, generated once per process and terrain
  /// configuration, and shared by every environment: a World's height map only references it.
  const HeightMapResource* sharedTerrain(int level, int variant) const {
    static std::mutex mutex;
    static std::map<std::string, HeightMapResource> pool;
    const std::string key = terrainKey_ + ' ' + std::to_string(level) + ' ' + std::to_string(variant);
    std::lock_guard<std::mutex> lock(mutex);
    auto found = pool.find(key);
    if (found == pool.end()) found = pool.emplace(key, generateTerrain(level, variant)).first;
    return &found->second;
  }

  enum TerrainType { kRough, kStepped, kBlocks, kStairsUp, kStairsDown, kSlopeUp, kSlopeDown, kGaps };
  static constexpr std::array<const char*, 8> kTerrainNames{
      "rough", "stepped", "blocks", "stairs_up", "stairs_down", "slope_up", "slope_down", "gaps"};

  /// Rough noise, stepped noise, blocks on rough ground, stairs, rough slopes, or flat rings
  /// between gaps. Roughness, step, block and stair heights, slopes and gap widths grow linearly
  /// with the level. The 2 m square around the center, where the robots spawn, is flat. Stairs,
  /// slopes and gaps form square rings around it. Stairs and gaps start at its edge; the other
  /// terrains, slopes included, are flattened to their mean height there and blend into the terrain
  /// over the next meter. All but the stairs get independent bumps at every sample.
  HeightMapResource generateTerrain(int level, int variant) const {
    std::seed_seq seeds{uint32_t(terrainSeed_), uint32_t(level), uint32_t(variant)};
    std::mt19937 gen(seeds);
    std::uniform_real_distribution<double> unit(0., 1.);
    const double difficulty = double(level) / double(levelCount_ - 1);
    const auto type = terrainTypes_[size_t(variant) % terrainTypes_.size()];
    const bool stairs = type == kStairsUp || type == kStairsDown, sharpEdged = stairs || type == kGaps;
    const int samples = int(std::lround(terrainSize_ / terrainResolution_)) + 1;
    const double spacing = terrainSize_ / double(samples - 1);

    std::vector<double> heights(size_t(samples) * samples, 0.);
    /// calls f(height, x, y, d) for the samples in columns i0-i1 and rows j0-j1, where d is how far a
    /// sample lies outside the platform
    const auto forSamplesIn = [&](int i0, int i1, int j0, int j1, auto&& f) {
      for (int j = std::max(j0, 0); j <= std::min(j1, samples - 1); ++j)
        for (int i = std::max(i0, 0); i <= std::min(i1, samples - 1); ++i) {
          const double x = -0.5 * terrainSize_ + spacing * i, y = 0.5 * terrainSize_ - spacing * j;
          f(heights[size_t(j) * samples + i], x, y, std::max(std::abs(x), std::abs(y)) - kPlatformHalfSize);
        }
    };
    const auto forEachSample = [&](auto&& f) { forSamplesIn(0, samples - 1, 0, samples - 1, f); };

    if (!sharpEdged) {
      TerrainProperties properties;
      properties.xSize = properties.ySize = terrainSize_;
      properties.xSamples = properties.ySamples = size_t(samples);
      properties.fractalOctaves = 4;
      properties.fractalLacunarity = 2.0;
      properties.fractalGain = 0.5;
      properties.frequency = 0.3 + 0.3 * unit(gen);
      properties.zScale = (type == kRough ? 1.5 : type == kStepped ? 1.0 : 0.3) *
          (0.05 + (maxRoughness_ - 0.05) * difficulty);
      properties.stepSize = type == kStepped ? 0.02 + (maxStep_ - 0.02) * difficulty : 0.;
      properties.seed = gen();
      World scratch;
      heights = scratch.addHeightMap(0., 0., properties)->getHeightMap();
    }

    if (stairs) {
      const double rise = (type == kStairsUp ? 1. : -1.) * (0.05 + (maxStair_ - 0.05) * difficulty);
      const double tread = 0.25 + 0.1 * unit(gen);
      forEachSample([&](double& h, double, double, double d) { if (d > 0.) h += rise * std::ceil(d / tread); });
    } else if (type == kSlopeUp || type == kSlopeDown) {
      const double grade = (type == kSlopeUp ? 1. : -1.) * maxSlope_ * difficulty;
      forEachSample([&](double& h, double, double, double d) { h += grade * std::max(0., d); });
    } else if (type == kGaps) {
      /// at least one sample wide from level 1 on, so that every ring has its gap
      const double gap = level > 0 ? terrainResolution_ + (maxGap_ - terrainResolution_) * difficulty : 0.;
      const double period = gap + 0.6 + 0.4 * unit(gen);
      forEachSample([&](double& h, double, double, double d) {
        if (d > 0. && std::fmod(d, period) < gap) h = -kGapDepth;
      });
    } else if (type == kBlocks) {
      std::uniform_real_distribution<double> position(-0.5 * terrainSize_, 0.5 * terrainSize_), side(0.4, 1.2);
      const double blockHeight = 0.03 + (maxBlock_ - 0.03) * difficulty;
      for (int block = 0; block < int(terrainSize_ * terrainSize_ * 0.4); ++block) {
        const double cx = position(gen), cy = position(gen), hx = 0.5 * side(gen), hy = 0.5 * side(gen);
        const double dz = blockHeight * (2. * unit(gen) - 1.);
        const auto column = [&](double x) { return (x + 0.5 * terrainSize_) / spacing; };
        const auto row = [&](double y) { return (0.5 * terrainSize_ - y) / spacing; };
        forSamplesIn(int(std::floor(column(cx - hx))), int(std::ceil(column(cx + hx))), int(std::floor(row(cy + hy))),
                     int(std::ceil(row(cy - hy))), [&](double& h, double x, double y, double) {
          if (std::abs(x - cx) < hx && std::abs(y - cy) < hy) h += dz;
        });
      }
    }

    /// small uneven patches on top, as on gravel or grass, as steep at any sample spacing
    const double bumps =
        stairs ? 0. : ((type == kRough ? 0.04 : 0.015) * difficulty + 0.005) * terrainResolution_ / 0.1;
    for (auto& height : heights) height += bumps * (2. * unit(gen) - 1.);

    double mean = 0.;
    int count = 0;
    forEachSample([&](double& h, double, double, double d) { if (d < 0.) { mean += h; ++count; } });
    mean /= double(std::max(count, 1));
    forEachSample([&](double& h, double, double, double d) {
      const double flat = d < 0. ? 1. : sharpEdged ? 0. : std::clamp(1. - d, 0., 1.);
      h = flat * mean + (1. - flat) * h - mean;
    });

    std::vector<double> sorted = heights;
    std::sort(sorted.begin(), sorted.end());
    double largestStep = 0.;
    const auto at = [&](int i, int j) { return heights[size_t(j) * samples + i]; };
    for (int j = 0; j < samples; ++j)
      for (int i = 0; i + 1 < samples; ++i)
        largestStep = std::max({largestStep, std::abs(at(i + 1, j) - at(i, j)), std::abs(at(j, i + 1) - at(j, i))});
    std::cout << "[RAISIM_GYM] terrain level " << level << " variant " << variant << " (" << kTerrainNames[type]
              << "): 90% of heights within " << sorted[sorted.size() * 95 / 100] - sorted[sorted.size() * 5 / 100]
              << " m, largest step between samples " << largestStep << " m" << std::endl;
    return HeightMapResource::fromSamples(size_t(samples), size_t(samples), terrainSize_, terrainSize_, 0., 0.,
                                          heights);
  }

  /// ANYmal C with only its front depth camera, at the configured resolution: the sensor files of
  /// anymal_sensored.urdf also create a lidar, a rear camera and color cameras, whose full-size
  /// buffers take about 25 MB per environment.
  static std::string robotUrdf(const std::string& urdfPath, const Yaml::Node& depthCfg) {
    std::ifstream file(urdfPath);
    RSFATAL_IF(!file, "cannot read " << urdfPath)
    std::stringstream text;
    text << file.rdbuf();
    std::string urdf = text.str();
    const std::string link = "<link name=\"depth_camera_front_camera_parent\"/>";
    const size_t position = urdf.find(link);
    RSFATAL_IF(position == std::string::npos, urdfPath << " has no " << link)
    int width, height;
    double horizontalFov, near, far, tilt;
    READ_YAML(int, width, depthCfg["width"])
    READ_YAML(int, height, depthCfg["height"])
    READ_YAML(double, horizontalFov, depthCfg["horizontal_fov"])
    READ_YAML(double, near, depthCfg["near"])
    READ_YAML(double, far, depthCfg["far"])
    READ_YAML(double, tilt, depthCfg["tilt"])
    /// where realsense435.xml places the depth imager in this link, tilted down by `tilt` more
    std::stringstream sensor;
    sensor << "<link name=\"depth_camera_front_camera_parent\"><sensor name=\"depth\" type=\"depth\" "
           << "update_rate=\"10\"><data type=\"coordinates\"/>"
           << "<origin rpy=\"0 " << tilt << " 0\" xyz=\"0 -0.03 0.019\"/>"
           << "<camera horizontal_fov=\"" << horizontalFov << "\"><image width=\"" << width << "\" height=\""
           << height << "\"/><clip near=\"" << near << "\" far=\"" << far
           << "\"/><noise type=\"none\" mean=\"0\" stddev=\"0\"/></camera></sensor></link>";
    return urdf.replace(position, link.size(), sensor.str());
  }

  /// The robot model, parsed once and instantiated by every environment.
  static ArticulatedSystemResource sharedRobot(const std::string& urdf, const std::string& resourceDir) {
    static std::mutex mutex;
    static std::map<std::string, ArticulatedSystemResource> resources;
    std::lock_guard<std::mutex> lock(mutex);
    auto found = resources.find(urdf);
    if (found == resources.end()) {
      ArticulatedSystemOption options;
      options.convexifyCollisionMeshes = true;
      found = resources.emplace(urdf, ArticulatedSystemResource::load(urdf, resourceDir, {}, options)).first;
    }
    return found->second;
  }

  void replaceTerrain(const HeightMapResource* resource) {
    if (resource == terrainResource_) return;
    /// the server thread reads the world while a viewer is connected
    if (server_) server_->lockVisualizationServerMutex();
    if (terrain_) world_->removeObject(terrain_);
    terrain_ = world_->addHeightMap(*resource);
    if (server_) server_->unlockVisualizationServerMutex();
    terrainResource_ = resource;
  }

  static constexpr double kPi = 3.14159265358979323846;
  static constexpr double kFootX = 0.35, kFootY = 0.2;
  static constexpr double kActionClip = 5.;
  static constexpr double kTerminalReward = -2., kNegativeRewardScale = 0.1;
  static constexpr double kCostCurriculumRate = 0.997, kCommandCurriculumRate = 0.999;
  /// base height above the ground when standing, subtracted from the height samples (m)
  static constexpr double kNominalHeight = 0.5;
  /// cos of the largest roll or pitch before the robot counts as fallen
  static constexpr double kMaxTilt = 0.4;
  static constexpr double kCommandPeriod = 10.;
  /// time_ sums control_dt_, so that 500 steps of 0.02 s fall short of 10 s by rounding
  static constexpr double kTimeTolerance = 1e-9;
  /// height samples every kScanSpacing m, from kScanBack m behind the base to 1.2 m ahead and
  /// 0.7 m to each side: mostly what the front camera can see
  static constexpr int kScanX = 18, kScanY = 15, kScanPoints = kScanX * kScanY;
  static constexpr double kScanSpacing = 0.1, kScanBack = -0.5;
  /// a robot that walked this far from its spawn point moves up a level (m)
  static constexpr double kLevelUpDistance = 4.0;
  /// distance from the terrain edge that ends an episode (m)
  static constexpr double kEdgeMargin = 1.0;
  /// half the side of the flat square around the terrain center (m)
  static constexpr double kPlatformHalfSize = 1.0;
  /// largest spawn offset from the center on each axis: every foot starts on the platform (m)
  static constexpr double kSpawnRange = 0.5;
  /// depth of the gaps below the surrounding ground, deeper than a leg reaches (m)
  static constexpr double kGapDepth = 0.6;
  /// how far ahead of a swing foot the ground it should clear is looked up (m), half a stair tread
  static constexpr double kLookAhead = 0.15;

  int nJoints_ = 0;
  bool fallen_ = false;
  ArticulatedSystem* anymal_ = nullptr;
  HeightMap* terrain_ = nullptr;
  const HeightMapResource* terrainResource_ = nullptr;
  DepthCamera* depthCamera_ = nullptr;
  Eigen::VectorXd gcInit_, pTarget_, vTarget_, nominalJoints_, obDouble_, noiseAmplitude_;
  Eigen::VectorXd action_, rawAction_, previousRawAction_, previousJointVelocity_;
  Eigen::Vector3d bodyLinearVel_, bodyAngularVel_, gravity_, command_ = Eigen::Vector3d::Zero();
  Eigen::Vector4d footAirTime_, footApex_, footDescent_;
  Eigen::Vector4d swingApex_ = Eigen::Vector4d::Zero(), touchdownSpeed_ = Eigen::Vector4d::Zero();
  std::array<bool, 4> footContact_{};
  std::vector<size_t> feet_, thighs_, footFrames_;
  std::mt19937 gen_;
  double power_ = 0., baseHeight_ = 0., hipSplay_ = 0., footSlip_ = 0.;
  double airTimeTarget_ = 0., clearanceTarget_ = 0., nominalHeight_ = 0., costScale_ = 1., commandScale_ = 1.;
  double actionScale_ = 0., time_ = 0., maxTime_ = 0., nextCommandTime_ = 0., commandMinForward_ = 0.;
  double standingProbability_ = 0., noiseScale_ = 0., pushInterval_ = 0., pushSpeed_ = 0., nextPushTime_ = 0.;
  std::array<double, 2> frictionRange_{};
  /// the spawn point, and where the commands alone would have taken the robot from it
  Eigen::Vector2d spawn_ = Eigen::Vector2d::Zero(), commandedPosition_ = Eigen::Vector2d::Zero();
  double commandedYaw_ = 0.;
  std::array<double, 3> commandMax_{};

  std::vector<TerrainType> terrainTypes_;
  std::string terrainKey_;
  double terrainSize_ = 0., terrainResolution_ = 0.;
  double maxRoughness_ = 0., maxStep_ = 0., maxBlock_ = 0., maxStair_ = 0., maxSlope_ = 0., maxGap_ = 0.;
  double clearanceReach_ = 0.;
  int levelCount_ = 0, variantsPerType_ = 0, minInitialLevel_ = 0, maxInitialLevel_ = 0, terrainSeed_ = 0;
  /// the curriculum level on each terrain type
  std::vector<int> levels_;
  int terrainIndex_ = 0, episodeLevel_ = -1, episodeTerrain_ = -1;
  bool curriculum_ = true, episodeFell_ = false;
  double episodeDistance_ = 0.;
};

}

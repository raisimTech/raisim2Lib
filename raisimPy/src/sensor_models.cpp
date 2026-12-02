// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
#include "nanobind_helpers.hpp"

#include <array>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <nanobind/stl/array.h>

#include "raisim/World.hpp"
#include "raisim/sensors/CameraLens.hpp"
#include "raisim/sensors/SensorModels.hpp"

#include "converter.hpp"
#include "sensor_bindings.hpp"

namespace py = nanobind;

namespace {

using raisim::CameraDistortionModel;
using raisim::CameraFisheyeDistortion;
using raisim::CameraIntrinsics;
using raisim::CameraLensModel;
using raisim::CameraPinholeDistortion;
using raisim::CameraProjectionType;
using raisim::CameraShutter;
using raisim::SensorMaterialProperties;
using raisim::SensorReturnDetection;
using raisim::SensorSurfaceSample;
using raisim::World;
using raisimpy::raisingFatal;

using LidarScan = std::vector<raisim::Vec<3>, raisim::AlignedAllocator<raisim::Vec<3>, 32>>;

void bindLens(py::module_& m) {
  py::enum_<CameraDistortionModel>(m, "CameraDistortionModel", py::is_arithmetic())
      .value("NONE", CameraDistortionModel::NONE)
      .value("PLUMB_BOB", CameraDistortionModel::PLUMB_BOB)
      .value("RATIONAL_POLYNOMIAL", CameraDistortionModel::RATIONAL_POLYNOMIAL);

  py::class_<CameraPinholeDistortion>(
      m, "CameraPinholeDistortion",
      "OpenCV distortion of a pinhole lens: k1, k2, p1, p2, k3, k4, k5, k6, s1..s4, tauX, tauY.")
      .def(py::init<>())
      .def_rw("model", &CameraPinholeDistortion::model)
      .def_rw("k1", &CameraPinholeDistortion::k1)
      .def_rw("k2", &CameraPinholeDistortion::k2)
      .def_rw("p1", &CameraPinholeDistortion::p1)
      .def_rw("p2", &CameraPinholeDistortion::p2)
      .def_rw("k3", &CameraPinholeDistortion::k3)
      .def_rw("k4", &CameraPinholeDistortion::k4)
      .def_rw("k5", &CameraPinholeDistortion::k5)
      .def_rw("k6", &CameraPinholeDistortion::k6)
      .def_rw("s1", &CameraPinholeDistortion::s1)
      .def_rw("s2", &CameraPinholeDistortion::s2)
      .def_rw("s3", &CameraPinholeDistortion::s3)
      .def_rw("s4", &CameraPinholeDistortion::s4)
      .def_rw("tauX", &CameraPinholeDistortion::tauX)
      .def_rw("tauY", &CameraPinholeDistortion::tauY)
      .def("openCvCoefficients", &CameraPinholeDistortion::openCvCoefficients,
           "The 14 coefficients in OpenCV order.")
      .def("setOpenCvCoefficients",
           [](CameraPinholeDistortion& self, const std::vector<double>& values) {
             raisingFatal([&] { self.setOpenCvCoefficients(values); });
           },
           py::arg("values"),
           "Set the coefficients from an OpenCV distCoeffs vector of 0, 4, 5, 8, 12 or 14 values "
           "(0: NONE, 4 or 5: PLUMB_BOB, more: RATIONAL_POLYNOMIAL); RuntimeError otherwise.")
      .def("isIdentity", &CameraPinholeDistortion::isIdentity);

  m.def("parseCameraLensModelName",
        [](const std::string& name)
            -> std::optional<std::tuple<CameraProjectionType, CameraDistortionModel>> {
          CameraProjectionType projection = CameraProjectionType::PINHOLE;
          CameraDistortionModel distortion = CameraDistortionModel::NONE;
          if (!raisim::parseCameraLensModelName(name, projection, distortion)) return std::nullopt;
          return std::make_tuple(projection, distortion);
        },
        py::arg("name"),
        "(projection, distortion) of a lens model name (case-insensitive), or None if unknown.");
  m.def("resolveCameraIntrinsics", &raisim::resolveCameraIntrinsics, py::arg("lens"),
        py::arg("width"), py::arg("height"), py::arg("hFOV"),
        "Intrinsics with the unset focal lengths and principal point derived from the image size "
        "and hFOV.");
  m.def("cameraDistortionCoefficients", &raisim::cameraDistortionCoefficients, py::arg("lens"),
        "Distortion vector D of ROS CameraInfo / OpenCV for the lens.");
  m.def("distortNormalizedPoint",
        [](const CameraPinholeDistortion& distortion, double x, double y) {
          double xd = 0., yd = 0.;
          raisim::distortNormalizedPoint(distortion, x, y, xd, yd);
          return std::make_tuple(xd, yd);
        },
        py::arg("distortion"), py::arg("x"), py::arg("y"),
        "Distorted (xd, yd) of normalized coordinates (OpenCV optical frame).");
  m.def("undistortNormalizedPoint",
        [](const CameraPinholeDistortion& distortion, double xd, double yd,
           std::optional<std::array<double, 2>> guess) -> std::optional<std::tuple<double, double>> {
          double x = guess ? (*guess)[0] : 0., y = guess ? (*guess)[1] : 0.;
          if (!raisim::undistortNormalizedPoint(distortion, xd, yd, x, y, guess.has_value()))
            return std::nullopt;
          return std::make_tuple(x, y);
        },
        py::arg("distortion"), py::arg("xd"), py::arg("yd"), py::arg("guess") = py::none(),
        "Undistorted (x, y) of distorted normalized coordinates, or None beyond the lens' fold.");
  m.def("undistortFisheyeAngle",
        [](const CameraFisheyeDistortion& fisheye, double thetaD) -> std::optional<double> {
          double theta = 0.;
          if (!raisim::undistortFisheyeAngle(fisheye, thetaD, theta)) return std::nullopt;
          return theta;
        },
        py::arg("fisheye"), py::arg("thetaD"),
        "Ray angle of a distorted fisheye angle, or None if no angle in [0, pi] maps to it.");
  m.def("cameraPixelToRay",
        [](const CameraLensModel& lens, const CameraIntrinsics& intrinsics, double u,
           double v) -> std::optional<NDArray> {
          std::array<double, 3> ray{};
          if (!raisim::cameraPixelToRay(lens, intrinsics, u, v, ray)) return std::nullopt;
          NDArray out = make_ndarray_1d(3);
          for (size_t i = 0; i < 3; ++i) *ndarray_mutable_data(out, i) = ray[i];
          return out;
        },
        py::arg("lens"), py::arg("intrinsics"), py::arg("u"), py::arg("v"),
        "Unit ray (OpenCV optical frame) of a pixel, or None outside the lens' valid domain.");
  m.def("cameraRayToPixel",
        [](const CameraLensModel& lens, const CameraIntrinsics& intrinsics,
           const std::array<double, 3>& ray) -> std::optional<std::tuple<double, double>> {
          double u = 0., v = 0.;
          if (!raisim::cameraRayToPixel(lens, intrinsics, ray, u, v)) return std::nullopt;
          return std::make_tuple(u, v);
        },
        py::arg("lens"), py::arg("intrinsics"), py::arg("ray"),
        "Pixel (u, v) of a direction in the OpenCV optical frame, or None if it cannot be imaged.");
  m.def("fisheyeMaxRayAngle", &raisim::fisheyeMaxRayAngle, py::arg("hFOV"),
        "Largest ray angle from the optical axis that a fisheye camera images.");

  using raisim::CameraLensInverse;
  py::class_<CameraLensInverse>(
      m, "CameraLensInverse",
      "A lens prepared once for many inverse queries; each method returns what the free function of "
      "the same name returns for the lens.")
      .def(py::init<const CameraLensModel&>(), py::arg("lens"))
      .def("undistort",
           [](const CameraLensInverse& self, double xd, double yd,
              std::optional<std::array<double, 2>> guess)
               -> std::optional<std::tuple<double, double>> {
             double x = guess ? (*guess)[0] : 0., y = guess ? (*guess)[1] : 0.;
             if (!self.undistort(xd, yd, x, y, guess.has_value())) return std::nullopt;
             return std::make_tuple(x, y);
           },
           py::arg("xd"), py::arg("yd"), py::arg("guess") = py::none(),
           "undistortNormalizedPoint() with the lens's distortion.")
      .def("undistortFisheyeAngle",
           [](const CameraLensInverse& self, double thetaD) -> std::optional<double> {
             double theta = 0.;
             if (!self.undistortFisheyeAngle(thetaD, theta)) return std::nullopt;
             return theta;
           },
           py::arg("thetaD"), "undistortFisheyeAngle() with the lens's fisheye coefficients.")
      .def("pixelToRay",
           [](const CameraLensInverse& self, const CameraIntrinsics& intrinsics, double u,
              double v) -> std::optional<NDArray> {
             std::array<double, 3> ray{};
             if (!self.pixelToRay(intrinsics, u, v, ray)) return std::nullopt;
             NDArray out = make_ndarray_1d(3);
             for (size_t i = 0; i < 3; ++i) *ndarray_mutable_data(out, i) = ray[i];
             return out;
           },
           py::arg("intrinsics"), py::arg("u"), py::arg("v"), "cameraPixelToRay() with the lens.")
      .def("rayToPixel",
           [](const CameraLensInverse& self, const CameraIntrinsics& intrinsics,
              const std::array<double, 3>& ray) -> std::optional<std::tuple<double, double>> {
             double u = 0., v = 0.;
             if (!self.rayToPixel(intrinsics, ray, u, v)) return std::nullopt;
             return std::make_tuple(u, v);
           },
           py::arg("intrinsics"), py::arg("ray"), "cameraRayToPixel() with the lens.")
      .def("foldLimit", &CameraLensInverse::foldLimit,
           "Squared normalized radius (pinhole) or ray angle (fisheye) where the lens stops "
           "increasing monotonically; inf if it never does.");
}

void bindSensorModels(py::module_& m) {
  py::class_<CameraShutter> shutter(m, "CameraShutter", "Global or rolling shutter of a camera.");
  py::enum_<CameraShutter::Type>(shutter, "Type", py::is_arithmetic())
      .value("GLOBAL", CameraShutter::Type::GLOBAL)
      .value("ROLLING", CameraShutter::Type::ROLLING);
  py::enum_<CameraShutter::ReadoutDirection>(shutter, "ReadoutDirection", py::is_arithmetic())
      .value("TOP_TO_BOTTOM", CameraShutter::ReadoutDirection::TOP_TO_BOTTOM)
      .value("BOTTOM_TO_TOP", CameraShutter::ReadoutDirection::BOTTOM_TO_TOP)
      .value("LEFT_TO_RIGHT", CameraShutter::ReadoutDirection::LEFT_TO_RIGHT)
      .value("RIGHT_TO_LEFT", CameraShutter::ReadoutDirection::RIGHT_TO_LEFT);
  shutter.def(py::init<>())
      .def_rw("type", &CameraShutter::type)
      .def_rw("readoutTime", &CameraShutter::readoutTime)
      .def_rw("readoutDirection", &CameraShutter::readoutDirection)
      .def_rw("bands", &CameraShutter::bands)
      .def("isRolling", &CameraShutter::isRolling)
      .def("pixelTimeOffset", &CameraShutter::pixelTimeOffset, py::arg("column"), py::arg("row"),
           py::arg("width"), py::arg("height"),
           "Exposure start of a pixel relative to the capture time stamp, in seconds.")
      .def_static("parseType",
                  [](const std::string& name) -> std::optional<CameraShutter::Type> {
                    CameraShutter::Type type = CameraShutter::Type::GLOBAL;
                    if (!CameraShutter::parseType(name, type)) return std::nullopt;
                    return type;
                  },
                  py::arg("name"), "Type of \"global\" or \"rolling\", or None.")
      .def_static("parseReadoutDirection",
                  [](const std::string& name) -> std::optional<CameraShutter::ReadoutDirection> {
                    auto direction = CameraShutter::ReadoutDirection::TOP_TO_BOTTOM;
                    if (!CameraShutter::parseReadoutDirection(name, direction)) return std::nullopt;
                    return direction;
                  },
                  py::arg("name"), "Readout direction of a name such as \"top_to_bottom\", or None.");

  py::class_<SensorMaterialProperties>(
      m, "SensorMaterialProperties",
      "How active sensors (active-stereo depth cameras, LiDARs) see a physics material.")
      .def(py::init<>())
      .def_rw("nirReflectance", &SensorMaterialProperties::nirReflectance)
      .def_rw("retroreflectivity", &SensorMaterialProperties::retroreflectivity)
      .def_rw("transmission", &SensorMaterialProperties::transmission)
      .def_rw("specularity", &SensorMaterialProperties::specularity)
      .def("passesThrough", &SensorMaterialProperties::passesThrough, py::arg("incidence"),
           py::arg("glintAngle"))
      .def("blocksWithoutReturn", &SensorMaterialProperties::blocksWithoutReturn,
           py::arg("incidence"), py::arg("glintAngle"))
      .def("effectiveReflectance", &SensorMaterialProperties::effectiveReflectance,
           py::arg("incidence"), py::arg("glintAngle"))
      .def("isValid", &SensorMaterialProperties::isValid);

  py::class_<SensorReturnDetection>(
      m, "SensorReturnDetection",
      "Detection probability of an active-sensor return from its strength and range.")
      .def(py::init<>())
      .def_rw("minReflectance", &SensorReturnDetection::minReflectance)
      .def_rw("minReflectanceRange", &SensorReturnDetection::minReflectanceRange)
      .def_rw("detectionSoftness", &SensorReturnDetection::detectionSoftness)
      .def_rw("glintAngle", &SensorReturnDetection::glintAngle)
      .def("detectionProbability", &SensorReturnDetection::detectionProbability,
           py::arg("strength"), py::arg("range"))
      .def("isValid", &SensorReturnDetection::isValid);

  py::class_<SensorSurfaceSample>(
      m, "SensorSurfaceSample",
      "Surface at which an active-sensor ray ended: |cos| of the incidence and its sensor material.")
      .def(py::init<>())
      .def("__init__",
           [](SensorSurfaceSample* self, double cosIncidence,
              const SensorMaterialProperties& material) {
             new (self) SensorSurfaceSample{cosIncidence, &material};
           },
           py::arg("cosIncidence"), py::arg("material"), py::keep_alive<1, 3>())
      .def_rw("cosIncidence", &SensorSurfaceSample::cosIncidence)
      .def_prop_rw(
          "material", [](const SensorSurfaceSample& self) { return self.material; },
          [](SensorSurfaceSample& self, const SensorMaterialProperties& material) {
            self.material = &material;
          },
          py::for_getter(py::rv_policy::reference_internal),
          py::for_setter(py::keep_alive<1, 2>()));

  m.def("lidarReflectivityByte", &raisim::lidarReflectivityByte, py::arg("rhoEff"),
        "Velodyne / Ouster calibrated reflectivity byte of an effective reflectance.");
}

py::list surfaceSampleList(const std::vector<SensorSurfaceSample>& surfaces) {
  std::vector<std::pair<const SensorMaterialProperties*, py::object>> materials;
  py::list samples;
  for (const auto& surface : surfaces) {
    py::object material;
    for (const auto& known : materials)
      if (known.first == surface.material) material = known.second;
    if (!material.is_valid() && surface.material != nullptr) {
      material = py::cast(*surface.material, py::rv_policy::copy);
      materials.emplace_back(surface.material, material);
    }
    const SensorMaterialProperties* owned =
        material.is_valid() ? py::inst_ptr<SensorMaterialProperties>(material) : nullptr;
    py::object sample = py::cast(SensorSurfaceSample{surface.cosIncidence, owned});
    if (material.is_valid()) py::detail::keep_alive(sample.ptr(), material.ptr());
    samples.append(sample);
  }
  return samples;
}

}  // namespace

void init_sensor_models(py::module_& m) {
  bindLens(m);
  bindSensorModels(m);
}

void init_sensor_world(py::class_<World>& world) {
  py::class_<World::SensorRayHit>(world, "SensorRayHit", "Surface found by World.rayTestSensor().")
      .def(py::init<>())
      .def_prop_ro("position",
                   [](const World::SensorRayHit& hit) { return convert_vec_to_np(hit.position); },
                   py::for_getter(py::rv_policy::move))
      .def_prop_ro("normal",
                   [](const World::SensorRayHit& hit) { return convert_vec_to_np(hit.normal); },
                   py::for_getter(py::rv_policy::move))
      .def_ro("distance", &World::SensorRayHit::distance)
      .def_ro("cosIncidence", &World::SensorRayHit::cosIncidence)
      .def_prop_ro("object", [](const World::SensorRayHit& hit) { return hit.object; },
                   py::for_getter(py::rv_policy::reference))
      .def_ro("localIdx", &World::SensorRayHit::localIdx)
      .def_ro("material", &World::SensorRayHit::material)
      .def_ro("returns", &World::SensorRayHit::returns);

  py::class_<World::RayCastBody>(world, "RayCastBody",
                                 "Collision body as ray tests see it (World.getRayCastBodies()).")
      .def_prop_ro("position",
                   [](const World::RayCastBody& body) { return convert_vec_to_np(body.position); },
                   py::for_getter(py::rv_policy::move))
      .def_prop_ro("rotation",
                   [](const World::RayCastBody& body) { return convert_mat_to_np(body.rotation); },
                   py::for_getter(py::rv_policy::move))
      .def_prop_ro("object", [](const World::RayCastBody& body) { return body.object; },
                   py::for_getter(py::rv_policy::reference))
      .def_ro("localIdx", &World::RayCastBody::localIdx)
      .def_ro("collisionGroup", &World::RayCastBody::collisionGroup)
      .def_ro("collisionMask", &World::RayCastBody::collisionMask)
      .def_ro("sensorMaterial", &World::RayCastBody::sensorMaterial);

  py::class_<World::BodySensorMaterial>(
      world, "BodySensorMaterial", "Sensor material of one collision body (World.getBodySensorMaterials()).")
      .def_prop_ro("object", [](const World::BodySensorMaterial& body) { return body.object; },
                   py::for_getter(py::rv_policy::reference))
      .def_ro("localIdx", &World::BodySensorMaterial::localIdx)
      .def_ro("material", &World::BodySensorMaterial::material);

  world
      .def("setSensorMaterial",
           [](World& self, const std::string& name, const SensorMaterialProperties& properties) {
             raisingFatal([&] { self.setSensorMaterial(name, properties); });
           },
           py::arg("physicsMaterialName"), py::arg("properties"),
           "Register how active sensors see a physics material (RuntimeError for an empty name "
           "or invalid properties).")
      .def("removeSensorMaterial", &World::removeSensorMaterial, py::arg("physicsMaterialName"))
      .def("getSensorMaterial", &World::getSensorMaterial, py::arg("physicsMaterialName"))
      .def("getSensorMaterials", [](const World& self) { return self.getSensorMaterials(); },
           "Registered (physics material name, sensor material) pairs, sorted by name.")
      .def("getSensorMaterialOfBody", &World::getSensorMaterialOfBody, py::arg("object"),
           py::arg("localIdx") = 0,
           "Sensor material of the first collision body of (object, localIdx).")
      .def("getBodySensorMaterials",
           [](World& self) {
             std::vector<World::BodySensorMaterial> materials;
             self.getBodySensorMaterials(materials);
             return materials;
           },
           "Sensor materials of all collision bodies in one pass, in collision-body order. Like "
           "getObject(), each row's object belongs to the World: use it only while the World "
           "holds it.")
      .def("getSensorMaterialOfHit", &World::getSensorMaterialOfHit, py::arg("hit"),
           "Sensor material of the collision body a rayTest() hit.")
      .def("rayTestSensor",
           [](World& self, const Eigen::Vector3d& start, const Eigen::Vector3d& direction,
              double length, double glintAngle, size_t objectId, size_t localId,
              raisim::CollisionGroup collisionMask) -> std::optional<World::SensorRayHit> {
             World::SensorRayHit hit;
             if (!self.rayTestSensor(raisim::Vec<3>(start), raisim::Vec<3>(direction), length,
                                     glintAngle, hit, objectId, localId, collisionMask))
               return std::nullopt;
             return hit;
           },
           py::arg("start"), py::arg("direction"), py::arg("length"), py::arg("glintAngle"),
           py::arg("objectId") = size_t(-10), py::arg("localId") = size_t(-10),
           py::arg("collisionMask") = raisim::CollisionGroup(-1),
           "Cast a ray as an active sensor sees the world (through transparent surfaces); the hit "
           "or None.")
      .def("rayTestLidar",
           [](World& self, const NDArray& rot, const NDArray& pos, double yawStartAngle,
              double yawIncrement, size_t yawCount, double pitchStartAngle, double pitchIncrement,
              size_t pitchCount, double rangeMin, double rangeMax, size_t objectId, size_t localId,
              raisim::CollisionGroup collisionMask) {
             LidarScan scan;
             self.rayTestLidar(convert_np_to_mat<3, 3>(rot), convert_np_to_vec<3>(pos),
                               yawStartAngle, yawIncrement, yawCount, pitchStartAngle,
                               pitchIncrement, pitchCount, rangeMin, rangeMax, objectId, localId,
                               collisionMask, scan);
             return raisimpy::pointArray(scan);
           },
           py::arg("rot"), py::arg("pos"), py::arg("yawStartAngle"), py::arg("yawIncrement"),
           py::arg("yawCount"), py::arg("pitchStartAngle"), py::arg("pitchIncrement"),
           py::arg("pitchCount"), py::arg("rangeMin"), py::arg("rangeMax"),
           py::arg("objectId") = size_t(-10), py::arg("localId") = size_t(-10),
           py::arg("collisionMask") = raisim::CollisionGroup(-1),
           "Cast a lidar sweep; returns the hit points (N, 3) in the sensor frame.")
      .def("rayTestLidar",
           [](World& self, const NDArray& rot, const NDArray& pos, double yawStartAngle,
              double yawIncrement, size_t yawCount, double pitchStartAngle, double pitchIncrement,
              size_t pitchCount, double rangeMin, double rangeMax, size_t objectId, size_t localId,
              raisim::CollisionGroup collisionMask, double glintAngle) {
             LidarScan scan;
             std::vector<SensorSurfaceSample> surfaces;
             self.rayTestLidar(convert_np_to_mat<3, 3>(rot), convert_np_to_vec<3>(pos),
                               yawStartAngle, yawIncrement, yawCount, pitchStartAngle,
                               pitchIncrement, pitchCount, rangeMin, rangeMax, objectId, localId,
                               collisionMask, glintAngle, scan, surfaces);
             return std::make_tuple(raisimpy::pointArray(scan), surfaceSampleList(surfaces));
           },
           py::arg("rot"), py::arg("pos"), py::arg("yawStartAngle"), py::arg("yawIncrement"),
           py::arg("yawCount"), py::arg("pitchStartAngle"), py::arg("pitchIncrement"),
           py::arg("pitchCount"), py::arg("rangeMin"), py::arg("rangeMax"),
           py::arg("objectId") = size_t(-10), py::arg("localId") = size_t(-10),
           py::arg("collisionMask") = raisim::CollisionGroup(-1), py::kw_only(),
           py::arg("glintAngle"),
           "Cast a lidar sweep through transparent surfaces (REFLECTANCE model, selected by the "
           "keyword glintAngle); returns the hit points (N, 3) and one SensorSurfaceSample per "
           "point, whose materials are copies.")
      .def("getRayCastBodies",
           [](World& self) {
             std::vector<World::RayCastBody> bodies;
             self.getRayCastBodies(bodies);
             return bodies;
           },
           "Collision bodies as ray tests see them, with their poses and sensor materials. Like "
           "getObject(), each body's object belongs to the World: use it only while the World "
           "holds it.");
}

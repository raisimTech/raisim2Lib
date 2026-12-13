/**
 * Python wrappers for raisim.sensors using nanobind.
 */

#include "nanobind_helpers.hpp"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <nanobind/stl/array.h>

#include "raisim/World.hpp"
#include "raisim/sensors/SensorSet.hpp"
#include "raisim/sensors/InertialMeasurementUnit.hpp"
#include "raisim/sensors/RGBSensor.hpp"
#include "raisim/sensors/DepthSensor.hpp"
#include "raisim/sensors/SpinningLidar.hpp"

#include "converter.hpp"
#include "sensor_bindings.hpp"

namespace py = nanobind;

namespace {

using raisimpy::InputArray;
using raisimpy::imageShape;
using raisimpy::ownedArray;
using raisimpy::raisingFatal;

template <typename Allocator>
NDArray vec3_list_to_ndarray(const std::vector<raisim::Vec<3>, Allocator> &data) {
    return raisimpy::pointArray(data);
}

std::vector<raisim::Vec<3>> ndarray_to_vec3_list(const NDArray &array) {
    std::vector<raisim::Vec<3>> out;
    raisimpy::copyPoints(array, out);
    return out;
}

}  // namespace

void init_wrench_sensors(py::module_& m);
void init_segmentation(py::module_& m);
void init_sensor_models(py::module_& m);
void init_ground_truth(py::module_& m);
#if RAISIMPY_HAS_EXTRA_SENSORS
void init_extra_sensors(py::module_& m);
#endif

void init_sensors(py::module_ &m) {
    init_sensor_models(m);

    py::enum_<raisim::Sensor::Type>(m, "SensorType", py::is_arithmetic())
        .value("UNKNOWN", raisim::Sensor::Type::UNKNOWN)
        .value("RGB", raisim::Sensor::Type::RGB)
        .value("DEPTH", raisim::Sensor::Type::DEPTH)
        .value("IMU", raisim::Sensor::Type::IMU)
        .value("SPINNING_LIDAR", raisim::Sensor::Type::SPINNING_LIDAR)
#if RAISIMPY_HAS_WRENCH_SENSORS
        .value("FORCE", raisim::Sensor::Type::FORCE)
        .value("TACTILE", raisim::Sensor::Type::TACTILE)
#endif
#if RAISIMPY_HAS_SEGMENTATION
        .value("SEGMENTATION", raisim::Sensor::Type::SEGMENTATION)
#endif
        .value("NORMAL", raisim::Sensor::Type::NORMAL)
#if RAISIMPY_HAS_EXTRA_SENSORS
        .value("MAGNETOMETER", raisim::Sensor::Type::MAGNETOMETER)
        .value("BAROMETER", raisim::Sensor::Type::BAROMETER)
        .value("GNSS", raisim::Sensor::Type::GNSS)
        .value("THERMAL", raisim::Sensor::Type::THERMAL)
        .value("EVENT", raisim::Sensor::Type::EVENT)
#endif
        .value("OPTICAL_FLOW", raisim::Sensor::Type::OPTICAL_FLOW);

    py::enum_<raisim::Sensor::MeasurementSource>(m, "SensorMeasurementSource", py::is_arithmetic())
        .value("RAISIM", raisim::Sensor::MeasurementSource::RAISIM)
        .value("MANUAL", raisim::Sensor::MeasurementSource::MANUAL);

    py::class_<raisim::Sensor>(m, "Sensor")
        .def("getPosition", [](raisim::Sensor &self) { return convert_vec_to_np(self.getPosition()); })
        .def("getOrientation", [](raisim::Sensor &self) { return convert_mat_to_np(self.getOrientation()); })
        .def("getFramePosition", [](raisim::Sensor &self) { return convert_vec_to_np(self.getFramePosition()); })
        .def("getFrameOrientation", [](raisim::Sensor &self) { return convert_mat_to_np(self.getFrameOrientation()); })
        .def("getPosInSensorFrame", [](raisim::Sensor &self) { return convert_vec_to_np(self.getPosInSensorFrame()); })
        .def("getOriInSensorFrame", [](raisim::Sensor &self) { return convert_mat_to_np(self.getOriInSensorFrame()); })
        .def("getName", &raisim::Sensor::getName)
        .def("getFullName", &raisim::Sensor::getFullName)
        .def("getSensorSetModel", &raisim::Sensor::getSensorSetModel)
        .def("getSerialNumber", &raisim::Sensor::getSerialNumber)
        .def("setSerialNumber", &raisim::Sensor::setSerialNumber)
        .def("getType", &raisim::Sensor::getType)
        .def("getUpdateRate", &raisim::Sensor::getUpdateRate)
        .def("getUpdateTimeStamp", &raisim::Sensor::getUpdateTimeStamp)
        .def("getAcquisitionTimeStamp", &raisim::Sensor::getAcquisitionTimeStamp,
             "Acquisition time of the newest measurement or capture, delivered or not.")
        .def("capturesDelayed", &raisim::Sensor::capturesDelayed,
             "True for a camera or lidar with a positive latency or latencyJitter.")
        .def("setUpdateRate", &raisim::Sensor::setUpdateRate)
        .def("setUpdateTimeStamp", &raisim::Sensor::setUpdateTimeStamp)
        .def("updatePose", &raisim::Sensor::updatePose)
        .def("getMeasurementSource", &raisim::Sensor::getMeasurementSource)
        .def("setMeasurementSource", [](raisim::Sensor& self, raisim::Sensor::MeasurementSource source) {
            raisingFatal([&] { self.setMeasurementSource(source); });
          }, py::arg("source"))
        .def("getFrameId", &raisim::Sensor::getFrameId)
        .def("lockMutex", &raisim::Sensor::lockMutex, py::call_guard<py::gil_scoped_release>())
        .def("unlockMutex", &raisim::Sensor::unlockMutex)
        .def("lock", &raisim::Sensor::lock, py::call_guard<py::gil_scoped_release>())
        .def("unlock", &raisim::Sensor::unlock);

    py::class_<raisim::SensorSet>(m, "SensorSet")
        .def("getSensors", [](raisim::SensorSet &self) { return self.getSensors(); },
             py::rv_policy::reference_internal)
        .def("getSensor", &raisim::SensorSet::getSensorRawPtr, py::rv_policy::reference_internal)
        .def("getModel", &raisim::SensorSet::getModel)
        .def("getSerialNumber", &raisim::SensorSet::getSerialNumber)
        .def("getName", &raisim::SensorSet::getName);

    py::enum_<raisim::CameraProjectionType>(m, "CameraProjectionType")
        .value("PINHOLE", raisim::CameraProjectionType::PINHOLE)
        .value("FISHEYE_EQUIDISTANT", raisim::CameraProjectionType::FISHEYE_EQUIDISTANT);
    py::class_<raisim::CameraIntrinsics>(m, "CameraIntrinsics")
        .def(py::init<>())
        .def_rw("fx", &raisim::CameraIntrinsics::fx).def_rw("fy", &raisim::CameraIntrinsics::fy)
        .def_rw("cx", &raisim::CameraIntrinsics::cx).def_rw("cy", &raisim::CameraIntrinsics::cy)
        .def("hasExplicitFocalLength", &raisim::CameraIntrinsics::hasExplicitFocalLength)
        .def("hasExplicitPrincipalPoint", &raisim::CameraIntrinsics::hasExplicitPrincipalPoint);
    py::class_<raisim::CameraFisheyeDistortion>(m, "CameraFisheyeDistortion")
        .def(py::init<>()).def_rw("k1", &raisim::CameraFisheyeDistortion::k1)
        .def_rw("k2", &raisim::CameraFisheyeDistortion::k2)
        .def_rw("k3", &raisim::CameraFisheyeDistortion::k3)
        .def_rw("k4", &raisim::CameraFisheyeDistortion::k4);
    py::class_<raisim::CameraLensModel>(m, "CameraLensModel")
        .def(py::init<>()).def_rw("projection", &raisim::CameraLensModel::projection)
        .def_rw("intrinsics", &raisim::CameraLensModel::intrinsics)
        .def_rw("fisheye", &raisim::CameraLensModel::fisheye)
        .def_rw("distortion", &raisim::CameraLensModel::distortion)
        .def("isFisheye", &raisim::CameraLensModel::isFisheye)
        .def("isIdealPinhole", &raisim::CameraLensModel::isIdealPinhole)
        .def("setModel", [](raisim::CameraLensModel &self, const std::string &name) {
            raisingFatal([&] { self.setModel(name); });
        }, py::arg("name"), "Select the projection and distortion model by name (RuntimeError if unknown).")
        .def("setOpenCvPinhole", [](raisim::CameraLensModel &self, double fx, double fy, double cx,
                                    double cy, const std::vector<double> &coefficients) {
            const size_t n = coefficients.size();
            if (n != 0 && n != 4 && n != 5 && n != 8 && n != 12 && n != 14)
                throw std::invalid_argument("OpenCV pinhole distortion needs 0, 4, 5, 8, 12 or 14 coefficients");
            raisingFatal([&] { self.setOpenCvPinhole(fx, fy, cx, cy, coefficients); });
        }, py::arg("fx"), py::arg("fy"), py::arg("cx"), py::arg("cy"),
           py::arg("coefficients") = std::vector<double>(),
           "Pinhole projection from an OpenCV camera matrix and distortion vector (0, 4, 5, 8, 12 or 14 values).")
        .def("projectionName", &raisim::CameraLensModel::projectionName)
        .def("distortionModel", &raisim::CameraLensModel::distortionModel)
        .def("setOpenCvFisheye", &raisim::CameraLensModel::setOpenCvFisheye,
             py::arg("fx"),py::arg("fy"),py::arg("cx"),py::arg("cy"),
             py::arg("k1")=0.,py::arg("k2")=0.,py::arg("k3")=0.,py::arg("k4")=0.);

    py::enum_<raisim::RGBCamera::RGBCameraProperties::NoiseType>(m, "RGBCameraNoiseType",
                                                                 py::is_arithmetic())
        .value("GAUSSIAN", raisim::RGBCamera::RGBCameraProperties::NoiseType::GAUSSIAN)
        .value("UNIFORM", raisim::RGBCamera::RGBCameraProperties::NoiseType::UNIFORM)
        .value("NO_NOISE", raisim::RGBCamera::RGBCameraProperties::NoiseType::NO_NOISE);

    py::class_<raisim::RGBCamera::RGBCameraProperties>(m, "RGBCameraProperties")
        .def(py::init<>())
        .def_rw("name", &raisim::RGBCamera::RGBCameraProperties::name)
        .def_rw("full_name", &raisim::RGBCamera::RGBCameraProperties::full_name)
        .def_rw("width", &raisim::RGBCamera::RGBCameraProperties::width)
        .def_rw("height", &raisim::RGBCamera::RGBCameraProperties::height)
        .def_rw("xOffset", &raisim::RGBCamera::RGBCameraProperties::xOffset)
        .def_rw("yOffset", &raisim::RGBCamera::RGBCameraProperties::yOffset)
        .def_rw("clipNear", &raisim::RGBCamera::RGBCameraProperties::clipNear)
        .def_rw("clipFar", &raisim::RGBCamera::RGBCameraProperties::clipFar)
        .def_rw("hFOV", &raisim::RGBCamera::RGBCameraProperties::hFOV)
        .def_rw("lens", &raisim::RGBCamera::RGBCameraProperties::lens)
        .def_rw("noiseType", &raisim::RGBCamera::RGBCameraProperties::noiseType)
        .def_rw("mean", &raisim::RGBCamera::RGBCameraProperties::mean)
        .def_rw("std", &raisim::RGBCamera::RGBCameraProperties::std)
        .def_rw("shotNoise", &raisim::RGBCamera::RGBCameraProperties::shotNoise)
        .def_rw("rowNoiseStd", &raisim::RGBCamera::RGBCameraProperties::rowNoiseStd)
        .def_rw("seed", &raisim::RGBCamera::RGBCameraProperties::seed)
        .def_rw("format", &raisim::RGBCamera::RGBCameraProperties::format)
        .def_rw("shutter", &raisim::RGBCamera::RGBCameraProperties::shutter)
        .def_rw("latency", &raisim::RGBCamera::RGBCameraProperties::latency)
        .def_rw("latencyJitter", &raisim::RGBCamera::RGBCameraProperties::latencyJitter)
        .def_static("stringToNoiseType",
                    &raisim::RGBCamera::RGBCameraProperties::stringToNoiseType);

    py::class_<raisim::RGBCamera, raisim::Sensor> rgbCamera(m, "RGBCamera");
    rgbCamera.def_static("getStaticType", &raisim::RGBCamera::getType)
        .def("applyNoise", py::overload_cast<>(&raisim::RGBCamera::applyNoise))
        .def("resetNoise", &raisim::RGBCamera::resetNoise)
        .def("setProperties", &raisim::RGBCamera::setProperties)
        .def("getProperties", &raisim::RGBCamera::getProperties, py::rv_policy::copy)
        .def("getImageBuffer", [](const raisim::RGBCamera &self) {
            const auto &image = self.getImageBuffer();
            return py::bytes(image.data(), image.size());
        })
        .def("setImageBuffer", &raisim::RGBCamera::setImageBuffer)
        .def("setImageBuffer", [](raisim::RGBCamera &self, const py::bytes &image) {
            self.setImageBuffer(std::vector<char>(image.c_str(), image.c_str() + image.size()));
        })
        .def("getCaptureImageBuffer", [](raisim::RGBCamera &self) {
            const auto &image = self.getCaptureImageBuffer();
            return py::bytes(image.data(), image.size());
        }, "Copy of the BGRA image of the next capture (the delivered image without latency).")
        .def("setCaptureImageBuffer", [](raisim::RGBCamera &self, const py::bytes &image) {
            auto &capture = self.getCaptureImageBuffer();
            if (image.size() != capture.size())
                throw std::invalid_argument("the RGB capture needs " + std::to_string(capture.size()) +
                                            " bytes, got " + std::to_string(image.size()));
            std::copy(image.c_str(), image.c_str() + image.size(), capture.begin());
        }, py::arg("image"), "Write the BGRA image of the next capture; then applyNoise() and commitCapture().");
    raisimpy::bindCaptureDelivery(rgbCamera);

    py::enum_<raisim::DepthCamera::DepthCameraProperties::NoiseType>(m, "DepthCameraNoiseType",
                                                                     py::is_arithmetic())
        .value("GAUSSIAN", raisim::DepthCamera::DepthCameraProperties::NoiseType::GAUSSIAN)
        .value("UNIFORM", raisim::DepthCamera::DepthCameraProperties::NoiseType::UNIFORM)
        .value("NO_NOISE", raisim::DepthCamera::DepthCameraProperties::NoiseType::NO_NOISE);

    py::enum_<raisim::DepthCamera::Frame>(m, "DepthCameraFrame", py::is_arithmetic())
        .value("SENSOR_FRAME", raisim::DepthCamera::Frame::SENSOR_FRAME)
        .value("ROOT_FRAME", raisim::DepthCamera::Frame::ROOT_FRAME)
        .value("WORLD_FRAME", raisim::DepthCamera::Frame::WORLD_FRAME);

    using DepthProperties = raisim::DepthCamera::DepthCameraProperties;
    py::enum_<DepthProperties::DepthModel>(m, "DepthCameraDepthModel", py::is_arithmetic())
        .value("IDEAL", DepthProperties::DepthModel::IDEAL)
        .value("ACTIVE_STEREO", DepthProperties::DepthModel::ACTIVE_STEREO);

    py::class_<DepthProperties::ActiveStereo>(m, "DepthCameraActiveStereo",
                                              "Parameters of the ACTIVE_STEREO depth model.")
        .def(py::init<>())
        .def_rw("baseline", &DepthProperties::ActiveStereo::baseline)
        .def_rw("maxDisparity", &DepthProperties::ActiveStereo::maxDisparity)
        .def_rw("subpixelNoiseStd", &DepthProperties::ActiveStereo::subpixelNoiseStd)
        .def_rw("disparityResolution", &DepthProperties::ActiveStereo::disparityResolution)
        .def_rw("noiseCorrelationLength", &DepthProperties::ActiveStereo::noiseCorrelationLength)
        .def_rw("edgeShiftStd", &DepthProperties::ActiveStereo::edgeShiftStd)
        .def_rw("edgeFatteningPixels", &DepthProperties::ActiveStereo::edgeFatteningPixels)
        .def_rw("detection", &DepthProperties::ActiveStereo::detection);

    py::class_<raisim::DepthCamera::DepthCameraProperties>(m, "DepthCameraProperties")
        .def(py::init<>())
        .def_rw("name", &raisim::DepthCamera::DepthCameraProperties::name)
        .def_rw("full_name", &raisim::DepthCamera::DepthCameraProperties::full_name)
        .def_rw("width", &raisim::DepthCamera::DepthCameraProperties::width)
        .def_rw("height", &raisim::DepthCamera::DepthCameraProperties::height)
        .def_rw("xOffset", &raisim::DepthCamera::DepthCameraProperties::xOffset)
        .def_rw("yOffset", &raisim::DepthCamera::DepthCameraProperties::yOffset)
        .def_rw("clipNear", &raisim::DepthCamera::DepthCameraProperties::clipNear)
        .def_rw("clipFar", &raisim::DepthCamera::DepthCameraProperties::clipFar)
        .def_rw("hFOV", &raisim::DepthCamera::DepthCameraProperties::hFOV)
        .def_rw("lens", &raisim::DepthCamera::DepthCameraProperties::lens)
        .def_rw("noiseType", &raisim::DepthCamera::DepthCameraProperties::noiseType)
        .def_rw("mean", &raisim::DepthCamera::DepthCameraProperties::mean)
        .def_rw("std", &raisim::DepthCamera::DepthCameraProperties::std)
        .def_rw("stdDepthSquared", &raisim::DepthCamera::DepthCameraProperties::stdDepthSquared)
        .def_rw("resolution", &raisim::DepthCamera::DepthCameraProperties::resolution)
        .def_rw("dropoutProbability", &raisim::DepthCamera::DepthCameraProperties::dropoutProbability)
        .def_rw("seed", &raisim::DepthCamera::DepthCameraProperties::seed)
        .def_rw("format", &raisim::DepthCamera::DepthCameraProperties::format)
        .def_rw("shutter", &DepthProperties::shutter)
        .def_rw("latency", &DepthProperties::latency)
        .def_rw("latencyJitter", &DepthProperties::latencyJitter)
        .def_rw("depthModel", &DepthProperties::depthModel)
        .def_rw("activeStereo", &DepthProperties::activeStereo)
        .def_static("stringToNoiseType",
                    &raisim::DepthCamera::DepthCameraProperties::stringToNoiseType)
        .def_static("stringToDepthModel", [](const std::string &name) {
            return raisingFatal([&] { return DepthProperties::stringToDepthModel(name); });
        }, py::arg("name"), "Depth model of \"ideal\" or \"active_stereo\" (RuntimeError otherwise).")
        .def_static("realSenseD435", &DepthProperties::realSenseD435,
                    "Intel RealSense D435 depth stream at 848x480 with the ACTIVE_STEREO model.")
        .def_static("realSenseD415", &DepthProperties::realSenseD415,
                    "Intel RealSense D415 depth stream at 1280x720 with the ACTIVE_STEREO model.");

    py::class_<raisim::DepthCamera, raisim::Sensor> depthCamera(m, "DepthCamera");
    depthCamera.def_static("getStaticType", &raisim::DepthCamera::getType)
        .def("applyNoise", py::overload_cast<>(&raisim::DepthCamera::applyNoise))
        .def("resetNoise", &raisim::DepthCamera::resetNoise)
        .def("updateRayDirections", &raisim::DepthCamera::updateRayDirections)
        .def("update", &raisim::DepthCamera::update, py::arg("world"),
             "Ray-cast one depth image (what the RAISIM measurement source does at its update rate).")
        .def("getDepthArray", py::overload_cast<>(&raisim::DepthCamera::getDepthArray, py::const_))
        .def("setDepthArray", &raisim::DepthCamera::setDepthArray)
        .def("get3DPoints", [](const raisim::DepthCamera &self) {
            return vec3_list_to_ndarray(self.get3DPoints());
        })
        .def("set3DPoints", [](raisim::DepthCamera &self, const NDArray &points) {
            self.set3DPoints(ndarray_to_vec3_list(points));
        })
        .def("getProperties", py::overload_cast<>(&raisim::DepthCamera::getProperties), py::rv_policy::reference_internal)
        .def("depthToPointCloud", [](const raisim::DepthCamera &self,
                                     const std::vector<float> &depthArray,
                                     bool isInSensorFrame) {
            std::vector<raisim::Vec<3>> points;
            self.depthToPointCloud(depthArray, points, isInSensorFrame);
            return vec3_list_to_ndarray(points);
        }, py::arg("depthArray"), py::arg("isInSensorFrame") = false)
        .def("getPrecomputedRayDir", [](const raisim::DepthCamera &self) {
            return vec3_list_to_ndarray(self.getPrecomputedRayDir());
        })
        .def("getReturnStrengthArray", [](const raisim::DepthCamera &self) -> std::optional<raisimpy::OwnedArray<float>> {
            const auto &strength = self.getReturnStrengthArray();
            if (strength.empty()) return std::nullopt;
            const auto &p = self.getProperties();
            return ownedArray(strength, imageShape(strength.size(), p.width, p.height));
        }, "Return strength (height, width) of the delivered ACTIVE_STEREO capture; None for IDEAL.")
        .def("getCaptureDepthArray", [](raisim::DepthCamera &self) {
            const auto &p = self.getProperties();
            const auto &depth = self.getCaptureDepthArray();
            return ownedArray(depth, imageShape(depth.size(), p.width, p.height));
        }, "Copy of the depth image of the next capture (the delivered image without latency).")
        .def("setCaptureDepthArray", [](raisim::DepthCamera &self, const InputArray<float> &depth) {
            raisimpy::copyCapture(depth, self.getCaptureDepthArray(), "the depth capture");
        }, py::arg("depth"), "Write the depth image of the next capture; then applyNoise() and commitCapture().")
        .def("getCaptureReturnStrengthArray", [](raisim::DepthCamera &self) -> std::optional<raisimpy::OwnedArray<float>> {
            const auto &strength = self.getCaptureReturnStrengthArray();
            if (strength.empty()) return std::nullopt;
            const auto &p = self.getProperties();
            return ownedArray(strength, imageShape(strength.size(), p.width, p.height));
        }, "Copy of the return strength of the next capture; None for IDEAL.")
        .def("setCaptureReturnStrengthArray", [](raisim::DepthCamera &self, const InputArray<float> &strength) {
            raisimpy::copyCapture(strength, self.getCaptureReturnStrengthArray(), "the return-strength capture");
        }, py::arg("strength"), "Write the return strength of the next ACTIVE_STEREO capture (before applyNoise()).")
        .def("getCapture3DPoints", [](raisim::DepthCamera &self) {
            return vec3_list_to_ndarray(self.getCapture3DPoints());
        }, "Copy of the 3D points (N, 3) of the next capture.")
        .def("setCapture3DPoints", [](raisim::DepthCamera &self, const NDArray &points) {
            auto &capture = self.getCapture3DPoints();
            if (points.ndim() != 2 || points.shape(0) != capture.size() || points.shape(1) != 3)
                throw std::invalid_argument("the 3D-point capture needs an array of shape (" +
                                            std::to_string(capture.size()) + ", 3)");
            raisimpy::copyPoints(points, capture);
        }, py::arg("points"), "Write the 3D points of the next capture (one per pixel).");
    raisimpy::bindCaptureDelivery(depthCamera);

    py::enum_<raisim::InertialMeasurementUnit::ImuProperties::NoiseType>(m, "ImuNoiseType",
                                                                         py::is_arithmetic())
        .value("GAUSSIAN", raisim::InertialMeasurementUnit::ImuProperties::NoiseType::GAUSSIAN)
        .value("UNIFORM", raisim::InertialMeasurementUnit::ImuProperties::NoiseType::UNIFORM)
        .value("NO_NOISE", raisim::InertialMeasurementUnit::ImuProperties::NoiseType::NO_NOISE);

    py::class_<raisim::InertialMeasurementUnit::ChannelProperties>(m, "ImuChannelProperties")
        .def(py::init<>())
        .def_rw("bias", &raisim::InertialMeasurementUnit::ChannelProperties::bias)
        .def_rw("noiseDensity", &raisim::InertialMeasurementUnit::ChannelProperties::noiseDensity)
        .def_rw("biasRandomWalk", &raisim::InertialMeasurementUnit::ChannelProperties::biasRandomWalk)
        .def_rw("cutoffFrequency", &raisim::InertialMeasurementUnit::ChannelProperties::cutoffFrequency)
        .def_rw("resolution", &raisim::InertialMeasurementUnit::ChannelProperties::resolution);

    py::class_<raisim::InertialMeasurementUnit::ImuProperties>(m, "ImuProperties")
        .def(py::init<>())
        .def_rw("name", &raisim::InertialMeasurementUnit::ImuProperties::name)
        .def_rw("full_name", &raisim::InertialMeasurementUnit::ImuProperties::full_name)
        .def_rw("maxAcc", &raisim::InertialMeasurementUnit::ImuProperties::maxAcc)
        .def_rw("maxAngVel", &raisim::InertialMeasurementUnit::ImuProperties::maxAngVel)
        .def_rw("noiseType", &raisim::InertialMeasurementUnit::ImuProperties::noiseType)
        .def_rw("mean", &raisim::InertialMeasurementUnit::ImuProperties::mean)
        .def_rw("std", &raisim::InertialMeasurementUnit::ImuProperties::std)
        .def_rw("accelerometer", &raisim::InertialMeasurementUnit::ImuProperties::accelerometer)
        .def_rw("gyroscope", &raisim::InertialMeasurementUnit::ImuProperties::gyroscope)
        .def_rw("latency", &raisim::InertialMeasurementUnit::ImuProperties::latency)
        .def_rw("seed", &raisim::InertialMeasurementUnit::ImuProperties::seed)
        .def_static("stringToNoiseType",
                    &raisim::InertialMeasurementUnit::ImuProperties::stringToNoiseType);

    py::class_<raisim::InertialMeasurementUnit, raisim::Sensor>(m, "InertialMeasurementUnit")
        .def_static("getStaticType", &raisim::InertialMeasurementUnit::getType)
        .def("setProperties", &raisim::InertialMeasurementUnit::setProperties)
        .def("reset", &raisim::InertialMeasurementUnit::reset)
        .def("resetNoise", &raisim::InertialMeasurementUnit::resetNoise)
        .def("getDroppedMeasurementCount", &raisim::InertialMeasurementUnit::getDroppedMeasurementCount)
        .def("getDeliveryTimeStamp", &raisim::InertialMeasurementUnit::getDeliveryTimeStamp)
        .def("getGroundTruthOrientation", [](const raisim::InertialMeasurementUnit &self) {
            return convert_vec_to_np(self.getGroundTruthOrientation());
        })
        .def("getAccelerometerBias", [](const raisim::InertialMeasurementUnit &self) {
            return self.getAccelerometerBias();
        })
        .def("getGyroscopeBias", [](const raisim::InertialMeasurementUnit &self) {
            return self.getGyroscopeBias();
        })
        .def("getLinearAcceleration",
             [](const raisim::InertialMeasurementUnit &self) { return self.getLinearAcceleration(); })
        .def("getAngularVelocity",
             [](const raisim::InertialMeasurementUnit &self) { return self.getAngularVelocity(); })
        .def("getOrientation", [](const raisim::InertialMeasurementUnit &self) {
            return convert_vec_to_np(self.getOrientation());
        })
        .def("setLinearAcceleration", &raisim::InertialMeasurementUnit::setLinearAcceleration)
        .def("setAngularVelocity", &raisim::InertialMeasurementUnit::setAngularVelocity)
        .def("setOrientation", [](raisim::InertialMeasurementUnit &self, const NDArray &orientation) {
            self.setOrientation(convert_np_to_vec<4>(orientation));
        })
        .def("getProperties", py::overload_cast<>(&raisim::InertialMeasurementUnit::getProperties, py::const_),
             py::rv_policy::copy);

    using LidarProperties = raisim::SpinningLidar::SpinningLidarProperties;
    py::enum_<LidarProperties::ReturnModel>(m, "SpinningLidarReturnModel", py::is_arithmetic())
        .value("IDEAL", LidarProperties::ReturnModel::IDEAL)
        .value("REFLECTANCE", LidarProperties::ReturnModel::REFLECTANCE);

    py::class_<raisim::SpinningLidar::SpinningLidarProperties>(m, "SpinningLidarProperties")
        .def(py::init<>())
        .def_rw("name", &raisim::SpinningLidar::SpinningLidarProperties::name)
        .def_rw("full_name", &raisim::SpinningLidar::SpinningLidarProperties::full_name)
        .def_rw("yawSamples", &raisim::SpinningLidar::SpinningLidarProperties::yawSamples)
        .def_rw("pitchSamples", &raisim::SpinningLidar::SpinningLidarProperties::pitchSamples)
        .def_rw("pitchMinAngle", &raisim::SpinningLidar::SpinningLidarProperties::pitchMinAngle)
        .def_rw("pitchMaxAngle", &raisim::SpinningLidar::SpinningLidarProperties::pitchMaxAngle)
        .def_rw("rangeMin", &raisim::SpinningLidar::SpinningLidarProperties::rangeMin)
        .def_rw("rangeMax", &raisim::SpinningLidar::SpinningLidarProperties::rangeMax)
        .def_rw("spinningRate", &raisim::SpinningLidar::SpinningLidarProperties::spinningRate)
        .def_rw("spinDirection", &raisim::SpinningLidar::SpinningLidarProperties::spinDirection)
        .def_rw("rangeBias", &raisim::SpinningLidar::SpinningLidarProperties::rangeBias)
        .def_rw("rangeNoiseStd", &raisim::SpinningLidar::SpinningLidarProperties::rangeNoiseStd)
        .def_rw("angularNoiseStd", &raisim::SpinningLidar::SpinningLidarProperties::angularNoiseStd)
        .def_rw("resolution", &raisim::SpinningLidar::SpinningLidarProperties::resolution)
        .def_rw("dropoutProbability", &raisim::SpinningLidar::SpinningLidarProperties::dropoutProbability)
        .def_rw("seed", &raisim::SpinningLidar::SpinningLidarProperties::seed)
        .def_rw("latency", &LidarProperties::latency)
        .def_rw("latencyJitter", &LidarProperties::latencyJitter)
        .def_rw("returnModel", &LidarProperties::returnModel)
        .def_rw("detection", &LidarProperties::detection)
        .def_static("stringToReturnModel", [](const std::string &name) {
            return raisingFatal([&] { return LidarProperties::stringToReturnModel(name); });
        }, py::arg("name"), "Return model of \"ideal\" or \"reflectance\" (RuntimeError otherwise).");

    py::class_<raisim::SpinningLidar, raisim::Sensor> lidar(m, "SpinningLidar");
    py::class_<raisim::SpinningLidar::Sweep>(lidar, "Sweep", "Yaw columns swept by one update.")
        .def(py::init<>())
        .def_rw("first", &raisim::SpinningLidar::Sweep::first)
        .def_rw("count", &raisim::SpinningLidar::Sweep::count)
        .def_rw("direction", &raisim::SpinningLidar::Sweep::direction);
    lidar.def_static("getStaticType", &raisim::SpinningLidar::getType)
        .def("applyNoise", &raisim::SpinningLidar::applyNoise)
        .def("resetNoise", &raisim::SpinningLidar::resetNoise)
        .def("getProperties", &raisim::SpinningLidar::getProperties, py::rv_policy::copy)
        .def("setProperties", &raisim::SpinningLidar::setProperties)
        .def("getScan", [](const raisim::SpinningLidar &self) {
            return vec3_list_to_ndarray(self.getScan());
        })
        .def("setScan", [](raisim::SpinningLidar &self, const NDArray &scan) {
            self.setScan(ndarray_to_vec3_list(scan));
        })
        .def("update", &raisim::SpinningLidar::update, py::arg("world"),
             "Advance the head and cast the swept rays (what the RAISIM measurement source does).")
        .def("getTimeStamp", &raisim::SpinningLidar::getTimeStamp)
        .def("setTimeStamp", &raisim::SpinningLidar::setTimeStamp)
        .def("getCurrentYaw", &raisim::SpinningLidar::getCurrentYaw)
        .def("getReflectivity", [](const raisim::SpinningLidar &self) {
            const auto &bytes = self.getReflectivity();
            return ownedArray(bytes, {bytes.size()});
        }, "Reflectivity byte (uint8) of every point of getScan() for the REFLECTANCE model; empty for IDEAL.")
        .def("setCaptureScan", [](raisim::SpinningLidar &self, const NDArray &scan) {
            auto &capture = self.getCaptureScan();
            raisimpy::copyPoints(scan, capture);
        }, py::arg("scan"),
           "Start a capture with these points (N, 3) in the sensor frame; then applyReturnModel() "
           "(REFLECTANCE), applyNoise() and commitCapture().")
        .def("advanceSweep", [](raisim::SpinningLidar &self, double worldTime) {
            return raisingFatal([&] { return self.advanceSweep(worldTime); });
        }, py::arg("worldTime"), "Advance the head to worldTime; returns the yaw columns swept.")
        .def("applyReturnModel", [](raisim::SpinningLidar &self,
                                    const std::vector<raisim::SensorSurfaceSample> &surfaces) {
            for (const auto &surface : surfaces)
                if (surface.material == nullptr)
                    throw std::invalid_argument("every SensorSurfaceSample needs a material");
            raisingFatal([&] { self.applyReturnModel(surfaces); });
        }, py::arg("surfaces"),
           "REFLECTANCE return stage on the capture scan: one SensorSurfaceSample per point.")
        .def("applyReturnModel", [](raisim::SpinningLidar &self, const InputArray<double> &cosIncidence,
                                    const std::vector<raisim::SensorMaterialProperties> &materials) {
            if (materials.size() != cosIncidence.size())
                throw std::invalid_argument("applyReturnModel needs one material per cosine");
            std::vector<raisim::SensorSurfaceSample> surfaces(materials.size());
            for (size_t i = 0; i < surfaces.size(); ++i)
                surfaces[i] = raisim::SensorSurfaceSample{cosIncidence.data()[i], &materials[i]};
            raisingFatal([&] { self.applyReturnModel(surfaces); });
        }, py::arg("cosIncidence"), py::arg("materials"),
           "REFLECTANCE return stage from per-point |cos(incidence)| and sensor materials.");
    raisimpy::bindCaptureDelivery(lidar);
#if RAISIMPY_HAS_WRENCH_SENSORS
    init_wrench_sensors(m);
#endif
#if RAISIMPY_HAS_SEGMENTATION
    init_segmentation(m);
#endif
    init_ground_truth(m);
#if RAISIMPY_HAS_EXTRA_SENSORS
    init_extra_sensors(m);
#endif
}

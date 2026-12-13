// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
// Magnetometer, barometer, GNSS receiver, thermal camera and event camera.
#include "nanobind_helpers.hpp"
#if RAISIMPY_HAS_EXTRA_SENSORS
#include <string>
#include <vector>

#include <nanobind/stl/vector.h>

#include "converter.hpp"
#include "raisim/World.hpp"
#include "raisim/sensors/EventSensor.hpp"
#include "raisim/sensors/NavigationSensors.hpp"
#include "raisim/sensors/ThermalSensor.hpp"
#include "sensor_bindings.hpp"

namespace py = nanobind;

namespace {

using raisimpy::raisingFatal;
using FloatImage = raisimpy::OwnedArray<float>;
using FloatInput = raisimpy::InputArray<float>;
using IdInput = raisimpy::InputArray<int32_t>;

template <class Properties>
void bindCameraGeometry(py::class_<Properties>& cls) {
  cls.def_rw("name", &Properties::name)
      .def_rw("full_name", &Properties::full_name)
      .def_rw("width", &Properties::width)
      .def_rw("height", &Properties::height)
      .def_rw("xOffset", &Properties::xOffset)
      .def_rw("yOffset", &Properties::yOffset)
      .def_rw("clipNear", &Properties::clipNear)
      .def_rw("clipFar", &Properties::clipFar)
      .def_rw("hFOV", &Properties::hFOV)
      .def_rw("lens", &Properties::lens);
}

template <class Sensor>
void bindNavigationProperties(py::class_<Sensor, raisim::NavigationSensor>& cls) {
  cls.def_static("getStaticType", &Sensor::getType)
      .def("getProperties", &Sensor::getProperties, py::rv_policy::copy)
      .def("setProperties", &Sensor::setProperties, py::arg("properties"),
           "Validate and replace the model, then reset; ValueError if invalid.");
}

}  // namespace

void init_extra_sensors(py::module_& m) {
  py::class_<raisim::GeodeticPosition>(m, "GeodeticPosition")
      .def(py::init<>())
      .def("__init__", [](raisim::GeodeticPosition* self, double latitude, double longitude, double altitude) {
        new (self) raisim::GeodeticPosition{latitude, longitude, altitude};
      }, py::arg("latitude"), py::arg("longitude"), py::arg("altitude") = 0.)
      .def_rw("latitude", &raisim::GeodeticPosition::latitude, "Degrees, positive north.")
      .def_rw("longitude", &raisim::GeodeticPosition::longitude, "Degrees, positive east.")
      .def_rw("altitude", &raisim::GeodeticPosition::altitude, "Meters above the WGS84 ellipsoid.");

  py::class_<raisim::GeodeticReference>(m, "GeodeticReference")
      .def(py::init<>())
      .def("__init__", [](raisim::GeodeticReference* self, double latitude, double longitude, double altitude,
                          double heading) {
        new (self) raisim::GeodeticReference{latitude, longitude, altitude, heading};
      }, py::arg("latitude"), py::arg("longitude"), py::arg("altitude") = 0., py::arg("heading") = 0.)
      .def_rw("latitude", &raisim::GeodeticReference::latitude)
      .def_rw("longitude", &raisim::GeodeticReference::longitude)
      .def_rw("altitude", &raisim::GeodeticReference::altitude)
      .def_rw("heading", &raisim::GeodeticReference::heading,
              "Angle from east to the world x axis, counterclockwise about up [rad].");

  auto geodesy = m.def_submodule("geodesy", "WGS84 conversions between the world frame and the Earth.");
  geodesy.def("worldToEnu", [](const raisim::GeodeticReference& reference, const NDArray& vector) {
        return convert_vec_to_np(raisim::geodesy::worldToEnu(reference, convert_np_to_vec<3>(vector)));
      }, py::arg("reference"), py::arg("vector"))
      .def("worldToGeodetic", [](const raisim::GeodeticReference& reference, const NDArray& position) {
        return raisim::geodesy::worldToGeodetic(reference, convert_np_to_vec<3>(position));
      }, py::arg("reference"), py::arg("position"))
      .def("geodeticToWorld", [](const raisim::GeodeticReference& reference, const raisim::GeodeticPosition& p) {
        return convert_vec_to_np(raisim::geodesy::geodeticToWorld(reference, p));
      }, py::arg("reference"), py::arg("position"));

  auto atmosphere = m.def_submodule("atmosphere", "International Standard Atmosphere.");
  atmosphere.def("standardPressure", &raisim::atmosphere::standardPressure, py::arg("altitude"),
                 "Static pressure [Pa] at a geopotential altitude [m].")
      .def("standardAltitude", &raisim::atmosphere::standardAltitude, py::arg("pressure"),
           "Geopotential altitude [m] of a static pressure [Pa].")
      .def("geopotentialAltitude", &raisim::atmosphere::geopotentialAltitude,
           py::arg("geometricAltitude"), "Geopotential altitude [m] of a geometric height [m].")
      .def("geometricAltitude", &raisim::atmosphere::geometricAltitude,
           py::arg("geopotentialAltitude"), "Geometric height [m] of a geopotential altitude [m].");

  py::class_<raisim::SensorChannelNoise>(m, "SensorChannelNoise")
      .def(py::init<>())
      .def_rw("biasStd", &raisim::SensorChannelNoise::biasStd)
      .def_rw("noiseStd", &raisim::SensorChannelNoise::noiseStd)
      .def_rw("driftStd", &raisim::SensorChannelNoise::driftStd)
      .def_rw("driftCorrelationTime", &raisim::SensorChannelNoise::driftCorrelationTime)
      .def_rw("resolution", &raisim::SensorChannelNoise::resolution)
      .def("isValid", &raisim::SensorChannelNoise::isValid);

  py::class_<raisim::NavigationSensor, raisim::Sensor>(m, "NavigationSensor")
      .def("getDeliveryTimeStamp", &raisim::NavigationSensor::getDeliveryTimeStamp)
      .def("getDroppedMeasurementCount", &raisim::NavigationSensor::getDroppedMeasurementCount)
      .def("resetNoise", &raisim::NavigationSensor::resetNoise)
      .def("reset", &raisim::NavigationSensor::reset)
      .def("update", &raisim::NavigationSensor::update, py::arg("world"));

  using MagnetometerProperties = raisim::Magnetometer::MagnetometerProperties;
  py::class_<MagnetometerProperties>(m, "MagnetometerProperties")
      .def(py::init<>())
      .def_rw("name", &MagnetometerProperties::name)
      .def_rw("full_name", &MagnetometerProperties::full_name)
      .def_rw("bias", &MagnetometerProperties::bias, "Hard-iron offset in the sensor frame [T].")
      .def_rw("softIron", &MagnetometerProperties::softIron)
      .def_rw("noise", &MagnetometerProperties::noise)
      .def_rw("range", &MagnetometerProperties::range)
      .def_rw("latency", &MagnetometerProperties::latency)
      .def_rw("seed", &MagnetometerProperties::seed);
  py::class_<raisim::Magnetometer, raisim::NavigationSensor> magnetometer(m, "Magnetometer");
  bindNavigationProperties(magnetometer);
  magnetometer.def("getMagneticField", [](const raisim::Magnetometer& self) { return self.getMagneticField(); },
                   "Delivered field in the sensor frame [T].")
      .def("setMagneticField", &raisim::Magnetometer::setMagneticField, py::arg("field"));

  using BarometerProperties = raisim::Barometer::BarometerProperties;
  py::class_<BarometerProperties>(m, "BarometerProperties")
      .def(py::init<>())
      .def_rw("name", &BarometerProperties::name)
      .def_rw("full_name", &BarometerProperties::full_name)
      .def_rw("bias", &BarometerProperties::bias)
      .def_rw("noise", &BarometerProperties::noise)
      .def_rw("latency", &BarometerProperties::latency)
      .def_rw("seed", &BarometerProperties::seed);
  py::class_<raisim::Barometer, raisim::NavigationSensor> barometer(m, "Barometer");
  bindNavigationProperties(barometer);
  barometer.def("getPressure", &raisim::Barometer::getPressure)
      .def("getPressureAltitude", &raisim::Barometer::getPressureAltitude)
      .def("setPressure", &raisim::Barometer::setPressure, py::arg("pressure"));

  using GnssProperties = raisim::GnssReceiver::GnssProperties;
  py::class_<GnssProperties>(m, "GnssProperties")
      .def(py::init<>())
      .def_rw("name", &GnssProperties::name)
      .def_rw("full_name", &GnssProperties::full_name)
      .def_rw("horizontalPosition", &GnssProperties::horizontalPosition)
      .def_rw("verticalPosition", &GnssProperties::verticalPosition)
      .def_rw("horizontalVelocity", &GnssProperties::horizontalVelocity)
      .def_rw("verticalVelocity", &GnssProperties::verticalVelocity)
      .def_rw("latency", &GnssProperties::latency)
      .def_rw("seed", &GnssProperties::seed);
  py::class_<raisim::GnssReceiver, raisim::NavigationSensor> gnss(m, "GnssReceiver");
  bindNavigationProperties(gnss);
  gnss.def("getGeodeticPosition", &raisim::GnssReceiver::getGeodeticPosition, py::rv_policy::copy)
      .def("getEnuVelocity", [](const raisim::GnssReceiver& self) { return self.getEnuVelocity(); })
      .def("setGeodeticPosition", &raisim::GnssReceiver::setGeodeticPosition, py::arg("position"))
      .def("setEnuVelocity", &raisim::GnssReceiver::setEnuVelocity, py::arg("velocity"));

  py::class_<raisim::ThermalEnvironment>(m, "ThermalEnvironment")
      .def(py::init<>())
      .def("__init__", [](raisim::ThermalEnvironment* self, double ambient, double sky) {
        new (self) raisim::ThermalEnvironment{ambient, sky};
      }, py::arg("ambientTemperature"), py::arg("skyTemperature"))
      .def_rw("ambientTemperature", &raisim::ThermalEnvironment::ambientTemperature)
      .def_rw("skyTemperature", &raisim::ThermalEnvironment::skyTemperature);

  py::class_<raisim::ThermalScene>(m, "ThermalScene")
      .def(py::init<>())
      .def_rw("environment", &raisim::ThermalScene::environment)
      .def("capture", &raisim::ThermalScene::capture, py::arg("world"))
      .def("lookup", &raisim::ThermalScene::lookup, py::arg("object"), py::arg("body"));

  using ThermalProperties = raisim::ThermalCamera::ThermalCameraProperties;
  py::class_<ThermalProperties> thermalProperties(m, "ThermalCameraProperties");
  thermalProperties.def(py::init<>());
  bindCameraGeometry(thermalProperties);
  thermalProperties.def_rw("noiseStd", &ThermalProperties::noiseStd)
      .def_rw("resolution", &ThermalProperties::resolution)
      .def_rw("minTemperature", &ThermalProperties::minTemperature)
      .def_rw("maxTemperature", &ThermalProperties::maxTemperature)
      .def_rw("latency", &ThermalProperties::latency)
      .def_rw("latencyJitter", &ThermalProperties::latencyJitter)
      .def_rw("seed", &ThermalProperties::seed);
  py::class_<raisim::ThermalCamera, raisim::Sensor> thermal(m, "ThermalCamera");
  thermal.def_static("getStaticType", &raisim::ThermalCamera::getType)
      .def("getProperties", &raisim::ThermalCamera::getProperties, py::rv_policy::copy)
      .def("setProperties", [](raisim::ThermalCamera& self, const ThermalProperties& properties) {
        raisingFatal([&] { self.setProperties(properties); });
      }, py::arg("properties"))
      .def("getTemperatureImage", [](const raisim::ThermalCamera& self) {
        const auto& p = self.getProperties();
        return raisimpy::ownedArray(self.getTemperatureImage(),
                                    raisimpy::imageShape(self.getTemperatureImage().size(), p.width, p.height));
      }, "Delivered apparent temperatures as a (height, width) float32 array [K].")
      .def("setCaptureTemperatureImage", [](raisim::ThermalCamera& self, const FloatInput& image) {
        raisimpy::copyCapture(image, self.getCaptureTemperatureImage(), "temperature image");
      }, py::arg("image"))
      .def("captureFromSegmentation", [](raisim::ThermalCamera& self, const raisim::ThermalScene& scene,
                                         const IdInput& objects, const IdInput& bodies) {
        const size_t pixels = self.getTemperatureImage().size();
        if (objects.size() != pixels || bodies.size() != pixels)
          throw std::invalid_argument("the object and body images need one value per pixel");
        self.captureFromSegmentation(scene, objects.data(), bodies.data());
      }, py::arg("scene"), py::arg("objects"), py::arg("bodies"),
      "Write the next capture from object and body images; then call commitCapture(time).")
      .def("update", &raisim::ThermalCamera::update, py::arg("world"))
      .def("resetNoise", &raisim::ThermalCamera::resetNoise)
      .def_static("apparentTemperature", &raisim::ThermalCamera::apparentTemperature, py::arg("temperature"),
                  py::arg("emissivity"), py::arg("surroundings"))
      .def_static("colorize", [](const FloatInput& image, double minTemperature, double maxTemperature) {
        std::vector<float> values(image.data(), image.data() + image.size());
        std::vector<unsigned char> rgba;
        raisim::ThermalCamera::colorize(values, rgba, minTemperature, maxTemperature);
        std::vector<size_t> shape(image.shape_ptr(), image.shape_ptr() + image.ndim());
        shape.push_back(4);
        return raisimpy::ownedArray(rgba, shape);
      }, py::arg("image"), py::arg("minTemperature"), py::arg("maxTemperature"),
      "Iron-palette RGBA uint8 image of a temperature image (shape + (4,)).");
  raisimpy::bindCaptureDelivery(thermal);

  using EventProperties = raisim::EventCamera::EventCameraProperties;
  py::class_<EventProperties> eventProperties(m, "EventCameraProperties");
  eventProperties.def(py::init<>());
  bindCameraGeometry(eventProperties);
  eventProperties.def_rw("positiveThreshold", &EventProperties::positiveThreshold)
      .def_rw("negativeThreshold", &EventProperties::negativeThreshold)
      .def_rw("thresholdStd", &EventProperties::thresholdStd)
      .def_rw("refractoryPeriod", &EventProperties::refractoryPeriod)
      .def_rw("backgroundActivityRate", &EventProperties::backgroundActivityRate)
      .def_rw("logEpsilon", &EventProperties::logEpsilon)
      .def_rw("seed", &EventProperties::seed);
  py::class_<raisim::EventCamera, raisim::Sensor>(m, "EventCamera")
      .def_static("getStaticType", &raisim::EventCamera::getType)
      .def("getProperties", &raisim::EventCamera::getProperties, py::rv_policy::copy)
      .def("setProperties", [](raisim::EventCamera& self, const EventProperties& properties) {
        raisingFatal([&] { self.setProperties(properties); });
      }, py::arg("properties"))
      .def("addFrame", [](raisim::EventCamera& self, const FloatInput& luminance, double time) {
        raisingFatal([&] { self.addFrame(luminance.data(), luminance.size(), time); });
      }, py::arg("luminance"), py::arg("time"),
      "Turn a (height, width) linear luminance frame into the events since the previous frame.")
      .def("getEvents", [](const raisim::EventCamera& self) {
        const auto& events = self.getEvents();
        const size_t n = events.size();
        std::vector<double> t(n);
        std::vector<uint16_t> x(n), y(n);
        std::vector<int8_t> p(n);
        for (size_t i = 0; i < n; ++i) {
          t[i] = events[i].time;
          x[i] = events[i].x;
          y[i] = events[i].y;
          p[i] = events[i].polarity;
        }
        py::dict out;
        out["t"] = raisimpy::ownedArray(t, {n});
        out["x"] = raisimpy::ownedArray(x, {n});
        out["y"] = raisimpy::ownedArray(y, {n});
        out["p"] = raisimpy::ownedArray(p, {n});
        return out;
      }, "Events of the last frame as a dict of arrays t (float64 s), x, y (uint16) and p (int8 +-1).")
      .def("resetHistory", &raisim::EventCamera::resetHistory)
      .def("hasHistory", &raisim::EventCamera::hasHistory)
      .def("resetNoise", &raisim::EventCamera::resetNoise);
}

void init_extra_sensor_world(py::class_<raisim::World>& world) {
  world.def("setGeodeticReference", &raisim::World::setGeodeticReference, py::arg("reference"))
      .def("getGeodeticReference", &raisim::World::getGeodeticReference, py::rv_policy::copy)
      .def("setMagneticField", [](raisim::World& self, const NDArray& field) {
        self.setMagneticField(convert_np_to_vec<3>(field));
      }, py::arg("field"), "Uniform magnetic field in the world frame [T].")
      .def("getMagneticField", [](const raisim::World& self) { return convert_vec_to_np(self.getMagneticField()); })
      .def("setThermalEnvironment", [](raisim::World& self, const raisim::ThermalEnvironment& environment) {
        raisingFatal([&] { self.setThermalEnvironment(environment); });
      }, py::arg("environment"))
      .def("getThermalEnvironment", &raisim::World::getThermalEnvironment, py::rv_policy::copy);
}
#endif

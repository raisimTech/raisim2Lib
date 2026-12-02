// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
#ifndef RAISIMPY_SENSOR_BINDINGS_HPP
#define RAISIMPY_SENSOR_BINDINGS_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "nanobind_helpers.hpp"
#include "raisim/math.hpp"
#include "raisim/raisim_message_logger.hpp"

namespace raisimpy {

/**
 * Run f with a RaiSim fatal error raised as a Python RuntimeError instead of ending the process.
 * Only for calls that validate their arguments before they change any state.
 */
template <class F>
decltype(auto) raisingFatal(F&& f) {
  raisim::ScopedRaiSimFatalCallback fatal([] {
    throw std::runtime_error("RaiSim rejected the call; see the RaiSim error above.");
  });
  return f();
}

/// NumPy array that owns a copy of sensor data.
template <class T>
using OwnedArray = nb::ndarray<nb::numpy, T, nb::c_contig>;

/// Contiguous CPU input array of sensor data (NumPy converts other layouts and dtypes).
template <class T>
using InputArray = nb::ndarray<const T, nb::c_contig, nb::device::cpu>;

/// Copy count values into a new NumPy array of the given shape.
template <class T>
OwnedArray<T> ownedArray(const T* values, size_t count, const std::vector<size_t>& shape) {
  auto* data = new T[count];
  std::copy(values, values + count, data);
  nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
  return OwnedArray<T>(data, shape.size(), shape.data(), owner);
}

/// Copy a vector into a new NumPy array of the given shape.
template <class T, class Allocator>
OwnedArray<T> ownedArray(const std::vector<T, Allocator>& values, const std::vector<size_t>& shape) {
  return ownedArray(values.data(), values.size(), shape);
}

/// Copy an input array into a capture buffer that holds the same number of values.
template <class T, class Allocator>
void copyCapture(const InputArray<T>& input, std::vector<T, Allocator>& capture, const char* what) {
  if (input.size() != capture.size())
    throw std::invalid_argument(std::string(what) + " needs " + std::to_string(capture.size()) +
                                " values, got " + std::to_string(input.size()));
  std::copy(input.data(), input.data() + input.size(), capture.begin());
}

/**
 * Shape of an image of size values: (height, width) or (height, width, channels) when the size
 * matches the properties, else (size,) (properties changed without reallocating the images).
 */
inline std::vector<size_t> imageShape(size_t size, int width, int height, size_t channels = 1) {
  const size_t w = width > 0 ? size_t(width) : 0, h = height > 0 ? size_t(height) : 0;
  if (w * h * channels != size) return {size};
  if (channels == 1) return {h, w};
  return {h, w, channels};
}

/// Bind commitCapture(), getDeliveryTimeStamp(), getDroppedCaptureCount() and
/// getPendingCaptureCount() of a camera or lidar with a capture latency.
template <class Sensor, class... Bases>
void bindCaptureDelivery(nb::class_<Sensor, Bases...>& cls) {
  cls.def("commitCapture",
          [](Sensor& self, double acquisitionTime) {
            if (self.capturesDelayed() && !std::isfinite(acquisitionTime))
              throw std::invalid_argument("a delayed capture needs a finite acquisition time");
            raisingFatal([&] { self.commitCapture(acquisitionTime); });
          },
          nb::arg("acquisitionTime"),
          "Commit the capture written with the setCapture...() methods as acquired at this world "
          "time; with a latency it is delivered later (in World.integrate()).")
      .def("getDeliveryTimeStamp", &Sensor::getDeliveryTimeStamp,
           "World time at which the delivered capture was delivered; negative before the first.")
      .def("getDroppedCaptureCount", &Sensor::getDroppedCaptureCount,
           "Captures dropped because the latency queue was full.")
      .def("getPendingCaptureCount", &Sensor::getPendingCaptureCount,
           "Captures waiting for delivery.");
}

/// Points as an (N, 3) float64 array.
template <class Allocator>
NDArray pointArray(const std::vector<raisim::Vec<3>, Allocator>& points) {
  NDArray array = make_ndarray_2d(points.size(), 3);
  for (size_t i = 0; i < points.size(); ++i)
    for (size_t j = 0; j < 3; ++j) *ndarray_mutable_data(array, i, j) = points[i][j];
  return array;
}

/// Copy an (N, 3) array into points.
template <class Allocator>
void copyPoints(const NDArray& array, std::vector<raisim::Vec<3>, Allocator>& points) {
  if (array.ndim() != 2 || array.shape(1) != 3)
    throw std::invalid_argument("expected an array of shape (N, 3)");
  points.resize(array.shape(0));
  for (size_t i = 0; i < points.size(); ++i)
    for (size_t j = 0; j < 3; ++j) points[i][j] = *ndarray_data(array, i, j);
}

}  // namespace raisimpy

#endif  // RAISIMPY_SENSOR_BINDINGS_HPP

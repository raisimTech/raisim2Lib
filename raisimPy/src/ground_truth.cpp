// Copyright (c) 2026 Raion Robotics Inc. All rights reserved.
#include "nanobind_helpers.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "raisim/World.hpp"
#include "raisim/sensors/BoundingBoxes.hpp"
#include "raisim/sensors/GroundTruthIo.hpp"
#include "raisim/sensors/NormalSensor.hpp"
#include "raisim/sensors/OpticalFlowSensor.hpp"
#include "raisim/sensors/SegmentationSensor.hpp"

#include "sensor_bindings.hpp"

namespace py = nanobind;

namespace {

using raisim::BoundingBox2D;
using raisim::CocoCategory;
using raisim::CocoImage;
using raisim::CocoRle;
using raisim::NormalCamera;
using raisim::OpticalFlowCamera;
using raisim::SegmentationCamera;
using raisimpy::InputArray;
using raisimpy::OwnedArray;
using raisimpy::imageShape;
using raisimpy::ownedArray;
using raisimpy::raisingFatal;

struct ImageSize {
  int width = 0;
  int height = 0;
};

template <class T>
ImageSize imageSize(const InputArray<T>& image, size_t channels, const char* what) {
  const bool layered = channels > 1;
  if (image.ndim() != (layered ? 3u : 2u) || (layered && image.shape(2) != channels))
    throw std::invalid_argument(std::string(what) + " must have the shape (height, width" +
                                (layered ? ", " + std::to_string(channels) : std::string()) + ")");
  return {static_cast<int>(image.shape(1)), static_cast<int>(image.shape(0))};
}

template <class T>
std::vector<T> values(const InputArray<T>& image) {
  return std::vector<T>(image.data(), image.data() + image.size());
}

void bindNormalCamera(py::module_& m) {
  using Properties = NormalCamera::NormalCameraProperties;
  py::enum_<NormalCamera::Frame>(m, "NormalCameraFrame", py::is_arithmetic())
      .value("WORLD", NormalCamera::Frame::WORLD)
      .value("CAMERA", NormalCamera::Frame::CAMERA);

  py::class_<Properties>(m, "NormalCameraProperties")
      .def(py::init<>())
      .def_rw("name", &Properties::name)
      .def_rw("full_name", &Properties::full_name)
      .def_rw("width", &Properties::width)
      .def_rw("height", &Properties::height)
      .def_rw("xOffset", &Properties::xOffset)
      .def_rw("yOffset", &Properties::yOffset)
      .def_rw("clipNear", &Properties::clipNear)
      .def_rw("clipFar", &Properties::clipFar)
      .def_rw("hFOV", &Properties::hFOV)
      .def_rw("lens", &Properties::lens)
      .def_rw("shutter", &Properties::shutter)
      .def_rw("latency", &Properties::latency)
      .def_rw("latencyJitter", &Properties::latencyJitter)
      .def_rw("frame", &Properties::frame)
      .def_static("stringToFrame",
                  [](const std::string& name) {
                    return raisingFatal([&] { return Properties::stringToFrame(name); });
                  },
                  py::arg("name"), "Frame of \"world\" or \"camera\" (RuntimeError otherwise).");

  py::class_<NormalCamera, raisim::Sensor> camera(
      m, "NormalCamera", "Unit surface normal seen in each pixel (ground truth).");
  camera.def_static("getStaticType", &NormalCamera::getType)
      .def("getProperties", &NormalCamera::getProperties, py::rv_policy::copy)
      .def("setProperties",
           [](NormalCamera& self, const Properties& properties) {
             raisingFatal([&] { self.setProperties(properties); });
           },
           py::arg("properties"), "Replace the properties (RuntimeError for invalid ones).")
      .def("getNormalArray",
           [](const NormalCamera& self) {
             const auto& p = self.getProperties();
             const auto& normals = self.getNormalArray();
             return ownedArray(normals, imageShape(normals.size(), p.width, p.height, 3));
           },
           "Copy of the delivered normals, float32 (height, width, 3); (0, 0, 0) where nothing "
           "was hit.")
      .def("setNormalArray",
           [](NormalCamera& self, const InputArray<float>& normals) {
             raisimpy::copyCapture(normals, self.getNormalArray(), "the normal image");
           },
           py::arg("normals"), "Replace the delivered normals directly, without latency.")
      .def("getCaptureNormalArray",
           [](NormalCamera& self) {
             const auto& p = self.getProperties();
             const auto& normals = self.getCaptureNormalArray();
             return ownedArray(normals, imageShape(normals.size(), p.width, p.height, 3));
           },
           "Copy of the normals of the next capture (the delivered image without latency).")
      .def("setCaptureNormalArray",
           [](NormalCamera& self, const InputArray<float>& normals) {
             raisimpy::copyCapture(normals, self.getCaptureNormalArray(), "the normal capture");
           },
           py::arg("normals"), "Write the normals of the next capture; then commitCapture().")
      .def("resetNoise", &NormalCamera::resetNoise, "Restart the latency-jitter stream.")
      .def("update", &NormalCamera::update, py::arg("world"),
           "Ray-cast the image against the collision geometry (RAISIM source).")
      .def("getRayDirections",
           [](const NormalCamera& self) { return raisimpy::pointArray(self.getRayDirections()); },
           "Ray direction of every pixel in the sensor frame (N, 3).");
  raisimpy::bindCaptureDelivery(camera);
}

void bindOpticalFlowCamera(py::module_& m) {
  using Properties = OpticalFlowCamera::OpticalFlowCameraProperties;
  py::class_<Properties>(m, "OpticalFlowCameraProperties")
      .def(py::init<>())
      .def_rw("name", &Properties::name)
      .def_rw("full_name", &Properties::full_name)
      .def_rw("width", &Properties::width)
      .def_rw("height", &Properties::height)
      .def_rw("xOffset", &Properties::xOffset)
      .def_rw("yOffset", &Properties::yOffset)
      .def_rw("clipNear", &Properties::clipNear)
      .def_rw("clipFar", &Properties::clipFar)
      .def_rw("hFOV", &Properties::hFOV)
      .def_rw("lens", &Properties::lens)
      .def_rw("shutter", &Properties::shutter)
      .def_rw("latency", &Properties::latency)
      .def_rw("latencyJitter", &Properties::latencyJitter);

  py::class_<OpticalFlowCamera, raisim::Sensor> camera(
      m, "OpticalFlowCamera",
      "Backward optical flow between two captures of this camera (ground truth).");
  camera.def_static("getStaticType", &OpticalFlowCamera::getType)
      .def("getProperties", &OpticalFlowCamera::getProperties, py::rv_policy::copy)
      .def("setProperties",
           [](OpticalFlowCamera& self, const Properties& properties) {
             raisingFatal([&] { self.setProperties(properties); });
           },
           py::arg("properties"), "Replace the properties (RuntimeError for invalid ones).")
      .def("getFlowArray",
           [](const OpticalFlowCamera& self) {
             const auto& p = self.getProperties();
             const auto& flow = self.getFlowArray();
             return ownedArray(flow, imageShape(flow.size(), p.width, p.height, 2));
           },
           "Copy of the delivered flow, float32 (height, width, 2): previous pixel minus pixel.")
      .def("getMaskArray",
           [](const OpticalFlowCamera& self) {
             const auto& p = self.getProperties();
             const auto& mask = self.getMaskArray();
             return ownedArray(mask, imageShape(mask.size(), p.width, p.height));
           },
           "Copy of the delivered mask bits, uint8 (height, width): HIT, HAS_HISTORY, IN_FRAME, "
           "VISIBLE.")
      .def("setFlowArray",
           [](OpticalFlowCamera& self, const InputArray<float>& flow) {
             raisimpy::copyCapture(flow, self.getFlowArray(), "the flow image");
           },
           py::arg("flow"), "Replace the delivered flow directly, without latency.")
      .def("setMaskArray",
           [](OpticalFlowCamera& self, const InputArray<uint8_t>& mask) {
             raisimpy::copyCapture(mask, self.getMaskArray(), "the mask image");
           },
           py::arg("mask"), "Replace the delivered mask directly, without latency.")
      .def("getCaptureFlowArray",
           [](OpticalFlowCamera& self) {
             const auto& p = self.getProperties();
             const auto& flow = self.getCaptureFlowArray();
             return ownedArray(flow, imageShape(flow.size(), p.width, p.height, 2));
           },
           "Copy of the flow of the next capture (the delivered image without latency).")
      .def("getCaptureMaskArray",
           [](OpticalFlowCamera& self) {
             const auto& p = self.getProperties();
             const auto& mask = self.getCaptureMaskArray();
             return ownedArray(mask, imageShape(mask.size(), p.width, p.height));
           },
           "Copy of the mask of the next capture.")
      .def("setCaptureFlowArray",
           [](OpticalFlowCamera& self, const InputArray<float>& flow) {
             raisimpy::copyCapture(flow, self.getCaptureFlowArray(), "the flow capture");
           },
           py::arg("flow"), "Write the flow of the next capture; then commitCapture().")
      .def("setCaptureMaskArray",
           [](OpticalFlowCamera& self, const InputArray<uint8_t>& mask) {
             raisimpy::copyCapture(mask, self.getCaptureMaskArray(), "the mask capture");
           },
           py::arg("mask"), "Write the mask of the next capture; then commitCapture().")
      .def("resetNoise", &OpticalFlowCamera::resetNoise, "Restart the latency-jitter stream.")
      .def("resetHistory", &OpticalFlowCamera::resetHistory,
           "Forget the previous capture; the next one has no history.")
      .def("hasHistory", &OpticalFlowCamera::hasHistory)
      .def("update", &OpticalFlowCamera::update, py::arg("world"),
           "Ray-cast the flow against the collision geometry (RAISIM source).")
      .def("getRayDirections",
           [](const OpticalFlowCamera& self) {
             return raisimpy::pointArray(self.getRayDirections());
           },
           "Ray direction of every pixel in the sensor frame (N, 3).");
  raisimpy::bindCaptureDelivery(camera);
  camera.attr("HIT") = OpticalFlowCamera::kHit;
  camera.attr("HAS_HISTORY") = OpticalFlowCamera::kHasHistory;
  camera.attr("IN_FRAME") = OpticalFlowCamera::kInFrame;
  camera.attr("VISIBLE") = OpticalFlowCamera::kVisible;
}

void bindBoundingBoxes(py::module_& m) {
  py::class_<BoundingBox2D>(m, "BoundingBox2D",
                            "2D box of one instance (object, body) in a camera image.")
      .def(py::init<>())
      .def_rw("objectId", &BoundingBox2D::objectId)
      .def_rw("bodyId", &BoundingBox2D::bodyId)
      .def_rw("label", &BoundingBox2D::label)
      .def_rw("xMin", &BoundingBox2D::xMin)
      .def_rw("yMin", &BoundingBox2D::yMin)
      .def_rw("xMax", &BoundingBox2D::xMax)
      .def_rw("yMax", &BoundingBox2D::yMax)
      .def_rw("visiblePixels", &BoundingBox2D::visiblePixels)
      .def_rw("looseXMin", &BoundingBox2D::looseXMin)
      .def_rw("looseYMin", &BoundingBox2D::looseYMin)
      .def_rw("looseXMax", &BoundingBox2D::looseXMax)
      .def_rw("looseYMax", &BoundingBox2D::looseYMax)
      .def_rw("truncation", &BoundingBox2D::truncation)
      .def_rw("occlusionRatio", &BoundingBox2D::occlusionRatio);

  m.def("computeBoundingBoxes2D",
        [](const InputArray<int32_t>& objectImage, const InputArray<int32_t>& bodyImage,
           std::optional<InputArray<int32_t>> labelImage) {
          const ImageSize size = imageSize(objectImage, 1, "objectImage");
          const bool sameBodies = bodyImage.ndim() == 2 &&
                                  bodyImage.shape(0) == objectImage.shape(0) &&
                                  bodyImage.shape(1) == objectImage.shape(1);
          const bool sameLabels = !labelImage || (labelImage->ndim() == 2 &&
                                  labelImage->shape(0) == objectImage.shape(0) &&
                                  labelImage->shape(1) == objectImage.shape(1));
          if (!sameBodies || !sameLabels)
            throw std::invalid_argument("the id images must have the same (height, width) shape");
          if (size.width <= 0 || size.height <= 0)
            throw std::invalid_argument("the id images must not be empty");
          std::vector<BoundingBox2D> boxes;
          raisim::computeBoundingBoxes2D(objectImage.data(), bodyImage.data(),
                                         labelImage ? labelImage->data() : nullptr, size.width,
                                         size.height, boxes);
          return boxes;
        },
        py::arg("objectImage"), py::arg("bodyImage"), py::arg("labelImage") = py::none(),
        "Tight boxes of the instances in (height, width) int32 id images, sorted by "
        "(objectId, bodyId).");
  m.def("computeBoundingBoxes2D",
        [](const SegmentationCamera& camera) {
          if (!SegmentationCamera::hasInstanceImages(camera.getProperties().segmentationType))
            throw std::invalid_argument("bounding boxes need an INSTANCE or PANOPTIC camera");
          std::vector<BoundingBox2D> boxes;
          raisim::computeBoundingBoxes2D(camera, boxes);
          return boxes;
        },
        py::arg("camera"), "Tight boxes of the instances in a segmentation camera's images.");
}

void bindGroundTruthIo(py::module_& m) {
  m.def("writeMiddleburyFlow",
        [](const std::string& path, const InputArray<float>& flow) {
          const ImageSize size = imageSize(flow, 2, "flow");
          raisim::writeMiddleburyFlow(path, size.width, size.height, values(flow));
        },
        py::arg("path"), py::arg("flow"), "Write a (height, width, 2) flow image as a .flo file.");
  m.def("readMiddleburyFlow",
        [](const std::string& path) {
          int width = 0, height = 0;
          std::vector<float> flow;
          raisim::readMiddleburyFlow(path, width, height, flow);
          return ownedArray(flow, {size_t(height), size_t(width), 2});
        },
        py::arg("path"), "Read a .flo file as a float32 (height, width, 2) array.");
  m.def("writeKittiFlowPng",
        [](const std::string& path, const InputArray<float>& flow, const InputArray<uint8_t>& mask,
           uint8_t requiredBits) {
          const ImageSize size = imageSize(flow, 2, "flow");
          const ImageSize maskSize = imageSize(mask, 1, "mask");
          if (maskSize.width != size.width || maskSize.height != size.height)
            throw std::invalid_argument("flow and mask must have the same height and width");
          raisim::writeKittiFlowPng(path, size.width, size.height, values(flow), values(mask),
                                    requiredBits);
        },
        py::arg("path"), py::arg("flow"), py::arg("mask"), py::arg("requiredBits") = uint8_t(7),
        "Write a flow image as a KITTI 16-bit flow PNG; valid where the mask has requiredBits.");
  m.def("readKittiFlowPng",
        [](const std::string& path) {
          int width = 0, height = 0;
          std::vector<float> flow;
          std::vector<uint8_t> valid;
          raisim::readKittiFlowPng(path, width, height, flow, valid);
          return std::make_tuple(ownedArray(flow, {size_t(height), size_t(width), 2}),
                                 ownedArray(valid, {size_t(height), size_t(width)}));
        },
        py::arg("path"), "Read a KITTI flow PNG as (flow (height, width, 2), valid (height, width)).");
  m.def("writeNormalPng",
        [](const std::string& path, const InputArray<float>& normals) {
          const ImageSize size = imageSize(normals, 3, "normals");
          raisim::writeNormalPng(path, size.width, size.height, values(normals));
        },
        py::arg("path"), py::arg("normals"),
        "Write a (height, width, 3) normal image as a 16-bit PNG of (n + 1) / 2.");
  m.def("readNormalPng",
        [](const std::string& path) {
          int width = 0, height = 0;
          std::vector<float> normals;
          raisim::readNormalPng(path, width, height, normals);
          return ownedArray(normals, {size_t(height), size_t(width), 3});
        },
        py::arg("path"), "Read a normal PNG as a float32 (height, width, 3) array.");

  py::class_<CocoRle>(m, "CocoRle", "Uncompressed COCO run-length encoding of a binary mask.")
      .def(py::init<>())
      .def_rw("height", &CocoRle::height)
      .def_rw("width", &CocoRle::width)
      .def_rw("counts", &CocoRle::counts);
  m.def("encodeCocoRle",
        [](const InputArray<uint8_t>& mask) {
          const ImageSize size = imageSize(mask, 1, "mask");
          return raisim::encodeCocoRle(mask.data(), size.width, size.height);
        },
        py::arg("mask"), "Encode a (height, width) uint8 mask (nonzero inside) as COCO RLE.");
  m.def("decodeCocoRle",
        [](const CocoRle& rle) {
          return raisingFatal([&] {
            std::vector<uint8_t> mask;
            raisim::decodeCocoRle(rle, mask);
            return ownedArray(mask, {size_t(std::max(rle.height, 0)), size_t(std::max(rle.width, 0))});
          });
        },
        py::arg("rle"), "Decode a COCO RLE into a (height, width) uint8 mask.");

  py::class_<CocoCategory>(m, "CocoCategory")
      .def(py::init<>())
      .def_rw("id", &CocoCategory::id)
      .def_rw("name", &CocoCategory::name);
  py::class_<CocoImage>(m, "CocoImage", "One image of a COCO detection file with its annotations.")
      .def(py::init<>())
      .def_rw("id", &CocoImage::id)
      .def_rw("fileName", &CocoImage::fileName)
      .def_rw("width", &CocoImage::width)
      .def_rw("height", &CocoImage::height)
      .def_rw("boxes", &CocoImage::boxes)
      .def_rw("masks", &CocoImage::masks);
  m.def("makeCocoImage",
        [](const SegmentationCamera& camera, int64_t id, const std::string& fileName) {
          if (!SegmentationCamera::hasInstanceImages(camera.getProperties().segmentationType))
            throw std::invalid_argument("a COCO image needs an INSTANCE or PANOPTIC camera");
          return raisim::makeCocoImage(camera, id, fileName);
        },
        py::arg("camera"), py::arg("id"), py::arg("fileName"),
        "Boxes and instance masks of a segmentation camera's images as a COCO image.");
  m.def("cocoDetectionJson", &raisim::cocoDetectionJson, py::arg("images"),
        py::arg("categories") = std::vector<CocoCategory>(), "COCO detection JSON text.");
  m.def("writeCocoDetectionJson", &raisim::writeCocoDetectionJson, py::arg("path"),
        py::arg("images"), py::arg("categories") = std::vector<CocoCategory>(),
        "Write cocoDetectionJson() to a file.");
  m.def("readCocoDetectionJson",
        [](const std::string& path) {
          std::vector<CocoImage> images;
          std::vector<CocoCategory> categories;
          raisim::readCocoDetectionJson(path, images, categories);
          return std::make_tuple(images, categories);
        },
        py::arg("path"), "Read a COCO detection JSON file as (images, categories).");
}

}  // namespace

void init_ground_truth(py::module_& m) {
  bindNormalCamera(m);
  bindOpticalFlowCamera(m);
  bindBoundingBoxes(m);
  bindGroundTruthIo(m);
}

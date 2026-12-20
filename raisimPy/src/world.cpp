//----------------------------//
// This file is part of RaiSim//
// Copyright 2020, RaiSim Tech//
//----------------------------//

/* The code started from an open-source raisim python wrapper, raisimpy, by
 * Brian Delhaisse <briandelhaisse@gmail.com> */


#include "nanobind_helpers.hpp"
#include "anisotropic_friction.hpp"

#include <cstdint>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

#include "raisim/math.hpp"   // contains the definitions of Vec, Mat, etc.
#include "raisim/World.hpp"
#include "raisim/RaisimServer.hpp"

#include "converter.hpp"  // contains code that allows to convert between the Vec, Mat to numpy arrays.
#include "modern_bindings.hpp"

namespace py = nanobind;
using namespace raisim;

void init_world(py::module_ &m) {
  auto vec3_list_to_ndarray = [](const std::vector<raisim::Vec<3>> &data) {
    NDArray array = make_ndarray_2d(data.size(), 3);
    for (size_t i = 0; i < data.size(); ++i) {
      for (size_t j = 0; j < 3; ++j)
        *ndarray_mutable_data(array, i, j) = data[i][j];
    }
    return array;
  };

  auto vec4_list_to_ndarray = [](const std::vector<raisim::Vec<4>> &data) {
    NDArray array = make_ndarray_2d(data.size(), 4);
    for (size_t i = 0; i < data.size(); ++i) {
      for (size_t j = 0; j < 4; ++j)
        *ndarray_mutable_data(array, i, j) = data[i][j];
    }
    return array;
  };

  auto ndarray_to_vec3_list = [](const NDArray &array) {
    if (array.ndim() != 2 || array.shape(1) != 3) {
      std::ostringstream s;
      s << "error: expecting array shape (N, 3), but got ("
        << array.shape(0) << ", " << (array.ndim() > 1 ? array.shape(1) : 0)
        << ").";
      throw std::domain_error(s.str());
    }
    const size_t count = array.shape(0);
    std::vector<raisim::Vec<3>> out(count);
    for (size_t i = 0; i < count; ++i) {
      for (size_t j = 0; j < 3; ++j)
        out[i][j] = *ndarray_data(array, i, j);
    }
    return out;
  };

  auto ndarray_to_vec4_list = [](const NDArray &array) {
    if (array.ndim() != 2 || array.shape(1) != 4) {
      std::ostringstream s;
      s << "error: expecting array shape (N, 4), but got ("
        << array.shape(0) << ", " << (array.ndim() > 1 ? array.shape(1) : 0)
        << ").";
      throw std::domain_error(s.str());
    }
    const size_t count = array.shape(0);
    std::vector<raisim::Vec<4>> out(count);
    for (size_t i = 0; i < count; ++i) {
      for (size_t j = 0; j < 4; ++j)
        out[i][j] = *ndarray_data(array, i, j);
    }
    return out;
  };

  py::class_<raisim::World::ParameterContainer>(m, "WorldParameterContainer")
      .def(py::init<>())
      .def_rw("name", &raisim::World::ParameterContainer::name)
      .def_rw("param", &raisim::World::ParameterContainer::param);

  py::class_<raisim::PolyLine>(m, "Polyline")
      .def("setColor", &raisim::PolyLine::setColor, R"mydelimiter(
	    Set the color of the visual body.
        Args:
            r: red value (1 is max).
            g: green value (1 is max).
            b: blue value (1 is max).
            a: alpha value (1 is max).
	    )mydelimiter", py::arg("r"), py::arg("g"), py::arg("b"), py::arg("a"))
      .def_prop_rw("color",
          [](const raisim::PolyLine &self) { return convert_vec_to_np(self.color); },
          [](raisim::PolyLine &self, const NDArray &array) {
            self.color = convert_np_to_vec<4>(array);
          }, py::for_getter(py::rv_policy::move))
      .def_prop_rw("points",
          [vec3_list_to_ndarray](const raisim::PolyLine &self) {
            return vec3_list_to_ndarray(self.points);
          },
          [ndarray_to_vec3_list](raisim::PolyLine &self, const NDArray &array) {
            self.points = ndarray_to_vec3_list(array);
          }, py::for_getter(py::rv_policy::move))
      .def_rw("width", &raisim::PolyLine::width)
      .def("lockMutex", &raisim::PolyLine::lockMutex, py::call_guard<py::gil_scoped_release>())
      .def("unlockMutex", &raisim::PolyLine::unlockMutex)
      .def("lock", &raisim::PolyLine::lock, py::call_guard<py::gil_scoped_release>())
      .def("unlock", &raisim::PolyLine::unlock)
      .def("clearPoints", &raisim::PolyLine::clearPoints, R"mydelimiter(
	    Clear points.
	    )mydelimiter")
      .def("addPoint", &raisim::PolyLine::addPoint, R"mydelimiter(
	    Add a point.
        Args:
          point: 3d numpy array
	    )mydelimiter", py::arg("point"));

  py::class_<raisim::ArticulatedSystemVisual>(m, "ArticulatedSystemVisual")
      .def("setColor", &raisim::ArticulatedSystemVisual::setColor, R"mydelimiter(
	    Set the color of the visual body.
        Args:
            r: red value (1 is max).
            g: green value (1 is max).
            b: blue value (1 is max).
            a: alpha value (1 is max).
	    )mydelimiter", py::arg("r"), py::arg("g"), py::arg("b"), py::arg("a"))
      .def_prop_rw("color",
          [](const raisim::ArticulatedSystemVisual &self) {
            return convert_vec_to_np(self.color);
          },
          [](raisim::ArticulatedSystemVisual &self, const NDArray &array) {
            self.color = convert_np_to_vec<4>(array);
          }, py::for_getter(py::rv_policy::move))
      .def_prop_ro("obj",
          [](raisim::ArticulatedSystemVisual &self) -> raisim::ArticulatedSystem & {
            return self.obj;
          },
          py::rv_policy::reference_internal)

      .def("setGeneralizedCoordinate", &raisim::ArticulatedSystemVisual::setGeneralizedCoordinate,
           R"mydelimiter(
	    Set the generalized Coordinate.
        Args:
            gc: the generalizedCoordinate.
	    )mydelimiter", py::arg("gc"))
      .def("lockMutex", &raisim::ArticulatedSystemVisual::lockMutex, py::call_guard<py::gil_scoped_release>())
      .def("unlockMutex", &raisim::ArticulatedSystemVisual::unlockMutex)
      .def("lock", &raisim::ArticulatedSystemVisual::lock, py::call_guard<py::gil_scoped_release>())
      .def("unlock", &raisim::ArticulatedSystemVisual::unlock);

  py::class_<raisim::Visuals>(m, "Visual")
      .def("setPosition", py::overload_cast<const Eigen::Vector3d &>(&raisim::Visuals::setPosition), R"mydelimiter(
	    Set the position of the visual body.
        Args:
            position: the new position of the visual body.
	    )mydelimiter", py::arg("position"))
      .def("setPosition", py::overload_cast<double, double, double>(&raisim::Visuals::setPosition),
           py::arg("x"), py::arg("y"), py::arg("z"))

      .def("setOrientation", py::overload_cast<const Eigen::Vector4d &>(&raisim::Visuals::setOrientation), R"mydelimiter(
	    Set the orientation of the visual body.
        Args:
            orientation: the new orientation of the visual body.
	    )mydelimiter", py::arg("orientation"))
      .def("setOrientation", py::overload_cast<double, double, double, double>(&raisim::Visuals::setOrientation),
           py::arg("w"), py::arg("x"), py::arg("y"), py::arg("z"))

      .def("setColor", &raisim::Visuals::setColor, R"mydelimiter(
	    Set the color of the visual body.
        Args:
            r: red value (1 is max).
            g: green value (1 is max).
            b: blue value (1 is max).
            a: alpha value (1 is max).
	    )mydelimiter", py::arg("r"), py::arg("g"), py::arg("b"), py::arg("a"))
      .def_prop_rw("color",
          [](const raisim::Visuals &self) { return convert_vec_to_np(self.color); },
          [](raisim::Visuals &self, const NDArray &array) {
            self.color = convert_np_to_vec<4>(array);
          }, py::for_getter(py::rv_policy::move))
      .def_prop_rw("size",
          [](const raisim::Visuals &self) { return convert_vec_to_np(self.size); },
          [](raisim::Visuals &self, const NDArray &array) {
            self.size = convert_np_to_vec<4>(array);
          }, py::for_getter(py::rv_policy::move))
      .def_rw("name", &raisim::Visuals::name)
      .def_rw("material", &raisim::Visuals::material)
      .def_rw("glow", &raisim::Visuals::glow)
      .def_rw("shadow", &raisim::Visuals::shadow)
      .def_rw("type", &raisim::Visuals::type)

      .def("setBoxSize", &raisim::Visuals::setBoxSize, R"mydelimiter(
	    Set the size of the visual box.
        Args:
            x: length (in x axis).
            y: width (in y axis).
            z: height (in z axis).
	    )mydelimiter", py::arg("x"), py::arg("y"), py::arg("z"))

      .def("setCylinderSize", &raisim::Visuals::setCylinderSize, R"mydelimiter(
	    Set the size of the visual cylinder.
        Args:
            radius: radius.
            height: height.
	    )mydelimiter", py::arg("radius"), py::arg("height"))

      .def("setCapsuleSize", &raisim::Visuals::setCapsuleSize, R"mydelimiter(
	    Set the size of the visual capsule.
        Args:
            radius: radius.
            height: height.
	    )mydelimiter", py::arg("radius"), py::arg("height"))

      .def("setSphereSize", &raisim::Visuals::setSphereSize, R"mydelimiter(
	    Set the size of the visual sphere.
        Args:
            x: radius.
	    )mydelimiter", py::arg("radius"))
      .def("getPosition", &raisim::Visuals::getPosition)
      .def("getOrientation", &raisim::Visuals::getOrientation)
      .def("lockMutex", &raisim::Visuals::lockMutex, py::call_guard<py::gil_scoped_release>())
      .def("unlockMutex", &raisim::Visuals::unlockMutex)
      .def("lock", &raisim::Visuals::lock, py::call_guard<py::gil_scoped_release>())
      .def("unlock", &raisim::Visuals::unlock);

  py::class_<raisim::VisualMesh, raisim::Visuals>(m, "VisualMesh")
      .def("updateMesh", &raisim::VisualMesh::updateMesh, R"mydelimiter(
      Set new mesh vertices and colors
        Args:
          vertex array: new vertex array
          color array: new color array
      )mydelimiter", py::arg("vertexArray"), py::arg("colorArray"))
      .def("isUpdated", &raisim::VisualMesh::isUpdated);

  py::class_<raisim::HeightMapVisual>(m, "HeightMapVisual")
      .def("setColor", py::overload_cast<double, double, double, double>(&raisim::HeightMapVisual::setColor),
           py::arg("r"), py::arg("g"), py::arg("b"), py::arg("a"))
      .def("setColor", py::overload_cast<const std::vector<raisim::ColorRGB> &>(
           &raisim::HeightMapVisual::setColor), py::arg("color"))
      .def_prop_rw("color",
          [](const raisim::HeightMapVisual &self) { return convert_vec_to_np(self.color); },
          [](raisim::HeightMapVisual &self, const NDArray &array) {
            self.color = convert_np_to_vec<4>(array);
          }, py::for_getter(py::rv_policy::move))
      .def_prop_ro("obj",
          [](raisim::HeightMapVisual &self) -> raisim::HeightMap & {
            return self.obj;
          },
          py::rv_policy::reference_internal)
      .def("update", &raisim::HeightMapVisual::update,
           py::arg("centerX"), py::arg("centerY"), py::arg("sizeX"),
           py::arg("sizeY"), py::arg("height"))
      .def("lockMutex", &raisim::HeightMapVisual::lockMutex, py::call_guard<py::gil_scoped_release>())
      .def("unlockMutex", &raisim::HeightMapVisual::unlockMutex)
      .def("lock", &raisim::HeightMapVisual::lock, py::call_guard<py::gil_scoped_release>())
      .def("unlock", &raisim::HeightMapVisual::unlock);

  py::class_<raisim::InstancedVisuals>(m, "InstancedVisuals")
      .def("count", &raisim::InstancedVisuals::count)
      .def("clearInstances", &raisim::InstancedVisuals::clearInstances)
      .def("resize", &raisim::InstancedVisuals::resize, py::arg("numberOfObjects"))
      .def("addInstance",
           py::overload_cast<const Eigen::Vector3d &, const Eigen::Vector4d &,
                             const Eigen::Vector3d &, float>(&raisim::InstancedVisuals::addInstance),
           py::arg("position"), py::arg("orientation"), py::arg("scale"), py::arg("colorWeight") = 0.f)
      .def("addInstance",
           py::overload_cast<const Eigen::Vector3d &, const Eigen::Vector4d &, float>(
               &raisim::InstancedVisuals::addInstance),
           py::arg("position"), py::arg("orientation"), py::arg("colorWeight") = 0.f)
      .def("addInstance",
           py::overload_cast<const Eigen::Vector3d &, float>(&raisim::InstancedVisuals::addInstance),
           py::arg("position"), py::arg("colorWeight") = 0.f)
      .def("removeInstance", &raisim::InstancedVisuals::removeInstance, py::arg("id"))
      .def("setPosition", &raisim::InstancedVisuals::setPosition, py::arg("id"), py::arg("position"))
      .def("setOrientation", &raisim::InstancedVisuals::setOrientation, py::arg("id"), py::arg("orientation"))
      .def("setScale", &raisim::InstancedVisuals::setScale, py::arg("id"), py::arg("scale"))
      .def("setColor", [](raisim::InstancedVisuals &self, const NDArray &color1, const NDArray &color2) {
            self.setColor(convert_np_to_vec<4>(color1), convert_np_to_vec<4>(color2));
          }, py::arg("color1"), py::arg("color2"))
      .def("setColorWeight", &raisim::InstancedVisuals::setColorWeight, py::arg("id"), py::arg("weight"))
      .def("getPosition", &raisim::InstancedVisuals::getPosition, py::arg("id"))
      .def("getOrientation", &raisim::InstancedVisuals::getOrientation, py::arg("id"))
      .def("getScale", &raisim::InstancedVisuals::getScale, py::arg("id"))
      .def("lockMutex", &raisim::InstancedVisuals::lockMutex, py::call_guard<py::gil_scoped_release>())
      .def("unlockMutex", &raisim::InstancedVisuals::unlockMutex)
      .def("lock", &raisim::InstancedVisuals::lock, py::call_guard<py::gil_scoped_release>())
      .def("unlock", &raisim::InstancedVisuals::unlock);

  py::class_<raisim::PointCloud>(m, "PointCloud")
      .def("resize", &raisim::PointCloud::resize, py::arg("size"))
      .def_rw("pointSize", &raisim::PointCloud::pointSize)
      .def_prop_rw("position",
          [vec3_list_to_ndarray](const raisim::PointCloud &self) {
            return vec3_list_to_ndarray(self.position);
          },
          [ndarray_to_vec3_list](raisim::PointCloud &self, const NDArray &array) {
            self.position = ndarray_to_vec3_list(array);
          }, py::for_getter(py::rv_policy::move))
      .def_prop_rw("color",
          [vec4_list_to_ndarray](const raisim::PointCloud &self) {
            return vec4_list_to_ndarray(self.color);
          },
          [ndarray_to_vec4_list](raisim::PointCloud &self, const NDArray &array) {
            self.color = ndarray_to_vec4_list(array);
          }, py::for_getter(py::rv_policy::move))
      .def("lockMutex", &raisim::PointCloud::lockMutex, py::call_guard<py::gil_scoped_release>())
      .def("unlockMutex", &raisim::PointCloud::unlockMutex)
      .def("lock", &raisim::PointCloud::lock, py::call_guard<py::gil_scoped_release>())
      .def("unlock", &raisim::PointCloud::unlock);

  py::class_<raisim::Chart> chart(m, "Chart");
  chart.def("lockMutex", &raisim::Chart::lockMutex, py::call_guard<py::gil_scoped_release>())
      .def("unlockMutex", &raisim::Chart::unlockMutex)
      .def("lock", &raisim::Chart::lock, py::call_guard<py::gil_scoped_release>())
      .def("unlock", &raisim::Chart::unlock)
      .def("getType", [](raisim::Chart &self) {
            return static_cast<int>(self.getType());
          });

  py::class_<raisim::TimeSeriesGraph, raisim::Chart>(m, "TimeSeriesGraph")
      .def("addDataPoints",
          [](raisim::TimeSeriesGraph &self, double time, const NDArray &data) {
            self.addDataPoints(time, convert_np_to_vecdyn(data));
          },
          py::arg("time"), py::arg("data"));

  py::class_<raisim::BarChart, raisim::Chart>(m, "BarChart")
      .def("setData", &raisim::BarChart::setData, py::arg("data"));

  py::class_<raisim::RaisimServer>(m, "RaisimServer")
      .def(py::init<raisim::World *>(), py::keep_alive<1, 2>())
      .def("setupSocket", &raisim::RaisimServer::setupSocket, py::arg("port") = 8080)
      .def("acceptConnection", &raisim::RaisimServer::acceptConnection, py::arg("microseconds"))
      .def("closeConnection", &raisim::RaisimServer::closeConnection)
      .def("waitForNewClients", &raisim::RaisimServer::waitForNewClients, py::arg("microseconds"))
      .def("waitForMessageFromClient", &raisim::RaisimServer::waitForMessageFromClient, py::arg("seconds"))
      .def("waitForMessageToClient", &raisim::RaisimServer::waitForMessageToClient, py::arg("seconds"))
      .def("launchServer", &raisim::RaisimServer::launchServer, py::arg("port") = 8080)
      .def("getPort", &raisim::RaisimServer::getPort)
      .def("setBindLoopbackOnly", &raisim::RaisimServer::setBindLoopbackOnly, py::arg("loopbackOnly"))
      .def("setSceneFileSharing", &raisim::RaisimServer::setSceneFileSharing, py::arg("enabled"))
      .def("pauseSimulation", &raisim::RaisimServer::pauseSimulation)
      .def("resumeSimulation", &raisim::RaisimServer::resumeSimulation)
      .def("isSimulationPaused", &raisim::RaisimServer::isSimulationPaused)
      .def("stepSimulation", &raisim::RaisimServer::stepSimulation, py::arg("n") = 1)
      .def("killServer", &raisim::RaisimServer::killServer, py::call_guard<py::gil_scoped_release>())
      .def("integrateWorldThreadSafe",
           static_cast<void (raisim::RaisimServer::*)()>(&raisim::RaisimServer::integrateWorldThreadSafe),
           py::call_guard<py::gil_scoped_release>(), R"mydelimiter(
        Integrate the world while holding the World mutex (see the C++ documentation). The call releases the
        GIL; Python callbacks of the step, such as fluid samplers, take it while they run.
        )mydelimiter")
      .def("applyInteractionForce", &raisim::RaisimServer::applyInteractionForce)
      .def("lockVisualizationServerMutex", &raisim::RaisimServer::lockVisualizationServerMutex,
           py::call_guard<py::gil_scoped_release>())
      .def("unlockVisualizationServerMutex", &raisim::RaisimServer::unlockVisualizationServerMutex)
      .def("hibernate", &raisim::RaisimServer::hibernate, py::call_guard<py::gil_scoped_release>())
      .def("wakeup", &raisim::RaisimServer::wakeup, py::call_guard<py::gil_scoped_release>())
      .def("isConnected", &raisim::RaisimServer::isConnected)
      .def("isTerminateRequested", &raisim::RaisimServer::isTerminateRequested)
      .def("needsSensorUpdate", &raisim::RaisimServer::needsSensorUpdate, py::call_guard<py::gil_scoped_release>(),
           R"mydelimiter(
          Whether a camera of a world robot or a visual articulated system is due for a viewer update. It locks each
          camera and visual articulated system and walks the World's objects without the World lock: while the server
          is running, call it between lockVisualizationServerMutex() and unlockVisualizationServerMutex(), because the
          server thread adds and removes the objects the viewer requests. The GIL is released while it runs.
          )mydelimiter")
      .def("processRequests", &raisim::RaisimServer::processRequests, py::call_guard<py::gil_scoped_release>())
      .def("requestSaveScreenshot", &raisim::RaisimServer::requestSaveScreenshot,
           py::call_guard<py::gil_scoped_release>())

      .def("startRecordingVideo", &raisim::RaisimServer::startRecordingVideo, R"mydelimiter(
          Start recording RaisimUnity visualization. RaisimUnity only supports video recording in linux.
          Args:
            videoName: name of the video file
	    )mydelimiter",
           py::arg("videoName"), py::call_guard<py::gil_scoped_release>())

      .def("stopRecordingVideo", &raisim::RaisimServer::stopRecordingVideo, py::call_guard<py::gil_scoped_release>())
      .def("addSlider", &raisim::RaisimServer::addSlider, py::arg("name"), py::arg("min"), py::arg("max"),
           py::arg("value"), R"mydelimiter(
    Add a slider to the Controls window of the rayrai TCP viewer: a value the viewer's user sets within
    [min, max] while the application reads it with getSlider().

    Returns:
        Its index for getSlider().
    )mydelimiter")
      .def("getSlider", &raisim::RaisimServer::getSlider, py::arg("index"),
           "The value of a slider (addSlider()), as the viewer's user last set it.")
      .def("setCameraPositionAndLookAt", &raisim::RaisimServer::setCameraPositionAndLookAt,
           py::arg("position"), py::arg("lookAt"), py::call_guard<py::gil_scoped_release>())

      .def("focusOn", [](raisim::RaisimServer& self, raisim::Object& object) { self.focusOn(&object); },
           R"mydelimiter(Focus camera on an object
            Args:
              object: name
	    )mydelimiter",
           py::arg("object"), py::call_guard<py::gil_scoped_release>())

      .def("addVisualArticulatedSystem",
          &raisim::RaisimServer::addVisualArticulatedSystem,
           R"mydelimiter(
          Add a visual capsule without physics
          Args:
            name: name
            urdfFile: radius
            colorR: red value (max:1),
            colorG: green value (max:1),
            colorB: blue value (max:1),
            colorA: alpha value (max:1)

          Returns:
              pointer to the visual articulated system
	    )mydelimiter",
           py::arg("name"),
           py::arg("urdfFile"),
           py::arg("colorR") = 0,
           py::arg("colorG") = 0,
           py::arg("colorB") = 0,
           py::arg("colorA") = 0,
           py::rv_policy::reference_internal)
      .def("removeVisualArticulatedSystem", &raisim::RaisimServer::removeVisualArticulatedSystem,
           py::arg("visual"))
      .def("getVisualArticulatedSystem", &raisim::RaisimServer::getVisualArticulatedSystem,
           py::arg("name"), py::rv_policy::reference_internal)
      .def("addInstancedVisuals",
          [](raisim::RaisimServer &self, const std::string &name, raisim::Shape::Type type,
             const NDArray &size, const NDArray &color1, const NDArray &color2) {
            return self.addInstancedVisuals(name, type, convert_np_to_vec<3>(size),
                                            convert_np_to_vec<4>(color1), convert_np_to_vec<4>(color2));
          },
          py::arg("name"), py::arg("type"), py::arg("size"),
          py::arg("color1"), py::arg("color2"),
          py::rv_policy::reference_internal)

      .def("addVisualCapsule",
           &raisim::RaisimServer::addVisualCapsule,
           R"mydelimiter(
          Add a visual capsule without physics
          Args:
            name: name
            radius: radius
            length: length
            colorR: red value (max:1),
            colorG: green value (max:1),
            colorB: blue value (max:1),
            colorA: alpha value (max:1),
            material = "",
            glow(not supported) = false
            shadow(not supported) = false

          Returns:
              pointer to the visual capsule
	    )mydelimiter",
           py::arg("name"),
           py::arg("radius"),
           py::arg("length"),
           py::arg("colorR") = 1,
           py::arg("colorG") = 1,
           py::arg("colorB") = 1,
           py::arg("colorA") = 1,
           py::arg("material") = "",
           py::arg("glow") = false,
           py::arg("shadow") = false,
           py::rv_policy::reference_internal)

      .def("addVisualCylinder",
           &raisim::RaisimServer::addVisualCylinder,
           R"mydelimiter(
	    Add a visual cylinder without physics
        Args:
            name: name
            radius: radius
            length: length
            colorR: red value (max:1),
            colorG: green value (max:1),
            colorB: blue value (max:1),
            colorA: alpha value (max:1),
            material = "",
            glow(not supported) = false
            shadow(not supported) = false

        Returns:
            pointer to the visual cylinder
	    )mydelimiter",
           py::arg("name"),
           py::arg("radius"),
           py::arg("length"),
           py::arg("colorR") = 1,
           py::arg("colorG") = 1,
           py::arg("colorB") = 1,
           py::arg("colorA") = 1,
           py::arg("material") = "",
           py::arg("glow") = false,
           py::arg("shadow") = false,
           py::rv_policy::reference_internal)

      .def("addVisualArrow",
           &raisim::RaisimServer::addVisualArrow,
           R"mydelimiter(
	    Add a visual cylinder without physics
        Args:
            name: name
            radius: radius
            height: length
            colorR: red value (max:1),
            colorG: green value (max:1),
            colorB: blue value (max:1),
            colorA: alpha value (max:1),
            glow(not supported) = false
            shadow(not supported) = false

        Returns:
            pointer to the visual cylinder
	    )mydelimiter",
           py::arg("name"),
           py::arg("radius"),
           py::arg("height"),
           py::arg("colorR") = 0,
           py::arg("colorG") = 0,
           py::arg("colorB") = 0,
           py::arg("colorA") = -1,
           py::arg("glow") = false,
           py::arg("shadow") = false,
           py::rv_policy::reference_internal)

      .def("addVisualBox",
           &raisim::RaisimServer::addVisualBox,
           R"mydelimiter(
	    Add a visual box without physics
        Args:
            name: name
            x: length (in x axis)
            y: width (in y axis)
            z: height (in z axis)
            colorR: red value (max:1),
            colorG: green value (max:1),
            colorB: blue value (max:1),
            colorA: alpha value (max:1),
            material = "",
            glow(not supported) = false
            shadow(not supported) = false

        Returns:
            pointer to the visual box
	    )mydelimiter",
           py::arg("name"),
           py::arg("x"),
           py::arg("y"),
           py::arg("z"),
           py::arg("colorR") = 1,
           py::arg("colorG") = 1,
           py::arg("colorB") = 1,
           py::arg("colorA") = 1,
           py::arg("material") = "",
           py::arg("glow") = false,
           py::arg("shadow") = false,
           py::rv_policy::reference_internal)

      .def("addVisualSphere",
           &raisim::RaisimServer::addVisualSphere,
           R"mydelimiter(
	    Add a visual sphere without physics
        Args:
            name: name
            radius: radius
            colorR: red value (max:1),
            colorG: green value (max:1),
            colorB: blue value (max:1),
            colorA: alpha value (max:1),
            material = "",
            glow(not supported) = false
            shadow(not supported) = false
        Returns:
            pointer to the visual sphere
	    )mydelimiter",
           py::arg("name"),
           py::arg("radius"),
           py::arg("colorR") = 1,
           py::arg("colorG") = 1,
           py::arg("colorB") = 1,
           py::arg("colorA") = 1,
           py::arg("material") = "",
           py::arg("glow") = false,
           py::arg("shadow") = false,
           py::rv_policy::reference_internal)

      .def("addVisualPolyLine", &raisim::RaisimServer::addVisualPolyLine, R"mydelimiter(
	    Add a visual polyline without physics
        Args:
            name: name

        Returns:
            pointer to the visual polyline
	    )mydelimiter", py::arg("name"), py::rv_policy::reference_internal)
      .def("getVisualPolyLine", &raisim::RaisimServer::getVisualPolyLine,
           py::arg("name"), py::rv_policy::reference_internal)
      .def("removeVisualPolyLine", &raisim::RaisimServer::removeVisualPolyLine, py::arg("name"))
      .def("addPointCloud", &raisim::RaisimServer::addPointCloud,
           py::arg("name"), py::rv_policy::reference_internal)
      .def("removePointCloud", &raisim::RaisimServer::removePointCloud, py::arg("name"))
      .def("addVisualHeightMap",
           py::overload_cast<const std::string &, const std::string &, double, double,
                             double, double, double, double, double, double, double, double>(
               &raisim::RaisimServer::addVisualHeightMap),
           py::arg("name"), py::arg("pngFileName"),
           py::arg("centerX"), py::arg("centerY"),
           py::arg("xScale"), py::arg("yScale"),
           py::arg("heightScale"), py::arg("heightOffset"),
           py::arg("colorR") = 0, py::arg("colorG") = 0, py::arg("colorB") = 0, py::arg("colorA") = -1,
           py::rv_policy::reference_internal)
      .def("addVisualHeightMap",
           py::overload_cast<const std::string &, const std::string &, double, double, double, double, double, double>(
               &raisim::RaisimServer::addVisualHeightMap),
           py::arg("name"), py::arg("fileName"),
           py::arg("centerX"), py::arg("centerY"),
           py::arg("colorR") = 0, py::arg("colorG") = 0, py::arg("colorB") = 0, py::arg("colorA") = -1,
           py::rv_policy::reference_internal)
      .def("addVisualHeightMap",
           py::overload_cast<const std::string &, double, double, raisim::TerrainProperties &, double, double, double, double>(
               &raisim::RaisimServer::addVisualHeightMap),
           py::arg("name"), py::arg("centerX"), py::arg("centerY"), py::arg("terrainProperties"),
           py::arg("colorR") = 0, py::arg("colorG") = 0, py::arg("colorB") = 0, py::arg("colorA") = -1,
           py::rv_policy::reference_internal)
      .def("addVisualHeightMap",
           py::overload_cast<const std::string &, size_t, size_t, double, double, double, double,
                             const std::vector<double> &, double, double, double, double>(
               &raisim::RaisimServer::addVisualHeightMap),
           py::arg("name"), py::arg("xSamples"), py::arg("ySamples"),
           py::arg("xSize"), py::arg("ySize"),
           py::arg("centerX"), py::arg("centerY"),
           py::arg("height"),
           py::arg("colorR") = 0, py::arg("colorG") = 0, py::arg("colorB") = 0, py::arg("colorA") = -1,
           py::rv_policy::reference_internal)
      .def("addVisualHeightMap",
           [](raisim::RaisimServer &self, const std::string &name, const raisim::HeightMap &hm,
              double colorR, double colorG, double colorB, double colorA) {
             return self.addVisualHeightMap(name, &hm, colorR, colorG, colorB, colorA);
           },
           py::arg("name"), py::arg("heightMap"),
           py::arg("colorR") = 0, py::arg("colorG") = 0, py::arg("colorB") = 0, py::arg("colorA") = -1,
           py::rv_policy::reference_internal)
      .def("removeVisualHeightMap", &raisim::RaisimServer::removeVisualHeightMap,
           py::arg("heightMap"))
      .def("getVisualHeightMap", &raisim::RaisimServer::getVisualHeightMap,
           py::arg("name"), py::rv_policy::reference_internal)
      .def("getVisualObject", &raisim::RaisimServer::getVisualObject,
           py::arg("name"), py::rv_policy::reference_internal)
      .def("removeVisualObject", &raisim::RaisimServer::removeVisualObject, py::arg("name"))

      .def("addVisualMesh", [](raisim::RaisimServer &self, const std::string & name, const std::string & file,
                               double scale, double R, double G, double B, double A, bool glow, bool shadow)
      {
        raisim::Vec<3> sc; sc.setConstant(scale);
        return self.addVisualMesh(name, file, sc, R, G, B, A, glow, shadow);
        }, R"mydelimiter(
      Add a visual mesh without physics
        Args:
            name: name of the visual object
            file: location of the mesh file
            scale: scale of the visual mesh
            colorR: red color value
            colorG: green color value
            colorB: blue color value
            colorA: alpha color value
            glow(not supported): if glow
            shadow(not supported): if casts shadow

        Returns:
            pointer to the visual mesh
      )mydelimiter",
           py::arg("name"),
           py::arg("file"),
           py::arg("scale") = 1,
           py::arg("colorR") = 0,
           py::arg("colorG") = 0,
           py::arg("colorB") = 0,
           py::arg("colorA") = -1,
           py::arg("glow") = false,
           py::arg("shadow") = false,
           py::rv_policy::reference_internal
      )
      .def("addVisualMesh", [](raisim::RaisimServer &self, const std::string & name, const std::string & file,
                               const NDArray &scale, double R, double G, double B, double A, bool glow, bool shadow)
      {
        return self.addVisualMesh(name, file, convert_np_to_vec<3>(scale), R, G, B, A, glow, shadow);
        }, R"mydelimiter(
      Add a visual mesh without physics
        Args:
            name: name of the visual object
            file: location of the mesh file
            scale: scale of the visual mesh (vec3)
            colorR: red color value
            colorG: green color value
            colorB: blue color value
            colorA: alpha color value
            glow(not supported): if glow
            shadow(not supported): if casts shadow

        Returns:
            pointer to the visual mesh
      )mydelimiter",
           py::arg("name"),
           py::arg("file"),
           py::arg("scale"),
           py::arg("colorR") = 0,
           py::arg("colorG") = 0,
           py::arg("colorB") = 0,
           py::arg("colorA") = -1,
           py::arg("glow") = false,
           py::arg("shadow") = false,
           py::rv_policy::reference_internal
      )

      .def("addVisualMesh", [](raisim::RaisimServer &self, const std::string & name, const std::vector<float>& vertex,
                               const std::vector<uint8_t>& color, const std::vector<int32_t>& index,
                               double R, double G, double B, double A, bool glow, bool shadow)
           {
             return self.addVisualMesh(name, vertex, color, index, R, G, B, A, glow, shadow);
           }, R"mydelimiter(
      Add a visual mesh without physics
        Args:
            name: name of the visual object
            vertex: vertex array which contains the positions of the vertices
            color: color array which contains the colors of the vertices
            index: index array which contains the vertex index triplets that form a triangle
            colorR: red color value
            colorG: green color value
            colorB: blue color value
            colorA: alpha color value
            glow(not supported): if glow
            shadow(not supported): if casts shadow

        Returns:
            pointer to the visual mesh
      )mydelimiter",
           py::arg("name"),
           py::arg("vertex"),
           py::arg("color"),
           py::arg("index"),
           py::arg("colorR") = 0,
           py::arg("colorG") = 0,
           py::arg("colorB") = 0,
           py::arg("colorA") = 1,
           py::arg("glow") = false,
           py::arg("shadow") = false,
           py::rv_policy::reference_internal
      )
      .def("addTimeSeriesGraph", &raisim::RaisimServer::addTimeSeriesGraph,
           py::arg("title"), py::arg("names"), py::arg("xAxis"), py::arg("yAxis"),
           py::rv_policy::reference_internal)
      .def("addBarChart", &raisim::RaisimServer::addBarChart,
           py::arg("title"), py::arg("names"),
           py::rv_policy::reference_internal);

  /*********/
  /* World */
  /*********/
  py::class_<CollisionQueryShape>(m, "CollisionQueryShape")
      .def_static("sphere", &CollisionQueryShape::sphere, py::arg("radius"))
      .def_static("capsule", &CollisionQueryShape::capsule, py::arg("radius"),
                  py::arg("halfAxisLength"))
      .def_static("box", [](const Eigen::Vector3d& halfExtents) {
        return CollisionQueryShape::box(Vec<3>(halfExtents));
      }, py::arg("halfExtents"))
      .def_static("cylinder", &CollisionQueryShape::cylinder, py::arg("radius"), py::arg("halfHeight"))
      .def_static("convexHull", [ndarray_to_vec3_list](const NDArray& vertices) {
        return CollisionQueryShape::convexHull(ndarray_to_vec3_list(vertices));
      }, py::arg("vertices"));

  py::class_<CollisionQueryFilter>(m, "CollisionQueryFilter")
      .def(py::init<>())
      .def_rw("group", &CollisionQueryFilter::group)
      .def_rw("mask", &CollisionQueryFilter::mask)
      .def_rw("ignoredObject", &CollisionQueryFilter::ignoredObject)
      .def_rw("ignoredLocalBody", &CollisionQueryFilter::ignoredLocalBody);

  py::class_<CollisionQueryHit>(m, "CollisionQueryHit")
      .def_ro("objectId", &CollisionQueryHit::objectId)
      .def_ro("localBodyIndex", &CollisionQueryHit::localBodyIndex)
      .def_ro("colliderIndex", &CollisionQueryHit::colliderIndex)
      .def_prop_ro("triangleIndex", [](const CollisionQueryHit& hit) -> std::optional<size_t> {
        if (hit.triangleIndex == CollisionQueryHit::kNoTriangle) return std::nullopt;
        return hit.triangleIndex;
      })
      .def_ro("distance", &CollisionQueryHit::distance)
      .def_prop_ro("pointOnShape", [](const CollisionQueryHit& hit) {
        return convert_vec_to_np(hit.pointOnShape);
      }, py::for_getter(py::rv_policy::move))
      .def_prop_ro("pointOnCollider", [](const CollisionQueryHit& hit) {
        return convert_vec_to_np(hit.pointOnCollider);
      }, py::for_getter(py::rv_policy::move))
      .def_prop_ro("normal", [](const CollisionQueryHit& hit) {
        return convert_vec_to_np(hit.normal);
      }, py::for_getter(py::rv_policy::move));

  py::class_<CollisionQuerySweepHit, CollisionQueryHit>(m, "CollisionQuerySweepHit")
      .def_ro("fraction", &CollisionQuerySweepHit::fraction);

  using MeshClearanceHit = raisim::World::MeshClearanceHit;
  py::class_<MeshClearanceHit>(m, "MeshClearanceHit")
      .def_ro("objectId", &MeshClearanceHit::objectId)
      .def_ro("localBodyIndex", &MeshClearanceHit::localBodyIndex)
      .def_ro("colliderIndex", &MeshClearanceHit::colliderIndex)
      .def_ro("triangleIndex", &MeshClearanceHit::triangleIndex)
      .def_ro("clearance", &MeshClearanceHit::clearance)
      .def_prop_ro("axisPoint", [](const MeshClearanceHit& hit) {
        return convert_vec_to_np(hit.axisPoint);
      }, py::for_getter(py::rv_policy::move))
      .def_prop_ro("shapePoint", [](const MeshClearanceHit& hit) {
        return convert_vec_to_np(hit.shapePoint);
      }, py::for_getter(py::rv_policy::move))
      .def_prop_ro("meshPoint", [](const MeshClearanceHit& hit) {
        return convert_vec_to_np(hit.meshPoint);
      }, py::for_getter(py::rv_policy::move));

  py::class_<raisim::World> world(m,
                            "World",
                            "Raisim world.",
                            py::dynamic_attr());
  world
      .def(py::init<>(), "Initialize the World.")
      .def(py::init<const std::string &>(), "Initialize the World from the given config file.", py::arg("configFile"))
      .def(py::init<const std::string &, const std::vector<raisim::World::ParameterContainer> &>(),
           "Initialize the World from the given config file with parameter substitution.",
           py::arg("configFile"),
           py::arg("params") = std::vector<raisim::World::ParameterContainer>())

      .def_static("setLicenseFile", &raisim::World::setActivationKey, R"mydelimiter(
        Set the license file path.

        Args:
            path: Path to the license file.
        )mydelimiter", py::arg("licenseFile"))

      .def_static("setActivationKey", &raisim::World::setActivationKey, R"mydelimiter(
        Set the activation key file path.

        Args:
            path: Path to the license file.
        )mydelimiter", py::arg("activationKey"))

      .def("exportToXml", py::overload_cast<const std::string &, const std::string &>(
           &raisim::World::exportToXml), R"mydelimiter(
        Export the world to an XML file.

        Args:
            dir (str): output directory.
            fileName (str): output filename.
        )mydelimiter",
        py::arg("dir"), py::arg("fileName"))

      .def("exportToXml", py::overload_cast<const std::string &>(&raisim::World::exportToXml), R"mydelimiter(
        Export the world to an XML file.

        Args:
            path (str): output file path.
        )mydelimiter",
        py::arg("path"))

      .def("getConfigFile", &raisim::World::getConfigFile, R"mydelimiter(
        Get the configuration file path used to initialize the world.
        )mydelimiter")

      .def("setTimeStep", &raisim::World::setTimeStep, R"mydelimiter(
	    Set the given time step `dt` in the simulator.

	    Args:
	        dt (float): time step to be set in the simulator.
	    )mydelimiter",
           py::arg("dt"))

      .def("getTimeStep", &raisim::World::getTimeStep, R"mydelimiter(
	    Get the current time step that has been set in the simulator.

	    Returns:
	        float: time step.
	    )mydelimiter")

      .def("addSphere", &raisim::World::addSphere, R"mydelimiter(
	    Add dynamically a sphere into the world.

	    Args:
	        radius (float): radius of the sphere.
	        mass (float): mass of the sphere.
	        material (str): material to be applied to the sphere.
	        collision_group (unsigned long): collision group.
	        collision_mask (unsigned long): collision mask.

	    Returns:
	        Sphere: the sphere instance.
	    )mydelimiter",
           py::arg("radius"), py::arg("mass"), py::arg("material") = "default", py::arg("collision_group") = 1,
           py::arg("collision_mask") = CollisionGroup(-1),
           py::rv_policy::reference_internal)

      .def("addBox", &raisim::World::addBox, R"mydelimiter(
	    Add dynamically a box into the world.

	    Args:
	        x (float): length along the x axis.
	        y (float): length along the y axis.
	        z (float): length along the z axis.
	        mass (float): mass of the box.
	        material (str): material to be applied to the box.
	        collision_group (unsigned long): collision group.
	        collision_mask (unsigned long): collision mask.

	    Returns:
	        Box: the box instance.
	    )mydelimiter",
           py::arg("x"), py::arg("y"), py::arg("z"), py::arg("mass"), py::arg("material") = "default",
           py::arg("collision_group") = 1, py::arg("collision_mask") = CollisionGroup(-1),
           py::rv_policy::reference_internal)

      .def("addCylinder", &raisim::World::addCylinder, R"mydelimiter(
	    Add dynamically a cylinder into the world.

	    Args:
	        radius (float): radius of the cylinder.
	        height (float): height of the cylinder.
	        mass (float): mass of the cylinder.
	        material (str): material to be applied to the cylinder.
	        collision_group (unsigned long): collision group.
	        collision_mask (unsigned long): collision mask.

	    Returns:
	        Cylinder: the cylinder instance.
	    )mydelimiter",
           py::arg("radius"), py::arg("height"), py::arg("mass"), py::arg("material") = "default",
           py::arg("collision_group") = 1, py::arg("collision_mask") = CollisionGroup(-1),
           py::rv_policy::reference_internal)

      .def("addCapsule", &raisim::World::addCapsule, R"mydelimiter(
	    Add dynamically a capsule into the world.

	    Args:
	        radius (float): radius of the capsule.
	        height (float): height of the capsule.
	        mass (float): mass of the capsule.
	        material (str): material to be applied to the capsule.
	        collision_group (unsigned long): collision group.
	        collision_mask (unsigned long): collision mask.

	    Returns:
	        Capsule: the capsule instance.
	    )mydelimiter",
           py::arg("radius"), py::arg("height"), py::arg("mass"), py::arg("material") = "default",
           py::arg("collision_group") = 1, py::arg("collision_mask") = CollisionGroup(-1),
           py::rv_policy::reference_internal)

      .def("addGround", &raisim::World::addGround, R"mydelimiter(
	    Add dynamically a ground into the world.

	    Args:
	        height (float): height of the ground.
	        material (str): material to be applied to the ground.
	        collision_mask (unsigned long): collision mask.

	    Returns:
	        Ground: the ground instance.
	    )mydelimiter",
           py::arg("height") = 0., py::arg("material") = "default", py::arg("collision_mask") = CollisionGroup(-1),
           py::rv_policy::reference_internal)

      .def("addHeightMap",
           py::overload_cast<size_t, size_t, double, double, double, double, const std::vector<double> &,
                             const std::string &, CollisionGroup, CollisionGroup>(&raisim::World::addHeightMap),
           R"mydelimiter(
	    Add a heightmap into the world.

	    Args:
	        x_samples (int): the number of samples in x.
	        y_samples (int): the number of samples in y.
            x_scale (float): the scale in the x direction.
            y_scale (float): the scale in the y direction.
            x_center (float): the x center of the heightmap in the world.
            y_center (float): the y center of the heightmap in the world.
            heights (list[float]): list of desired heights.
            material (str): material.
            group (CollisionGroup): collision group.
            mask (CollisionGroup): collision mask.

	    Returns:
	        HeightMap: the heightmap instance.
	    )mydelimiter",
           py::arg("x_samples"),
           py::arg("y_samples"),
           py::arg("x_scale"),
           py::arg("y_scale"),
           py::arg("x_center"),
           py::arg("y_center"),
           py::arg("heights"),
           py::arg("material") = "default",
           py::arg("collision_group") = 1,
           py::arg("collision_mask") = CollisionGroup(-1),
           py::rv_policy::reference_internal)

      .def("addHeightMap", py::overload_cast<const std::string &, double, double, const std::string &,
                                             CollisionGroup, CollisionGroup>(&raisim::World::addHeightMap), R"mydelimiter(
	    Add a heightmap into the world.

	    Args:
	        filename (str): raisim heightmap filename.
            x_center (float): the x center of the heightmap in the world.
            y_center (float): the y center of the heightmap in the world.
            material (str): material.
            group (CollisionGroup): collision group.
            mask (CollisionGroup): collision mask.

	    Returns:
	        HeightMap: the heightmap instance.
	    )mydelimiter",
           py::arg("filename"), py::arg("x_center"), py::arg("y_center"), py::arg("material") = "default",
           py::arg("collision_group") = 1, py::arg("collision_mask") = CollisionGroup(-1),
           py::rv_policy::reference_internal)

      .def("addHeightMap", py::overload_cast<const std::string &,
                                             double,
                                             double,
                                             double,
                                             double,
                                             double,
                                             double,
                                             const std::string &,
                                             CollisionGroup,
                                             CollisionGroup>(&raisim::World::addHeightMap), R"mydelimiter(
	    Add a heightmap into the world.

	    Args:
	        filename (str): filename to the PNG.
	        x_center (float): the x center of the heightmap in the world.
            y_center (float): the y center of the heightmap in the world.
            x_size (float): the size in the x direction.
            y_size (float): the size in the y direction.
	        height_scale (float): the height scale.
	        height_offset (float): the height offset.
            material (str): material.
            group (CollisionGroup): collision group.
            mask (CollisionGroup): collision mask.

	    Returns:
	        HeightMap: the heightmap instance.
	    )mydelimiter",
           py::arg("filename"), py::arg("x_center"), py::arg("y_center"), py::arg("x_size"), py::arg("y_size"),
           py::arg("height_scale"), py::arg("height_offset"), py::arg("material") = "default",
           py::arg("collision_group") = 1, py::arg("collision_mask") = CollisionGroup(-1),
           py::rv_policy::reference_internal)

      .def("addHeightMap",
           py::overload_cast<double, double, raisim::TerrainProperties &, const std::string &,
                             CollisionGroup, CollisionGroup>(&raisim::World::addHeightMap),
           R"mydelimiter(
	    Add a heightmap into the world.

	    Args:
            x_center (float): the x center of the heightmap in the world.
            y_center (float): the y center of the heightmap in the world.
            terrain_properties (TerrainProperties): the terrain properties.
            material (str): material.
            group (CollisionGroup): collision group.
            mask (CollisionGroup): collision mask.

	    Returns:
	        HeightMap: the heightmap instance.
	    )mydelimiter",
           py::arg("x_center"),
           py::arg("y_center"),
           py::arg("terrain_properties"),
           py::arg("material") = "default",
           py::arg("collision_group") = 1,
           py::arg("collision_mask") = CollisionGroup(-1),
           py::rv_policy::reference_internal)

      .def("addArticulatedSystem",
           py::overload_cast<const std::string &, const std::string &,
                             const std::vector<std::string> &, CollisionGroup, CollisionGroup,
                             ArticulatedSystemOption>(&raisim::World::addArticulatedSystem),
           R"mydelimiter(
	    Add an articulated system in the world.

	    Args:
            urdf_path (str): path to the URDF file.
            res_path (str): path to the resource directory. Leave it empty ('') if it is the urdf file directory.
            joint_order (list[str]): joint order.
            group (CollisionGroup): collision group.
            mask (CollisionGroup): collision mask.
            options (ArticulatedSystemOption): articulated system options.

	    Returns:
	        ArticulatedSystem: the articulated system instance.
	    )mydelimiter",
           py::arg("urdf_path"),
           py::arg("res_path") = "",
           py::arg("joint_order") = std::vector<std::string>(),
           py::arg("collision_group") = 1,
           py::arg("collision_mask") = CollisionGroup(-1),
           py::arg("options") = raisim::ArticulatedSystemOption(),
           py::rv_policy::reference_internal)

      .def("addCompound",
           [](raisim::World &self,
              const std::vector<raisim::Compound::CompoundObjectChild> &children,
              double mass,
              NDArray center_of_mass,
              NDArray inertia,
              CollisionGroup group = 1,
              CollisionGroup mask = CollisionGroup(-1)) {
             // convert np.array to Mat<3,3>
             Mat<3, 3> I = convert_np_to_mat<3, 3>(inertia);
             Vec<3> com = convert_np_to_vec<3>(center_of_mass);

             // return compound object
             return self.addCompound(children, mass, com, I, group, mask);
           },
           R"mydelimiter(
	    Add a compound body in the world.

	    Args:
            children (list[CompoundObjectChild]): list of child object instance.
            mass (float): mass of the compound object.
            center_of_mass(np.array[float[3]]): center of mass of the compound
            inertia (np.array[float[3,3]]): inertia matrix of the object.
            group (CollisionGroup): collision group.
            mask (CollisionGroup): collision mask.

	    Returns:
	        Compound: the compound body instance.
	    )mydelimiter",
           py::arg("children"),
           py::arg("mass"),
           py::arg("center_of_mass"),
           py::arg("inertia"),
           py::arg("collision_group") = 1,
           py::arg("collision_mask") = CollisionGroup(-1),
           py::rv_policy::reference_internal)

      .def("addMesh",
           [](raisim::World &self, const std::string &file_name,
              double mass, NDArray inertia, NDArray com,
              double scale = 1., const std::string &material = "default", CollisionGroup group = 1,
              CollisionGroup mask = CollisionGroup(-1),
              raisim::MeshCollisionMode collision_mode = raisim::MeshCollisionMode::CONVEXIFY) {
             // convert np.array to raisim matrices
             Mat<3, 3> I;
             I = convert_np_to_mat<3, 3>(inertia);
             Vec<3> COM;
             COM = convert_np_to_vec<3>(com);

             // return compound object
             return self.addMesh(file_name, mass, I, COM, scale, material, collision_mode, group, mask);
           },
           R"mydelimiter(
	    Add a mesh in the world.

	    Args:
            file_name (str): full path of the mesh file.
            mass (float): mass of the compound object.
            inertia (np.array[float[3,3]]): inertia matrix of the object.
            com (np.array[float[3,1]]): the location of the center of mass
            material (str): material
            group (CollisionGroup): collision group.
            mask (CollisionGroup): collision mask.
            collision_mode (MeshCollisionMode): collision representation.

	    Returns:
	        Mesh: the mesh instance.
	    )mydelimiter",
           py::arg("file_name"),
           py::arg("mass"),
           py::arg("inertia"),
           py::arg("com"),
           py::arg("scale") = 1.,
           py::arg("material") = "default",
           py::arg("collision_group") = 1,
           py::arg("collision_mask") = CollisionGroup(-1),
           py::arg("collision_mode") = raisim::MeshCollisionMode::CONVEXIFY,
           py::rv_policy::reference_internal)

      .def("addSpatialTendon", &raisim::World::addSpatialTendon,
           py::arg("name"), py::arg("path"), py::arg("properties") = raisim::Tendon::Properties{},
           py::rv_policy::reference_internal)
      .def("addFixedTendon", &raisim::World::addFixedTendon,
           py::arg("name"), py::arg("joints"), py::arg("properties") = raisim::Tendon::Properties{},
           py::rv_policy::reference_internal)
      .def("addTendonCoupling", &raisim::World::addTendonCoupling,
           py::arg("name"), py::arg("first"), py::arg("second").none() = nullptr,
           py::arg("properties") = raisim::TendonCoupling::Properties{}, py::rv_policy::reference_internal)
      .def("getTendon", &raisim::World::getTendon, py::arg("name"), py::rv_policy::reference_internal)
      .def("removeTendon", &raisim::World::removeTendon, py::arg("tendon"))
      .def("removeTendonCoupling", &raisim::World::removeTendonCoupling, py::arg("coupling"))

      .def("getObject", py::overload_cast<const std::string &>(&raisim::World::getObject), R"mydelimiter(
	    Get the specified object instance from its unique name.

	    Args:
            name (str): unique name of the object instance we want to get.

	    Returns:
	        Object, None: the specified object instance. None, if it didn't find the object.
	    )mydelimiter",
           py::arg("name"),
           py::rv_policy::reference_internal)

      .def("getObject", py::overload_cast<std::size_t>(&raisim::World::getObject), R"mydelimiter(
	    Get the specified object instance from its unique name.

	    Args:
            name (str): unique name of the object instance we want to get.

	    Returns:
	        Object, None: the specified object instance. None, if it didn't find the object.
	    )mydelimiter",
           py::arg("world_index"),
           py::rv_policy::reference_internal)

      .def("getConfigurationNumber", &raisim::World::getConfigurationNumber, R"mydelimiter(
	    Get the number of elements that are in the world. The returned number is updated everytime that we add or
	    remove an object from the world.

	    Returns:
	        int: the number of objects in the world.
	    )mydelimiter")

      .def("removeObject", py::overload_cast<raisim::Object *>(&raisim::World::removeObject), R"mydelimiter(
	    Remove dynamically an object from the world.

	    Args:
	        obj (Object): the object to be removed from the world.
	    )mydelimiter",
           py::arg("obj"))

#if RAISIMPY_HAS_ENVIRONMENT
      .def("addEnvironment", [](raisim::World& self, py::type_object type, py::args args, py::kwargs kwargs) {
        if (self.hasEnvironment()) throw std::logic_error("world already has an environment");
        auto handle = type.attr("attach")(py::cast(&self, py::rv_policy::reference), *args, **kwargs);
        if (!self.hasEnvironment()) throw std::logic_error("environment factory did not attach to the world");
        return handle;
      }, "Attach a native environment using its class's attach(world, ...) factory.")
      .def("hasEnvironment", &raisim::World::hasEnvironment)
      .def("removeEnvironment", &raisim::World::removeEnvironment)
#endif
      .def("integrate", &raisim::World::integrate,
           "Advance one physics step, including any attached environment.")

      .def("integrate1", &raisim::World::integrate1, R"mydelimiter(
        It performs:
        1. deletion contacts from previous time step
        2. collision detection
        3. register contacts to each body
        4. calls `preContactSolverUpdate1()` of each object
        Opens a split step. Object, tendon and wire creation/removal is blocked until
        integrate2() completes it or discardPendingStep() cancels it.
        )mydelimiter")

      .def("discardPendingStep", &raisim::World::discardPendingStep, R"mydelimiter(
        Cancel a prepared step without solving, integrating objects, or advancing world time.
        Clears prepared contacts and constraints, invalidating references to them, and allows
        scene edits again. Does nothing if no step is pending. Preparation already performed
        by integrate1(), including waking bodies and advancing projectiles, is not rolled back.
        Start the next step with integrate1() or integrate().
        )mydelimiter")

      .def("integrate2", &raisim::World::integrate2, R"mydelimiter(
        It performs
        1. calls `preContactSolverUpdate2()` of each body
        2. run collision solver
        3. calls `integrate` method of each object
        )mydelimiter")

      .def("integrateNoContactDetection", &raisim::World::integrateNoContactDetection, R"mydelimiter(
        It performs
        1. deletion contacts from previous time step
        2. updates collision objects
        3. calls `preContactSolverUpdate1()` of each object
        It skips contact detection and contact problem construction.
        )mydelimiter")


          // TODO: improve the doc for the below method
      .def("getContactProblem", &raisim::World::getContactProblem, R"mydelimiter(
        Return the list of contacts.
        )mydelimiter")

      .def("getObjList", &raisim::World::getObjList, R"mydelimiter(
        Return the list of object instances that are in the world.

        Returns:
            list[Object]: list of object instances.
        )mydelimiter", py::rv_policy::reference_internal)

      .def("addSegmentationClass", &raisim::World::addSegmentationClass, R"mydelimiter(
        Name a segmentation class, e.g. object.setSegmentationLabel(world.addSegmentationClass("box")).

        Args:
            name (str): class name.

        Returns:
            int: the label of the class (labels start at 1; 0 is unlabeled).
        )mydelimiter",
        py::arg("name"))
      .def("getSegmentationClassLabel", &raisim::World::getSegmentationClassLabel, py::arg("name"))
      .def("getSegmentationClassName", &raisim::World::getSegmentationClassName, py::arg("label"))
      .def("getSegmentationClassNames", &raisim::World::getSegmentationClassNames,
           "Class names indexed by label; unnamed labels hold empty strings.")
      .def("setSegmentationClassName", &raisim::World::setSegmentationClassName,
           py::arg("label"), py::arg("name"))

      .def("updateMaterialProp", &raisim::World::updateMaterialProp, R"mydelimiter(
        Update material property.

        Args:
            prop (MaterialManager): material manager property instance.
        )mydelimiter",
           py::arg("prop"))

      .def("getMaterialPairProperties", &raisim::World::getMaterialPairProperties, py::arg("material1"), py::arg("material2"),
           py::rv_policy::reference_internal)

      .def("setMaterialPairProp",
           py::overload_cast<const std::string &, const std::string &, double, double, double>(&raisim::World::setMaterialPairProp),
           R"mydelimiter(
        Set material pair properties.

        Args:
            material1 (str): first material.
            material2 (str): second material.
            friction (float): coefficient of friction.
            restitution (float): coefficient of restitution.
            threshold (float): restitution threshold.
        )mydelimiter",
           py::arg("material1"),
           py::arg("material2"),
           py::arg("friction"),
           py::arg("restitution"),
           py::arg("threshold"))

      .def("setMaterialPairProp",
           py::overload_cast<const std::string &, const std::string &, double, double, double, double, double>(&raisim::World::setMaterialPairProp),
           R"mydelimiter(
        Set material pair properties.

        Args:
            material1 (str): first material.
            material2 (str): second material.
            friction (float): coefficient of friction.
            restitution (float): coefficient of restitution.
            restitution threshold (float): restitution threshold.
            static friction (float): coefficient of static friction
            static friction velocity threshold (float): If the relative velocity of two contact points is bigger than this value, then the dynamic coefficient of friction is applied. Otherwise, the coefficient of friction is interpolated between the static and dynamic one proportional to the relative velocity.

                )mydelimiter",
                py::arg("material1"),
                py::arg("material2"),
                py::arg("friction"),
                py::arg("restitution"),
                py::arg("restitution_threshold"),
                py::arg("static_friction"),
                py::arg("static_friction_velocity_threshold"))

                .def("setDefaultMaterial", py::overload_cast<double, double, double, double, double>(&raisim::World::setDefaultMaterial), R"mydelimiter(
        Set the default material.

        Args:
            friction (float): coefficient of friction.
            restitution (float): coefficient of restitution.
            restitution threshold (float): restitution threshold.
            static friction (float): coefficient of static friction.
            static friction velocity threshold (float): If the relative velocity of two contact points is bigger than this value, then the dynamic coefficient of friction is applied. Otherwise, the coefficient of friction is interpolated between the static and dynamic one proportional to the relative velocity.
        )mydelimiter",
        py::arg("friction"), py::arg("restitution"), py::arg("threshold"), py::arg("static_friction"), py::arg("static_friction_velocity_threshold"))

        .def("setDefaultMaterial", py::overload_cast<double, double, double>(&raisim::World::setDefaultMaterial), R"mydelimiter(
        Set the default material.

        Args:
            friction (float): coefficient of friction.
            restitution (float): coefficient of restitution.
            restitution threshold (float): restitution threshold.
        )mydelimiter",
        py::arg("friction"), py::arg("restitution"), py::arg("restitution_threshold"))


      .def("getGravity", [](raisim::World &world) {
        Vec<3> gravity = world.getGravity();
        return convert_vec_to_np(gravity);
      }, R"mydelimiter(
        Get the gravity vector from the world.

        Returns:
            np.array[float[3]]: gravity vector.
        )mydelimiter")

      .def("setGravity", [](raisim::World &world, NDArray array) {
        raisim::Vec<3> gravity = convert_np_to_vec<3>(array);
        world.setGravity(gravity);
      }, R"mydelimiter(
        Set the gravity vector in the world.

        Args:
            np.array[float[3]]: gravity vector.
        )mydelimiter", py::arg("gravity"))

      .def("setAmbientFluid", &raisim::World::setAmbientFluid, R"mydelimiter(
        Fill the world with a fluid, such as air (FluidMedium.air()), outside the volumes of liquid.

        Args:
            fluid (FluidMedium): the fluid; a density of zero removes it.
        )mydelimiter", py::arg("fluid"))
      .def("getAmbientFluid", &raisim::World::getAmbientFluid, "Get the fluid outside the volumes of liquid.")
      .def("addFluidVolume", &raisim::World::addFluidVolume, R"mydelimiter(
        Add a body of liquid under a free surface: a pool, a lake, the sea.

        Args:
            volume (FluidVolume): the liquid and where it is.

        Returns:
            int: its index.
        )mydelimiter", py::arg("volume"))
      .def("setFluidVolume", &raisim::World::setFluidVolume, R"mydelimiter(
        Change a volume of liquid, for example its surface height or its current.

        Args:
            index (int): its index.
            volume (FluidVolume): the liquid and where it is.
        )mydelimiter", py::arg("index"), py::arg("volume"))
      .def("getFluidVolumes", &raisim::World::getFluidVolumes, "Get the volumes of liquid.")
      .def("clearFluids", &raisim::World::clearFluids, "Remove every volume of liquid and the ambient fluid.")
      .def("setFluidCoefficients", &raisim::World::setFluidCoefficients, R"mydelimiter(
        Set how fluids act on every collision body of an object.

        Args:
            object (Object): the object.
            coefficients (FluidCoefficients): the coefficients.
        )mydelimiter", py::arg("object"), py::arg("coefficients"))

      .def("setERP",
           &raisim::World::setERP,
           "Set the error reduction parameter (ERP).",
           py::arg("erp"),
           py::arg("erp2") = 0)

      .def("set_contact_solver_parameters",
           &raisim::World::setContactSolverParam,
           R"mydelimiter(
        Set contact solver parameters.

        Args:
            alpha_init (float): alpha init.
            alpha_min (float): alpha minimum.
            alpha_decay (float): alpha decay.
            max_iters (float): maximum number of iterations.
            threshold (float): threshold.
        )mydelimiter",
           py::arg("alpha_init"),
           py::arg("alpha_min"),
           py::arg("alpha_decay"),
           py::arg("max_iters"),
           py::arg("threshold"))

      .def("setContactSolverIterationOrder", &raisim::World::setContactSolverIterationOrder, py::arg("order"))

      .def("setSensorNoiseSeed", &raisim::World::setSensorNoiseSeed)
      .def("getSensorNoiseSeed", &raisim::World::getSensorNoiseSeed)
      .def("getWorldTime", &raisim::World::getWorldTime, R"mydelimiter(
        Return the total integrated time (which is updated at every `integrate2()`` call).

        Returns:
            float: world time.
        )mydelimiter")

      .def("setWorldTime", &raisim::World::setWorldTime, R"mydelimiter(
        Set the world time.

        Args:
            time (float): world time
        )mydelimiter", py::arg("time"))

      .def("getContactSolver", py::overload_cast<>(&raisim::World::getContactSolver), R"mydelimiter(
        Return the bisection contact solver used.

        Returns:
            BisectionContactSolver: contact solver.
        )mydelimiter", py::rv_policy::reference_internal)

      .def("queryProximity",
           [](World& self, const CollisionQueryShape& shape, const Eigen::Vector3d& position,
              double maxDistance, const std::optional<Eigen::Matrix3d>& orientation,
              const CollisionQueryFilter& filter) {
             return self.queryProximity(shape, Vec<3>(position), maxDistance,
                                        orientation_or_identity(orientation), filter);
           },
           "Return the nearest collider within maxDistance, or None.",
           py::arg("shape"), py::arg("position"), py::arg("maxDistance"),
           py::arg("orientation") = py::none(),
           py::arg("filter") = CollisionQueryFilter{})
      .def("queryOverlap",
           [](World& self, const CollisionQueryShape& shape, const Eigen::Vector3d& position,
              const std::optional<Eigen::Matrix3d>& orientation, const CollisionQueryFilter& filter) {
             return self.queryOverlap(shape, Vec<3>(position), orientation_or_identity(orientation), filter);
           },
           "Return one hit per overlapping scene collider.",
           py::arg("shape"), py::arg("position"),
           py::arg("orientation") = py::none(),
           py::arg("filter") = CollisionQueryFilter{})
      .def("checkOverlap",
           [](World& self, const CollisionQueryShape& shape, const Eigen::Vector3d& position,
              const std::optional<Eigen::Matrix3d>& orientation, const CollisionQueryFilter& filter) {
             return self.checkOverlap(shape, Vec<3>(position), orientation_or_identity(orientation), filter);
           },
           "Return whether any scene collider overlaps the posed shape.",
           py::arg("shape"), py::arg("position"),
           py::arg("orientation") = py::none(),
           py::arg("filter") = CollisionQueryFilter{})
      .def("sweepShape",
           [](World& self, const CollisionQueryShape& shape, const Eigen::Vector3d& position,
              const Eigen::Vector3d& displacement, const std::optional<Eigen::Matrix3d>& orientation,
              const CollisionQueryFilter& filter) {
             return self.sweepShape(shape, Vec<3>(position), Vec<3>(displacement),
                                    orientation_or_identity(orientation), filter);
           },
           "Return the first hit during a fixed-orientation translation, or None.",
           py::arg("shape"), py::arg("position"), py::arg("displacement"),
           py::arg("orientation") = py::none(),
           py::arg("filter") = CollisionQueryFilter{})
      .def("meshClearance",
           [](raisim::World& self, const Eigen::Vector3d& start, const Eigen::Vector3d& end,
              double radius, double maxClearance, CollisionGroup collisionMask,
              std::optional<Object::Id> ignoredObject) {
             return self.meshClearance(Vec<3>(start), Vec<3>(end), radius, maxClearance,
                                       collisionMask, ignoredObject);
           },
           "Return the nearest rigid triangle-mesh surface hit or None. Equal endpoints query a sphere.",
           py::arg("start"), py::arg("end"), py::arg("radius"), py::arg("maxClearance"),
           py::arg("collisionMask") = CollisionGroup(-1),
           py::arg("ignoredObject") = py::none())
      .def("isMeshWithinClearance",
           [](raisim::World& self, const Eigen::Vector3d& start, const Eigen::Vector3d& end,
              double radius, double maxClearance, CollisionGroup collisionMask,
              std::optional<Object::Id> ignoredObject) {
             return self.isMeshWithinClearance(Vec<3>(start), Vec<3>(end), radius, maxClearance,
                                               collisionMask, ignoredObject);
           },
           "Test whether a rigid triangle-mesh surface is within the inclusive clearance threshold.",
           py::arg("start"), py::arg("end"), py::arg("radius"), py::arg("maxClearance"),
           py::arg("collisionMask") = CollisionGroup(-1),
           py::arg("ignoredObject") = py::none())
      .def("rayTest",
           [](raisim::World &self,
              const Eigen::Ref<const Eigen::Vector3d, Eigen::Unaligned> &start,
              const Eigen::Ref<const Eigen::Vector3d, Eigen::Unaligned> &direction,
              double length,
              bool /*closestOnly*/,
              size_t objectId,
              size_t localId,
              raisim::CollisionGroup collisionMask) -> const raisim::RayCollisionList & {
             return self.rayTest(start, direction, length, objectId, localId, collisionMask);
           },
           R"mydelimiter(
        Returns the internal reference of the ray collision list it
        contains the geoms (position, normal, object world/local id) and the number of intersections

        Args:
            start The start position of the ray.
            direction The direction of the ray.
            length The length of the ray.
            closestOnly Ignored. The current rayTest always stores the first collision.
            objectId ignores collisions with an object with the same objectId and localId
            localId ignores collisions with an object with the same objectId and localId
            collisionMask Collision mask to filter collisions. By default, it records collisions with all collision groups.
            @return A reference to the internal container which contains all ray collisions.
        )mydelimiter", py::arg("start"), py::arg("direction"), py::arg("length"),
        py::arg("closestOnly") = true, py::arg("objectId") = size_t(-10),
        py::arg("localId") = size_t(-10), py::arg("collisionMask") = raisim::CollisionGroup(-1),
        py::rv_policy::reference_internal)
      .def("addExplosion",
           [](raisim::World& self, const NDArray& position, const raisim::ExplosionProperties& properties) {
             return self.addExplosion(convert_np_to_vec<3>(position), properties);
           },
           R"mydelimiter(
        Set off an explosion at the current world time. Its blast wave pushes every dynamic body it reaches
        during the following steps: each patch of a body's collision geometry takes the pressure of the wave
        when the shock arrives there, surfaces facing the charge also take the reflected pressure and the blast
        wind, and bodies hidden behind others are spared both. A requested crater is dug at once.

        Args:
            position (np.array[float[3]]): position of the charge in the world frame (m).
            properties (ExplosionProperties): the charge and what it affects.

        Returns:
            int: identifier of the explosion.
        )mydelimiter", py::arg("position"), py::arg("properties") = raisim::ExplosionProperties())
      .def("getExplosions", [](const raisim::World& self) { return self.getExplosions(); },
           "Copies of the explosions set off most recently, oldest first: at most the last 256 and every one whose "
           "blast still spreads; identifiers increase.")
      .def("addProjectile",
           [](raisim::World& self, const NDArray& position, const NDArray& velocity,
              const raisim::ProjectileProperties& properties) {
             return self.addProjectile(convert_np_to_vec<3>(position), convert_np_to_vec<3>(velocity), properties);
           },
           R"mydelimiter(
        Launch a projectile at the current world time. Each step moves it under gravity and air drag and
        sweeps its path with a ray, so it cannot pass through a body. At the first body on its path it
        detonates or stops, handing its momentum to a dynamic body it hits; a time fuse detonates it in flight.

        Args:
            position (np.array[float[3]]): launch position in the world frame (m).
            velocity (np.array[float[3]]): launch velocity in the world frame (m/s).
            properties (ProjectileProperties): what the projectile is and does.

        Returns:
            int: identifier of the projectile.
        )mydelimiter", py::arg("position"), py::arg("velocity"), py::arg("properties") = raisim::ProjectileProperties())
      .def("removeProjectile", &raisim::World::removeProjectile, py::arg("id"),
           "Remove a projectile in flight; returns whether it was in flight.")
      .def("getProjectiles", [](const raisim::World& self) { return self.getProjectiles(); },
           "Copies of the projectiles in flight.")
      .def("getProjectileHits", [](const raisim::World& self) { return self.getProjectileHits(); },
           "Copies of the most recent projectile hits (at most 256), oldest first; identifiers increase.")
      .def("getProjectileLaunches", [](const raisim::World& self) { return self.getProjectileLaunches(); },
           "Copies of the projectiles launched most recently, as launched (at most 256), oldest first, whatever "
           "became of them.")
      .def("getTendons", [](raisim::World& self) {
        std::vector<raisim::Tendon*> result;
        for (const auto& tendon : self.getTendons()) result.push_back(tendon.get());
        return result;
      }, py::rv_policy::reference_internal)
      .def("getTendonCouplings", [](raisim::World& self) {
        std::vector<raisim::TendonCoupling*> result;
        for (const auto& coupling : self.getTendonCouplings()) result.push_back(coupling.get());
        return result;
      }, py::rv_policy::reference_internal)
      .def("lockMutex", &raisim::World::lockMutex, py::call_guard<py::gil_scoped_release>())
      .def("unlockMutex", &raisim::World::unlockMutex)
      .def("lock", &raisim::World::lock, py::call_guard<py::gil_scoped_release>())
      .def("unlock", &raisim::World::unlock)
      .def("updateSelfCollisionCache", &raisim::World::updateSelfCollisionCache)
      ;
#if RAISIMPY_HAS_SHARED_RESOURCES
  py::class_<ArticulatedSystemResource>(m, "ArticulatedSystemResource")
      .def_static("load", &ArticulatedSystemResource::load, py::arg("urdf_path"),
                  py::arg("res_path") = "", py::arg("joint_order") = std::vector<std::string>{},
                  py::arg("options") = ArticulatedSystemOption{});
  py::class_<HeightMapResource>(m, "HeightMapResource")
      .def_static("load", &HeightMapResource::load, py::arg("filename"),
                  py::arg("x_center"), py::arg("y_center"))
      .def_static("loadPng", &HeightMapResource::loadPng, py::arg("filename"),
                  py::arg("x_center"), py::arg("y_center"), py::arg("x_size"), py::arg("y_size"),
                  py::arg("height_scale"), py::arg("height_offset"))
      .def_static("fromSamples", &HeightMapResource::fromSamples, py::arg("x_samples"),
                  py::arg("y_samples"), py::arg("x_size"), py::arg("y_size"), py::arg("x_center"),
                  py::arg("y_center"), py::arg("heights"))
      .def_static("generate", &HeightMapResource::generate, py::arg("x_center"),
                  py::arg("y_center"), py::arg("terrain_properties"));
  py::class_<MeshResource>(m, "MeshResource")
      .def_static("load", [](const std::string& filename, double scale, MeshCollisionMode mode) {
        return MeshResource::load(filename, scale, mode);
      }, py::arg("file_name"), py::arg("scale") = 1.0,
         py::arg("collision_mode") = MeshCollisionMode::CONVEXIFY)
      .def_static("fromTriangles", [](std::vector<float> vertices, const py::sequence& indices,
                                      MeshCollisionMode mode) {
        std::vector<std::uint32_t> triangles;
        triangles.reserve(py::len(indices));
        for (py::handle item : indices) {
          py::object exact = py::steal(PyNumber_Index(item.ptr()));
          if (!exact.is_valid()) PyErr_Clear();
          std::int64_t index = -1;
          if (!exact.is_valid() || !py::try_cast<std::int64_t>(exact, index) || index < 0 ||
              index > std::int64_t(std::numeric_limits<std::uint32_t>::max()))
            throw std::runtime_error("MeshResource.fromTriangles: a vertex index is not an integer in [0, 2^32)");
          triangles.push_back(std::uint32_t(index));
        }
        raisim::ScopedRaiSimFatalCallback fatal(
            [] { throw std::runtime_error("MeshResource.fromTriangles rejected its arguments; see the RaiSim error above."); });
        return MeshResource::fromTriangles(std::move(vertices), std::move(triangles), mode);
      }, py::arg("vertices"), py::arg("indices"),
         py::arg("collision_mode") = MeshCollisionMode::ORIGINAL_MESH,
         "Mesh from triangles in memory: flat xyz vertices (m) and three vertex indices per triangle. Buffers that "
         "are not whole triangles, indices outside the vertices and vertices that are not finite raise RuntimeError.");

  world
      .def("addArticulatedSystem",
           py::overload_cast<const ArticulatedSystemResource&, CollisionGroup, CollisionGroup>(
               &World::addArticulatedSystem),
           py::arg("resource"), py::arg("collision_group") = 1,
           py::arg("collision_mask") = CollisionGroup(-1), py::rv_policy::reference_internal)
      .def("addHeightMap",
           py::overload_cast<const HeightMapResource&, const std::string&, CollisionGroup, CollisionGroup>(
               &World::addHeightMap),
           py::arg("resource"), py::arg("material") = "default",
           py::arg("collision_group") = RAISIM_STATIC_COLLISION_GROUP,
           py::arg("collision_mask") = CollisionGroup(-1), py::rv_policy::reference_internal)
      .def("addMesh",
           py::overload_cast<const MeshResource&, double, const std::string&, CollisionGroup, CollisionGroup>(
               &World::addMesh),
           py::arg("resource"), py::arg("mass"), py::arg("material") = "",
           py::arg("collision_group") = 1, py::arg("collision_mask") = CollisionGroup(-1),
           py::rv_policy::reference_internal)
      .def("addMesh",
           [](World& self, const MeshResource& resource, double mass, NDArray inertia, NDArray com,
              const std::string& material, CollisionGroup group, CollisionGroup mask) {
             return self.addMesh(resource, mass, convert_np_to_mat<3, 3>(inertia),
                                 convert_np_to_vec<3>(com), material, group, mask);
           },
           py::arg("resource"), py::arg("mass"), py::arg("inertia"), py::arg("com"),
           py::arg("material") = "", py::arg("collision_group") = 1,
           py::arg("collision_mask") = CollisionGroup(-1), py::rv_policy::reference_internal);
#endif
  bindContactMaterials(world);
  init_world_extensions(m, world);
  init_particle_world(world);

  py::class_<RayCollisionItem>(m, "RayCollisionItem")
      .def("getPosition", &RayCollisionItem::getPosition)
      .def("getNormal", &RayCollisionItem::getNormal,
           "World-frame unit normal of the surface hit, pointing toward the side the ray came from.")
      .def("getObject", &RayCollisionItem::getObject, py::rv_policy::reference_internal)
      .def("getCollisionBody", &RayCollisionItem::getCollisionBody, py::rv_policy::reference_internal);

  py::class_<RayCollisionList>(m, "RayCollisionList")
      .def("size", &RayCollisionList::size)
      .def("__len__", &RayCollisionList::size)
      .def("setSize", &RayCollisionList::setSize, py::arg("size"))
      .def("resize", &RayCollisionList::resize, py::arg("size"))
      .def("reserve", &RayCollisionList::reserve, py::arg("size"))
      .def("at", [](RayCollisionList& self, size_t idx) -> RayCollisionItem& {
        return self[idx];
      }, py::rv_policy::reference_internal, py::arg("idx"))
      .def("__getitem__", [](RayCollisionList& self, size_t idx) -> RayCollisionItem& {
        return self[idx];
      }, py::rv_policy::reference_internal);
}

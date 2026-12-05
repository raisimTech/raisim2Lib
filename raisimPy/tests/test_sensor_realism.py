"""Sensor realism, ground truth and capture-latency bindings (CPU only, no OpenGL)."""
import gc
import math
import os
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np
import raisimpy as r

HALF_PI = 1.5707963267948966
CAMERA = ("<camera horizontal_fov='1.2'><image width='8' height='6'/>"
          "<clip near='0.1' far='10'/>{extra}</camera>")


def camera_sensor(name, kind, extra="", attributes="", data=""):
    return (f"<sensor name='{name}' type='{kind}' update_rate='100' {attributes}>{data}"
            f"<origin rpy='0 {HALF_PI} 0'/>" + CAMERA.format(extra=extra) + "</sensor>")


def mount_urdf():
    """A fixed link 3 m above the origin with downward-looking sensors of 8 x 6 pixels."""
    sensors = "".join([
        camera_sensor("depth", "depth", attributes="latency='0.02'", data="<data type='coordinates'/>"),
        camera_sensor("stereo", "depth", data="<data type='coordinates'/>",
                      extra="<depth_model type='active_stereo' preset='realsense_d435' "
                            "subpixel_noise_std='0'/>"),
        camera_sensor("rgb", "rgb"),
        camera_sensor("seg", "segmentation", extra="<segmentation type='instance'/>"),
        camera_sensor("normal", "normal", extra="<normal frame='world'/>"),
        camera_sensor("flow", "optical_flow"),
        "<sensor name='lidar' type='spinning_lidar' update_rate='10'><origin rpy='0 0 0'/>"
        "<model name='test'/><yaw samples='16'/>"
        "<pitch samples='4' min_angle='-1.2' max_angle='-0.6'/>"
        "<spin direction='counter-clockwise' rate='10'/><range min='0.1' max='20'/></sensor>",
    ])
    return ("<robot name='mount'><link name='world'/><link name='mount'><inertial><mass value='1'/>"
            "<inertia ixx='0.1' iyy='0.1' izz='0.1' ixy='0' ixz='0' iyz='0'/></inertial>"
            f"{sensors}</link><joint name='fixed' type='fixed'><origin xyz='0 0 3'/>"
            "<parent link='world'/><child link='mount'/></joint></robot>")


def material(nir=0.5, transmission=0., specularity=0., retroreflectivity=0.):
    properties = r.SensorMaterialProperties()
    properties.nirReflectance = nir
    properties.transmission = transmission
    properties.specularity = specularity
    properties.retroreflectivity = retroreflectivity
    return properties


class SensorRealismTest(unittest.TestCase):
    def setUp(self):
        key = os.environ.get("RAISIM_ACTIVATION_KEY")
        if key:
            r.World.setActivationKey(key)

    def make_world(self):
        world = r.World()
        world.setTimeStep(0.005)
        ground = world.addGround(0., "floor")
        mount = world.addArticulatedSystem(mount_urdf())
        return world, ground, mount.getSensorSet("mount")

    def test_lens_models(self):
        self.assertEqual(r.parseCameraLensModelName("RadTan"),
                         (r.CameraProjectionType.PINHOLE, r.CameraDistortionModel.PLUMB_BOB))
        self.assertEqual(r.parseCameraLensModelName("kannala_brandt"),
                         (r.CameraProjectionType.FISHEYE_EQUIDISTANT, r.CameraDistortionModel.NONE))
        self.assertIsNone(r.parseCameraLensModelName("not_a_lens"))

        distortion = r.CameraPinholeDistortion()
        self.assertTrue(distortion.isIdentity())
        distortion.setOpenCvCoefficients([0.1, -0.02, 0.001, 0.002, 0.003, 0.01, 0.0, 0.0])
        self.assertEqual(distortion.model, r.CameraDistortionModel.RATIONAL_POLYNOMIAL)
        self.assertEqual(len(distortion.openCvCoefficients()), 14)
        self.assertAlmostEqual(distortion.openCvCoefficients()[5], 0.01)
        with self.assertRaises(RuntimeError):
            distortion.setOpenCvCoefficients([0.1, 0.2, 0.3])
        self.assertAlmostEqual(distortion.k1, 0.1)

        xd, yd = r.distortNormalizedPoint(distortion, 0.1, -0.2)
        self.assertNotAlmostEqual(xd, 0.1)
        x, y = r.undistortNormalizedPoint(distortion, xd, yd)
        self.assertAlmostEqual(x, 0.1, places=9)
        self.assertAlmostEqual(y, -0.2, places=9)
        x, y = r.undistortNormalizedPoint(distortion, xd, yd, guess=(0.09, -0.19))
        self.assertAlmostEqual(x, 0.1, places=9)

        fisheye = r.CameraFisheyeDistortion()
        self.assertAlmostEqual(r.undistortFisheyeAngle(fisheye, 0.7), 0.7, places=12)

        lens = r.CameraLensModel()
        lens.setOpenCvPinhole(50., 52., 31.5, 23.5, [0.1, -0.05, 0.001, 0.002, 0.01])
        self.assertEqual(lens.distortion.model, r.CameraDistortionModel.PLUMB_BOB)
        self.assertFalse(lens.isIdealPinhole())
        np.testing.assert_allclose(r.cameraDistortionCoefficients(lens),
                                   [0.1, -0.05, 0.001, 0.002, 0.01])
        intrinsics = r.resolveCameraIntrinsics(lens, 64, 48, 1.2)
        self.assertEqual(intrinsics.fx, 50.)
        ray = r.cameraPixelToRay(lens, intrinsics, 10.25, 30.5)
        self.assertAlmostEqual(float(np.linalg.norm(ray)), 1., places=12)
        u, v = r.cameraRayToPixel(lens, intrinsics, ray.tolist())
        self.assertAlmostEqual(u, 10.25, places=6)
        self.assertAlmostEqual(v, 30.5, places=6)
        self.assertIsNone(r.cameraRayToPixel(lens, intrinsics, [0., 0., -1.]))
        inverse = r.CameraLensInverse(lens)
        np.testing.assert_array_equal(inverse.pixelToRay(intrinsics, 10.25, 30.5), ray)
        self.assertEqual(inverse.rayToPixel(intrinsics, ray.tolist()), (u, v))
        xd, yd = r.distortNormalizedPoint(lens.distortion, 0.1, -0.2)
        self.assertEqual(inverse.undistort(xd, yd), r.undistortNormalizedPoint(lens.distortion, xd, yd))
        self.assertIsNone(inverse.rayToPixel(intrinsics, [0., 0., -1.]))
        self.assertGreater(inverse.foldLimit(), 0.)
        folding = r.CameraLensModel()
        folding.setOpenCvPinhole(50., 50., 32., 24., [-0.5, 0., 0., 0., 0.])
        folded = r.CameraLensInverse(folding)
        self.assertAlmostEqual(folded.foldLimit(), 2. / 3., places=4)
        self.assertIsNone(folded.rayToPixel(intrinsics, [1., 0., 1.]))
        with self.assertRaises(ValueError):
            lens.setOpenCvPinhole(50., 52., 31.5, 23.5, [0.1, 0.2, 0.3])
        self.assertEqual(lens.intrinsics.fx, 50.)

        lens.setModel("kannala_brandt")
        self.assertTrue(lens.isFisheye())
        self.assertEqual(lens.distortionModel(), "equidistant")
        with self.assertRaises(RuntimeError):
            lens.setModel("not_a_lens")
        self.assertTrue(lens.isFisheye())
        self.assertAlmostEqual(r.fisheyeMaxRayAngle(1.0), 0.5)
        self.assertAlmostEqual(r.fisheyeMaxRayAngle(4.0), 1.562069680534925)

    def test_sensor_models(self):
        shutter = r.CameraShutter()
        self.assertEqual(shutter.type, r.CameraShutter.Type.GLOBAL)
        self.assertFalse(shutter.isRolling())
        shutter.type = r.CameraShutter.Type.ROLLING
        shutter.readoutTime = 0.01
        self.assertTrue(shutter.isRolling())
        self.assertAlmostEqual(shutter.pixelTimeOffset(0, 9, 4, 10), 0.01)
        shutter.readoutDirection = r.CameraShutter.ReadoutDirection.BOTTOM_TO_TOP
        self.assertAlmostEqual(shutter.pixelTimeOffset(0, 9, 4, 10), 0.)
        self.assertEqual(r.CameraShutter.parseType("rolling"), r.CameraShutter.Type.ROLLING)
        self.assertIsNone(r.CameraShutter.parseType("sideways"))
        self.assertEqual(r.CameraShutter.parseReadoutDirection("left_to_right"),
                         r.CameraShutter.ReadoutDirection.LEFT_TO_RIGHT)

        default = r.SensorMaterialProperties()
        self.assertTrue(default.isValid())
        self.assertAlmostEqual(default.effectiveReflectance(0.5, 0.035), 0.5)
        glass = material(transmission=0.9)
        self.assertTrue(glass.passesThrough(0.5, 0.035))
        self.assertFalse(glass.passesThrough(0., 0.035))
        mirror = material(specularity=0.9)
        self.assertTrue(mirror.blocksWithoutReturn(0.5, 0.035))
        self.assertFalse(material(nir=2.).isValid())

        detection = r.SensorReturnDetection()
        self.assertTrue(detection.isValid())
        self.assertEqual(detection.detectionProbability(0.1, 10.), 1.)
        self.assertEqual(detection.detectionProbability(0.0, 10.), 0.)
        detection.detectionSoftness = 0.5
        self.assertAlmostEqual(detection.detectionProbability(0.1, 10.), 0.9, places=12)

        self.assertEqual(r.lidarReflectivityByte(0.5), 50)
        self.assertEqual(r.lidarReflectivityByte(0.), 1)
        self.assertEqual(r.lidarReflectivityByte(864.), 255)
        self.assertEqual(r.lidarReflectivityByte(2.), round(100 + 155 / math.log2(864.)))

        def sample_with_temporary_material():
            return r.SensorSurfaceSample(0.25, material(nir=0.7))

        sample = sample_with_temporary_material()
        gc.collect()
        self.assertAlmostEqual(sample.material.nirReflectance, 0.7)
        sample.material = material(nir=0.3)
        gc.collect()
        self.assertAlmostEqual(sample.material.nirReflectance, 0.3)
        self.assertAlmostEqual(sample.cosIncidence, 0.25)
        self.assertIsNone(r.SensorSurfaceSample().material)

    def test_property_fields(self):
        for properties in (r.RGBCameraProperties(), r.DepthCameraProperties(),
                           r.SegmentationCameraProperties(), r.NormalCameraProperties(),
                           r.OpticalFlowCameraProperties()):
            self.assertEqual(properties.shutter.type, r.CameraShutter.Type.GLOBAL)
            self.assertEqual(properties.latency, 0.)
            properties.latencyJitter = 0.01
            self.assertEqual(properties.latencyJitter, 0.01)
            properties.shutter.readoutTime = 0.02
            self.assertEqual(properties.shutter.readoutTime, 0.02)
            properties.lens.distortion.k1 = 0.1
            self.assertEqual(properties.lens.distortion.k1, 0.1)

        d435 = r.DepthCameraProperties.realSenseD435()
        self.assertEqual((d435.width, d435.height), (848, 480))
        self.assertEqual(d435.depthModel, r.DepthCameraDepthModel.ACTIVE_STEREO)
        self.assertAlmostEqual(d435.activeStereo.baseline, 0.05)
        d435.activeStereo.detection.minReflectance = 0.2
        self.assertAlmostEqual(d435.activeStereo.detection.minReflectance, 0.2)
        d415 = r.DepthCameraProperties.realSenseD415()
        self.assertEqual(d415.width, 1280)
        self.assertEqual(d415.shutter.type, r.CameraShutter.Type.ROLLING)
        self.assertEqual(r.DepthCameraProperties.stringToDepthModel("Active_Stereo"),
                         r.DepthCameraDepthModel.ACTIVE_STEREO)
        with self.assertRaises(RuntimeError):
            r.DepthCameraProperties.stringToDepthModel("bogus")

        lidar = r.SpinningLidarProperties()
        self.assertEqual(lidar.returnModel, r.SpinningLidarReturnModel.IDEAL)
        self.assertEqual(lidar.latency, 0.)
        self.assertTrue(lidar.detection.isValid())
        self.assertEqual(r.SpinningLidarProperties.stringToReturnModel("Reflectance"),
                         r.SpinningLidarReturnModel.REFLECTANCE)
        with self.assertRaises(RuntimeError):
            r.SpinningLidarProperties.stringToReturnModel("bogus")
        self.assertEqual(r.NormalCameraProperties.stringToFrame("camera"), r.NormalCameraFrame.CAMERA)
        self.assertNotEqual(r.SensorType.NORMAL, r.SensorType.OPTICAL_FLOW)

    def test_depth_capture_latency(self):
        world, _, sensors = self.make_world()
        depth = sensors.getSensor("depth")
        self.assertIsInstance(depth, r.DepthCamera)
        self.assertTrue(depth.capturesDelayed())
        self.assertAlmostEqual(depth.getProperties().latency, 0.02)
        self.assertIsNone(depth.getReturnStrengthArray())
        self.assertIsNone(depth.getCaptureReturnStrengthArray())

        image = np.full((6, 8), 1.5, dtype=np.float32)
        depth.setCaptureDepthArray(image)
        np.testing.assert_array_equal(depth.getCaptureDepthArray(), image)
        with self.assertRaises(ValueError):
            depth.setCaptureDepthArray(np.zeros(5, dtype=np.float32))
        with self.assertRaises(ValueError):
            depth.commitCapture(float("nan"))
        depth.commitCapture(world.getWorldTime())
        self.assertEqual(depth.getPendingCaptureCount(), 1)
        self.assertEqual(depth.getAcquisitionTimeStamp(), 0.)
        self.assertLess(depth.getUpdateTimeStamp(), 0.)
        self.assertEqual(depth.getCapture3DPoints().shape, (48, 3))

        for _ in range(5):
            world.integrate()
        self.assertEqual(depth.getPendingCaptureCount(), 0)
        self.assertEqual(depth.getDroppedCaptureCount(), 0)
        np.testing.assert_array_equal(np.asarray(depth.getDepthArray(), dtype=np.float32), image.ravel())
        self.assertEqual(depth.getUpdateTimeStamp(), 0.)
        self.assertGreaterEqual(depth.getDeliveryTimeStamp(), 0.02 - 1e-9)

    def test_rgb_and_segmentation_captures(self):
        world, _, sensors = self.make_world()
        rgb = sensors.getSensor("rgb")
        self.assertFalse(rgb.capturesDelayed())
        self.assertEqual(len(rgb.getCaptureImageBuffer()), 8 * 6 * 4)
        image = bytes(i % 251 for i in range(8 * 6 * 4))
        rgb.setCaptureImageBuffer(image)
        rgb.commitCapture(0.5)
        self.assertEqual(rgb.getImageBuffer(), image)
        self.assertEqual(rgb.getDeliveryTimeStamp(), 0.5)
        with self.assertRaises(ValueError):
            rgb.setCaptureImageBuffer(b"123")

        seg = sensors.getSensor("seg")
        self.assertEqual(seg.getCaptureObjectImage().shape, (6, 8))
        self.assertIsNone(seg.getCaptureLabelImage())
        objects = np.full((6, 8), -1, dtype=np.int32)
        objects[1:3, 2:5] = 3
        seg.setCaptureObjectImage(objects)
        seg.setCaptureBodyImage(np.zeros((6, 8), dtype=np.int32))
        with self.assertRaises(ValueError):
            seg.setCaptureLabelImage(np.zeros((6, 8), dtype=np.int32))
        seg.commitCapture(world.getWorldTime())
        seg.resetNoise()
        np.testing.assert_array_equal(seg.getObjectImage(), objects)

        boxes = r.computeBoundingBoxes2D(seg)
        self.assertEqual(len(boxes), 1)
        box = boxes[0]
        self.assertEqual((box.objectId, box.bodyId, box.label), (3, 0, -1))
        self.assertEqual((box.xMin, box.yMin, box.xMax, box.yMax), (2, 1, 5, 3))
        self.assertEqual(box.visiblePixels, 6)
        self.assertTrue(math.isnan(box.looseXMin))
        self.assertEqual(box.occlusionRatio, -1.)

        labels = np.full((6, 8), 4, dtype=np.int32)
        raw = r.computeBoundingBoxes2D(objects, np.zeros((6, 8), dtype=np.int32), labels)
        self.assertEqual(raw[0].label, 4)
        with self.assertRaises(ValueError):
            r.computeBoundingBoxes2D(objects, np.zeros((5, 8), dtype=np.int32))

        image = r.makeCocoImage(seg, 1, "frame.png")
        self.assertEqual((image.width, image.height, len(image.boxes), len(image.masks)), (8, 6, 1, 1))
        category = r.CocoCategory()
        category.id = -1
        category.name = "unlabeled"
        text = r.cocoDetectionJson([image], [category])
        self.assertIn('"annotations"', text)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "coco.json")
            r.writeCocoDetectionJson(path, [image], [category])
            images, categories = r.readCocoDetectionJson(path)
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0].fileName, "frame.png")
        self.assertEqual((images[0].boxes[0].xMin, images[0].boxes[0].yMax), (2, 3))
        self.assertEqual(categories[0].name, "unlabeled")

    def test_active_stereo_return_strength(self):
        world, _, sensors = self.make_world()
        world.setSensorMaterial("floor", material(nir=0.2))
        stereo = sensors.getSensor("stereo")
        self.assertEqual(stereo.getProperties().depthModel, r.DepthCameraDepthModel.ACTIVE_STEREO)
        self.assertEqual(stereo.getProperties().activeStereo.subpixelNoiseStd, 0.)
        stereo.update(world)
        strength = stereo.getReturnStrengthArray()
        self.assertEqual(strength.shape, (6, 8))
        self.assertEqual(strength.dtype, np.float32)
        self.assertAlmostEqual(float(strength[3, 4]), 0.2, delta=0.02)
        self.assertEqual(stereo.getCaptureReturnStrengthArray().shape, (6, 8))
        stereo.setCaptureReturnStrengthArray(np.full((6, 8), 0.1, dtype=np.float32))
        self.assertAlmostEqual(float(stereo.getCaptureReturnStrengthArray()[0, 0]), 0.1, places=6)

    def test_normal_and_flow_cameras(self):
        world, _, sensors = self.make_world()
        normal = sensors.getSensor("normal")
        self.assertIsInstance(normal, r.NormalCamera)
        self.assertEqual(normal.getType(), r.SensorType.NORMAL)
        self.assertEqual(normal.getProperties().frame, r.NormalCameraFrame.WORLD)
        normal.update(world)
        normals = normal.getNormalArray()
        self.assertEqual(normals.shape, (6, 8, 3))
        np.testing.assert_allclose(normals.reshape(-1, 3), np.tile([0., 0., 1.], (48, 1)), atol=1e-6)
        properties = normal.getProperties()
        properties.frame = r.NormalCameraFrame.CAMERA
        normal.setProperties(properties)
        normal.update(world)
        self.assertAlmostEqual(float(normal.getNormalArray()[3, 4, 2]), -1., delta=0.05)
        bad = normal.getProperties()
        bad.width = 0
        with self.assertRaises(RuntimeError):
            normal.setProperties(bad)
        self.assertEqual(normal.getProperties().width, 8)
        normal.setCaptureNormalArray(np.zeros((6, 8, 3), dtype=np.float32))
        normal.commitCapture(world.getWorldTime())
        self.assertFalse(normal.getNormalArray().any())
        self.assertEqual(normal.getRayDirections().shape, (48, 3))
        normal.resetNoise()

        flow = sensors.getSensor("flow")
        self.assertIsInstance(flow, r.OpticalFlowCamera)
        self.assertEqual(flow.getType(), r.SensorType.OPTICAL_FLOW)
        self.assertFalse(flow.hasHistory())
        flow.update(world)
        self.assertTrue(flow.hasHistory())
        self.assertFalse((flow.getMaskArray() & r.OpticalFlowCamera.HAS_HISTORY).any())
        world.integrate()
        flow.update(world)
        valid = (r.OpticalFlowCamera.HIT | r.OpticalFlowCamera.HAS_HISTORY |
                 r.OpticalFlowCamera.IN_FRAME | r.OpticalFlowCamera.VISIBLE)
        self.assertEqual(flow.getFlowArray().shape, (6, 8, 2))
        self.assertEqual(flow.getMaskArray().dtype, np.uint8)
        self.assertTrue((flow.getMaskArray() == valid).all())
        np.testing.assert_allclose(flow.getFlowArray(), 0., atol=1e-4)
        flow.resetHistory()
        self.assertFalse(flow.hasHistory())
        flow.setCaptureFlowArray(np.ones((6, 8, 2), dtype=np.float32))
        flow.setCaptureMaskArray(np.full((6, 8), valid, dtype=np.uint8))
        flow.commitCapture(world.getWorldTime())
        np.testing.assert_array_equal(flow.getFlowArray(), np.ones((6, 8, 2), dtype=np.float32))
        with self.assertRaises(ValueError):
            flow.setFlowArray(np.zeros((6, 8), dtype=np.float32))

    def test_sensor_materials_and_rays(self):
        world = r.World()
        ground = world.addGround(0., "floor")
        box = world.addBox(1., 1., 0.2, 1., "glass")
        box.setPosition(0., 0., 1.)
        world.setSensorMaterial("floor", material(nir=0.3))
        world.setSensorMaterial("glass", material(transmission=0.9))
        with self.assertRaises(RuntimeError):
            world.setSensorMaterial("bad", material(nir=2.))
        self.assertEqual([name for name, _ in world.getSensorMaterials()], ["floor", "glass"])
        self.assertAlmostEqual(world.getSensorMaterial("glass").transmission, 0.9)
        self.assertAlmostEqual(world.getSensorMaterial("unknown").nirReflectance, 0.5)
        self.assertAlmostEqual(world.getSensorMaterialOfBody(box, 0).transmission, 0.9)
        bodies = world.getBodySensorMaterials()
        self.assertEqual([body.object.getIndexInWorld() for body in bodies],
                         [ground.getIndexInWorld(), box.getIndexInWorld()])
        self.assertEqual([body.localIdx for body in bodies], [0, 0])
        self.assertAlmostEqual(bodies[0].material.nirReflectance, 0.3)
        self.assertAlmostEqual(bodies[1].material.transmission, 0.9)
        straight = world.rayTest(np.array([0., 0., 3.]), np.array([0., 0., -1.]), 10.)
        self.assertAlmostEqual(world.getSensorMaterialOfHit(straight[0]).transmission, 0.9)

        start = np.array([-1., 0., 3.])
        direction = np.array([0.5, 0., -1.])
        hit = world.rayTestSensor(start, direction, 10., 0.035)
        self.assertIsNotNone(hit)
        self.assertEqual(hit.object.getIndexInWorld(), ground.getIndexInWorld())
        np.testing.assert_allclose(hit.position, [0.5, 0., 0.], atol=1e-7)
        self.assertAlmostEqual(hit.distance, 3. * math.sqrt(1.25), places=6)
        self.assertAlmostEqual(hit.cosIncidence, 1. / math.sqrt(1.25), places=6)
        self.assertAlmostEqual(hit.material.nirReflectance, 0.3)
        self.assertTrue(hit.returns)
        self.assertIsNone(world.rayTestSensor(start, direction, 1., 0.035))

        world.setSensorMaterial("glass", material(specularity=0.9))
        mirror = world.rayTestSensor(start, direction, 10., 0.035)
        self.assertEqual(mirror.object.getIndexInWorld(), box.getIndexInWorld())
        self.assertFalse(mirror.returns)
        self.assertTrue(world.removeSensorMaterial("glass"))
        self.assertFalse(world.removeSensorMaterial("glass"))

        bodies = world.getRayCastBodies()
        floors = [body for body in bodies if body.object.getIndexInWorld() == ground.getIndexInWorld()]
        self.assertEqual(len(floors), 1)
        self.assertAlmostEqual(floors[0].sensorMaterial.nirReflectance, 0.3)
        self.assertEqual(floors[0].rotation.shape, (3, 3))

        rotation, position = np.eye(3), np.array([0., 0., 3.])
        scan = world.rayTestLidar(rotation, position, 0., 0.4, 4, -1.2, 0.2, 3, 0.1, 20.)
        self.assertEqual(scan.shape, (12, 3))
        np.testing.assert_allclose(scan[:, 2], -3., atol=1e-6)
        points, samples = world.rayTestLidar(rotation, position, 0., 0.4, 4, -1.2, 0.2, 3, 0.1, 20.,
                                             glintAngle=0.035)
        np.testing.assert_allclose(points, scan, atol=1e-6)
        self.assertEqual(len(samples), 12)
        self.assertIs(samples[0].material, samples[1].material)
        del world
        gc.collect()
        self.assertAlmostEqual(samples[0].material.nirReflectance, 0.3)
        self.assertTrue(all(0. < sample.cosIncidence <= 1. for sample in samples))
        sample = samples[5]
        del samples
        gc.collect()
        self.assertAlmostEqual(sample.material.nirReflectance, 0.3)

    def test_sources_use_public_nanobind_api(self):
        # raisim's testPythonSensors compiles src/ with pip's nanobind 3, whose detail namespace differs
        # from the bundled nanobind 2: py::detail::keep_alive broke that build.
        src = Path(__file__).resolve().parents[1] / "src"
        internal = [f"{path.name}:{number}" for path in sorted(src.glob("*.cpp"))
                    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
                    if re.search(r"\b(py|nb|nanobind)::detail::", line)]
        self.assertEqual(internal, [])

    def test_lidar_returns(self):
        world, _, sensors = self.make_world()
        world.setSensorMaterial("floor", material(nir=0.2))
        lidar = sensors.getSensor("lidar")
        lidar.setMeasurementSource(r.SensorMeasurementSource.MANUAL)
        properties = lidar.getProperties()
        properties.returnModel = r.SpinningLidarReturnModel.REFLECTANCE
        lidar.setProperties(properties)
        for _ in range(20):
            world.integrate()
        lidar.update(world)
        scan, reflectivity = lidar.getScan(), lidar.getReflectivity()
        self.assertGreater(len(scan), 0)
        self.assertEqual(reflectivity.dtype, np.uint8)
        self.assertEqual(len(reflectivity), len(scan))
        self.assertTrue((reflectivity == 20).all())

        sweep = lidar.advanceSweep(world.getWorldTime() + 0.05)
        self.assertGreater(sweep.count, 0)
        self.assertIn(sweep.direction, (-1, 1))
        lidar.setCaptureScan(np.array([[1., 0., 0.], [2., 0., 0.]]))
        lidar.applyReturnModel([r.SensorSurfaceSample(1., material(nir=0.9)),
                                r.SensorSurfaceSample(0.5, material(specularity=0.9))])
        lidar.commitCapture(world.getWorldTime() + 0.05)
        self.assertEqual(lidar.getScan().shape, (1, 3))
        np.testing.assert_array_equal(lidar.getReflectivity(), [90])

        lidar.setCaptureScan(np.array([[1., 0., 0.]]))
        lidar.applyReturnModel(np.array([1.]), [material(nir=0.4)])
        lidar.commitCapture(world.getWorldTime() + 0.05)
        np.testing.assert_array_equal(lidar.getReflectivity(), [40])
        with self.assertRaises(ValueError):
            lidar.applyReturnModel([r.SensorSurfaceSample()])
        with self.assertRaises(ValueError):
            lidar.applyReturnModel(np.array([1., 1.]), [material()])
        self.assertEqual(lidar.getPendingCaptureCount(), 0)
        self.assertEqual(lidar.getDroppedCaptureCount(), 0)

    def test_ground_truth_files(self):
        rng = np.random.default_rng(0)
        flow = rng.normal(size=(4, 5, 2)).astype(np.float32)
        normals = rng.normal(size=(4, 5, 3))
        normals = (normals / np.linalg.norm(normals, axis=2, keepdims=True)).astype(np.float32)
        mask = np.zeros((4, 5), dtype=np.uint8)
        mask[1:3, 2:4] = 1
        with tempfile.TemporaryDirectory() as directory:
            r.writeMiddleburyFlow(os.path.join(directory, "a.flo"), flow)
            np.testing.assert_array_equal(r.readMiddleburyFlow(os.path.join(directory, "a.flo")), flow)
            r.writeKittiFlowPng(os.path.join(directory, "a.png"), flow, np.full((4, 5), 7, np.uint8))
            kitti, valid = r.readKittiFlowPng(os.path.join(directory, "a.png"))
            np.testing.assert_allclose(kitti, flow, atol=1. / 64.)
            self.assertTrue((valid == 1).all())
            r.writeNormalPng(os.path.join(directory, "n.png"), normals)
            np.testing.assert_allclose(r.readNormalPng(os.path.join(directory, "n.png")), normals,
                                       atol=1e-4)
            with self.assertRaises(ValueError):
                r.writeNormalPng(os.path.join(directory, "bad.png"), flow)
            with self.assertRaises(RuntimeError):
                r.readMiddleburyFlow(os.path.join(directory, "missing.flo"))

        rle = r.encodeCocoRle(mask)
        self.assertEqual((rle.height, rle.width, sum(rle.counts)), (4, 5, 20))
        np.testing.assert_array_equal(r.decodeCocoRle(rle), mask)
        bad = r.CocoRle()
        bad.height, bad.width, bad.counts = 2, 2, [1]
        with self.assertRaises(RuntimeError):
            r.decodeCocoRle(bad)


if __name__ == "__main__":
    unittest.main()

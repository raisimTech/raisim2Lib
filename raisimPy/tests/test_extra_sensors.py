"""Command delay, magnetometer, barometer, GNSS, thermal and event camera bindings (rendering only with\nRAISIMPY_TEST_RAYRAI=1)."""
import math
import os
import threading
import time
import unittest

import numpy as np
import raisimpy as r

CAMERA = ("<camera horizontal_fov='1.2'><image width='16' height='12'/>"
          "<clip near='0.05' far='30'/></camera>")


def robot_urdf():
    return ("<robot name='probe'><link name='base'><inertial><mass value='1'/>"
            "<inertia ixx='0.1' iyy='0.1' izz='0.1' ixy='0' ixz='0' iyz='0'/></inertial>"
            "<sensor name='mag' type='magnetometer' update_rate='100'/>"
            "<sensor name='baro' type='barometer' update_rate='100'><noise noise_std='2' seed='3'/></sensor>"
            "<sensor name='gnss' type='gnss' update_rate='10'/>"
            f"<sensor name='ir' type='thermal' update_rate='100'>{CAMERA}</sensor>"
            f"<sensor name='dvs' type='event' update_rate='100'>{CAMERA}</sensor>"
            "</link></robot>")


def arm_urdf():
    return ("<robot name='arm'><link name='world'/><link name='arm'><inertial><origin xyz='0 0 -0.5'/>"
            "<mass value='1'/><inertia ixx='0.1' iyy='0.1' izz='0.1' ixy='0' ixz='0' iyz='0'/></inertial>"
            "</link><joint name='hinge' type='continuous'><origin xyz='0 0 1'/><parent link='world'/>"
            "<child link='arm'/><axis xyz='0 1 0'/></joint></robot>")


class ExtraSensorsTest(unittest.TestCase):
    def setUp(self):
        key = os.environ.get("RAISIM_ACTIVATION_KEY")
        if key:
            r.World.setActivationKey(key)

    def test_command_delay_shifts_the_feedforward_force(self):
        world = r.World()
        world.setTimeStep(0.001)
        arm = world.addArticulatedSystem(arm_urdf())
        arm.setCommandDelay(0.003)
        self.assertAlmostEqual(arm.getCommandDelay(), 0.003)
        arm.setGeneralizedForce(np.array([2.0]))
        world.integrate()
        self.assertEqual(arm.getPendingCommandCount(), 1)
        self.assertEqual(arm.getFeedForwardGeneralizedForce()[0], 2.0)
        self.assertNotEqual(arm.getGeneralizedForce()[0], 2.0)
        for _ in range(3):
            world.integrate()
        self.assertEqual(arm.getPendingCommandCount(), 0)
        self.assertEqual(arm.getGeneralizedForce()[0], 2.0)
        with self.assertRaises(RuntimeError):
            arm.setCommandDelay(-1.0)

    def test_navigation_sensors(self):
        world = r.World()
        world.setTimeStep(0.001)
        world.setGravity(np.zeros(3))
        reference = r.GeodeticReference(47.3769, 8.5417, 408.0, 0.0)
        world.setGeodeticReference(reference)
        world.setMagneticField(np.array([0.0, 2e-5, -4e-5]))
        probe = world.addArticulatedSystem(robot_urdf())
        probe.setGeneralizedCoordinate(np.array([10.0, -5.0, 100.0, 1.0, 0.0, 0.0, 0.0]))
        world.integrate()
        sensors = probe.getSensorSet("base")
        mag = sensors.getSensor("mag")
        np.testing.assert_allclose(mag.getMagneticField(), [0.0, 2e-5, -4e-5], atol=1e-15)
        baro = sensors.getSensor("baro")
        self.assertAlmostEqual(baro.getPressure(), r.atmosphere.standardPressure(508.0), delta=10.0)
        self.assertAlmostEqual(baro.getPressureAltitude(), 508.0, delta=1.0)
        fix = sensors.getSensor("gnss").getGeodeticPosition()
        expected = r.geodesy.worldToGeodetic(reference, np.array([10.0, -5.0, 100.0]))
        self.assertAlmostEqual(fix.latitude, expected.latitude, places=12)
        self.assertAlmostEqual(fix.longitude, expected.longitude, places=12)
        back = r.geodesy.geodeticToWorld(reference, fix)
        np.testing.assert_allclose(back, [10.0, -5.0, 100.0], atol=1e-6)
        properties = baro.getProperties()
        properties.noise.driftCorrelationTime = 0.0
        with self.assertRaises(ValueError):
            baro.setProperties(properties)

    def test_thermal_camera(self):
        world = r.World()
        world.setThermalEnvironment(r.ThermalEnvironment(300.0, 250.0))
        ground = world.addGround()
        ground.setTemperature(320.0)
        ground.setEmissivity(1.0)
        self.assertEqual(ground.getTemperature(), 320.0)
        probe = world.addArticulatedSystem(robot_urdf())
        probe.setGeneralizedCoordinate(np.array([0.0, 0.0, 2.0, math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0]))
        probe.setBodyTemperature(0, 310.0)
        self.assertEqual(probe.getBodyTemperature(0), 310.0)
        with self.assertRaises(RuntimeError):
            probe.getBodyTemperature(1)
        with self.assertRaises(RuntimeError):
            probe.getBodyEmissivity(1)
        ir = probe.getSensorSet("base").getSensor("ir")
        ir.setMeasurementSource(r.SensorMeasurementSource.RAISIM)
        world.integrate()
        image = ir.getTemperatureImage()
        self.assertEqual(image.shape, (12, 16))
        self.assertTrue(np.all(image == np.float32(320.0)))
        colors = r.ThermalCamera.colorize(image, 250.0, 330.0)
        self.assertEqual(colors.shape, (12, 16, 4))
        self.assertAlmostEqual(r.ThermalCamera.apparentTemperature(400.0, 0.0, 300.0), 300.0)

    def test_event_camera(self):
        world = r.World()
        probe = world.addArticulatedSystem(robot_urdf())
        dvs = probe.getSensorSet("base").getSensor("dvs")
        frame = np.full((12, 16), 0.5, dtype=np.float32)
        dvs.addFrame(frame, 0.0)
        frame[3, 5] = 0.5 * math.exp(0.5)
        dvs.addFrame(frame, 0.01)
        events = dvs.getEvents()
        self.assertEqual(len(events["t"]), 2)
        self.assertEqual(int(events["x"][0]), 5)
        self.assertEqual(int(events["y"][0]), 3)
        self.assertEqual(int(events["p"][0]), 1)
        self.assertLess(events["t"][0], events["t"][1])
        with self.assertRaises(RuntimeError):
            dvs.addFrame(np.zeros(5, dtype=np.float32), 0.02)
        # An event camera has no RAISIM source: the call raises and changes nothing.
        with self.assertRaises(RuntimeError):
            dvs.setMeasurementSource(r.SensorMeasurementSource.RAISIM)
        self.assertEqual(dvs.getMeasurementSource(), r.SensorMeasurementSource.MANUAL)


    @unittest.skipUnless(r.hasRayrai, "Rayrai backend disabled at build time")
    def test_rayrai_renders_thermal_and_event_cameras(self):
        rr = r.rayrai
        for name in ("renderThermal", "renderEvents"):
            self.assertTrue(hasattr(rr.RayraiWindow, name), name)
        self.assertTrue(hasattr(rr.Camera, "readSceneLuminance"))


@unittest.skipUnless(r.hasRayrai, "Rayrai backend disabled at build time")
class RayraiThermalSnapshotTest(unittest.TestCase):
    def setUp(self):
        key = os.environ.get("RAISIM_ACTIVATION_KEY")
        if key:
            r.World.setActivationKey(key)

    def test_snapshot_temperatures_are_a_copy(self):
        world = r.World()
        sphere = world.addSphere(0.2, 1.0)
        sphere.setTemperature(330.0)
        capture = r.rayrai.PhysicsSnapshotCapture()
        frame = capture.capture(world)
        scene = frame.thermal
        self.assertIsNotNone(scene)
        before = scene.environment.ambientTemperature
        scene.environment.ambientTemperature = before + 50.0
        self.assertEqual(frame.thermal.environment.ambientTemperature, before)
        frame.thermal = scene
        self.assertEqual(frame.thermal.environment.ambientTemperature, before + 50.0)
        frame.thermal = None
        self.assertIsNone(frame.thermal)


@unittest.skipUnless(r.hasRayrai and os.environ.get("RAISIMPY_TEST_RAYRAI") == "1",
                     "Set RAISIMPY_TEST_RAYRAI=1 to run real OpenGL tests")
class RayraiThermalEventRenderTest(unittest.TestCase):
    def setUp(self):
        key = os.environ.get("RAISIM_ACTIVATION_KEY")
        if key:
            r.World.setActivationKey(key)

    def test_render_thermal_and_event_cameras(self):
        rr = r.rayrai
        world = r.World()
        world.setThermalEnvironment(r.ThermalEnvironment(293.15, 240.0))
        ground = world.addGround()
        ground.setTemperature(320.0)
        ground.setEmissivity(1.0)
        probe = world.addArticulatedSystem(robot_urdf())

        def pitch(angle):
            # sensor +x horizontal, tilted down by angle: sky above the horizon, ground below
            probe.setGeneralizedCoordinate(
                np.array([0.0, 0.0, 2.0, math.cos(0.5 * angle), 0.0, math.sin(0.5 * angle), 0.0]))

        pitch(0.2)
        world.integrate()
        ir = probe.getSensorSet("base").getSensor("ir")
        dvs = probe.getSensorSet("base").getSensor("dvs")
        with rr.RayraiWindow(world, 16, 12, visible=False) as viewer, \
                rr.RayraiWindow(world, 16, 12, visible=False) as other:
            thermal = rr.Camera(viewer, ir)
            viewer.renderThermal(ir, thermal)
            image = ir.getTemperatureImage()
            self.assertEqual(image.shape, (12, 16))
            self.assertTrue(np.allclose(image[-1], 320.0, atol=0.5), image[-1])
            self.assertLess(float(image[0].max()), 260.0, image[0])
            events = rr.Camera(viewer, dvs)
            viewer.renderEvents(dvs, events)
            self.assertEqual(events.readSceneLuminance(False).shape, (12, 16))
            self.assertEqual(len(dvs.getEvents()["t"]), 0)
            pitch(0.35)
            world.integrate()
            viewer.renderEvents(dvs, events, rr.RenderOverrides())
            moved = dvs.getEvents()
            self.assertGreater(len(moved["t"]), 0, "the horizon moved without events")
            self.assertTrue(np.all(moved["t"] <= world.getWorldTime()))
            # A camera of another viewer (another OpenGL context) is refused.
            for render in (lambda: other.renderThermal(ir, thermal), lambda: other.renderThermal(thermal),
                           lambda: other.renderEvents(dvs, events),
                           lambda: other.renderEvents(dvs, events, rr.RenderOverrides())):
                with self.assertRaises(ValueError):
                    render()
            # Rendering waits for a thread that holds the World.
            for render in (lambda: viewer.renderThermal(ir, thermal), lambda: viewer.renderThermal(thermal),
                           lambda: viewer.renderEvents(dvs, events),
                           lambda: viewer.renderEvents(dvs, events, rr.RenderOverrides())):
                self.assertTrue(self.renderWaitsForTheWorld(world, render))

    @staticmethod
    def renderWaitsForTheWorld(world, render):
        locked = threading.Event()
        released = threading.Event()

        def hold():
            world.lock()
            try:
                locked.set()
                time.sleep(0.2)
                released.set()
            finally:
                world.unlock()

        holder = threading.Thread(target=hold)
        holder.start()
        locked.wait()
        render()
        waited = released.is_set()
        holder.join()
        return waited


if __name__ == "__main__":
    unittest.main()

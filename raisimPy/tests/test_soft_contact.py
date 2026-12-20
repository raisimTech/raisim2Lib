import unittest

import raisimpy as r


@unittest.skipUnless(hasattr(r.World, "setMaterialPairCompliance"), "requires soft contact")
class SoftContactTests(unittest.TestCase):
    def test_contact_models(self):
        for model in ("linear", "hunt_crossley"):
            world = r.World()
            world.setTimeStep(.001)
            world.setSleepingEnabled(False)
            table = r.MaterialManager()
            table.setMaterialPairCompliance("ball", "floor", 10000., 2., model)
            world.updateMaterialProp(table)
            law = world.getMaterialPairCompliance("floor", "ball")
            self.assertEqual(law, dict(stiffness=10000., damping=2., model=model))
            world.addGround(0., "floor")
            ball = world.addSphere(.1, 1., "ball")
            ball.setPosition(0., 0., .09)
            world.integrate()
            v = ball.getLinearVelocity()[2]
            depth = .01 - .001 * v
            expected = (10000. * depth - 2. * v if model == "linear"
                        else 10000. * depth**1.5 * (1. - 2. * v))
            self.assertAlmostEqual(v / .001 + 9.81, expected, places=7)
            world.clearMaterialPairCompliance("floor", "ball")
            self.assertIsNone(world.getMaterialPairCompliance("ball", "floor"))

    def test_point_override(self):
        world = r.World()
        world.setTimeStep(.001)
        world.addGround(0., "floor")
        ball = world.addSphere(.1, 1., "ball")
        ball.setPosition(0., 0., .09)
        world.integrate1()
        index = ball.getContacts()[0].getIndexContactProblem()
        world.setContactCompliance(index, 10000., 2., model="hunt_crossley")
        world.integrate2()
        v = ball.getLinearVelocity()[2]
        expected = 10000. * (.01 - .001 * v)**1.5 * (1. - 2. * v)
        self.assertAlmostEqual(v / .001 + 9.81, expected, places=7)
        self.assertIsNone(world.getMaterialPairCompliance("ball", "floor"))
        with self.assertRaises(RuntimeError):
            world.clearContactCompliance(index)

    def test_rejects_invalid_laws(self):
        world = r.World()
        for args in ((0., 10.), (1., -1.), (1., 0., "invalid")):
            with self.assertRaises(ValueError):
                world.setMaterialPairCompliance("a", "b", *args)

    @unittest.skipUnless(hasattr(r.World, "getContactHistory"), "requires persistent contact")
    def test_persistent_contact(self):
        w = r.World()
        w.setSleepingEnabled(False)
        w.setTimeStep(.001)
        w.addGround(0., "floor")
        ball = w.addSphere(.1, 1., "pad")
        ball.setPosition(0., 0., .1)
        ball.setVelocity(.1, 0., 0., 0., 0., 0.)
        w.setContactTrackingEnabled(True, max_distance=.01)
        w.setMaterialPairAreaCompliance("pad", "floor", 250000., 2500., .04)
        w.setMaterialPairTangentialCompliance("pad", "floor", 1000., 1.)
        self.assertTrue(w.isContactTrackingEnabled())
        self.assertEqual(w.getMaterialPairCompliance("floor", "pad")["area"], .04)
        w.integrate1()
        i = ball.getContacts()[0].getIndexContactProblem()
        initial = w.getContactHistory(i)
        w.setContactAreaCompliance(i, 250000., 2500., .02)
        w.integrate2()
        sample = w.getContactHistory(i)
        self.assertEqual(sample["id"], initial["id"])
        self.assertEqual(sample["area"], .02)
        self.assertGreater(sample["slip_distance"], 0.)
        sample["elastic_displacement"][0] = 999.
        self.assertLess(abs(w.getContactHistory(i)["elastic_displacement"][0]), .01)
        w.integrate()
        self.assertEqual(w.getContactHistory(0)["age"], .002)
        self.assertEqual(w.getContactHistory(0)["area"], .04)
        w.clearContactHistory()
        self.assertIsNone(w.getContactHistory(0))

    @unittest.skipUnless(hasattr(r.World, "getContactHistory"), "requires persistent contact")
    def test_pressure_and_shear_materials(self):
        for obj in (r.World(), r.MaterialManager()):
            obj.setMaterialPairAreaCompliance("a", "b", 2.e5, 1000., .015)
            self.assertEqual(obj.getMaterialPairContactArea("b", "a"), .015)
            obj.setMaterialPairTangentialCompliance("b", "a", 1500., 5.)
            obj.clearMaterialPairCompliance("a", "b")
            self.assertIsNone(obj.getMaterialPairCompliance("b", "a"))
            self.assertEqual(obj.getMaterialPairTangentialCompliance("a", "b"),
                             dict(stiffness=1500., damping=5.))
            obj.clearMaterialPairTangentialCompliance("a", "b")
            self.assertIsNone(obj.getMaterialPairTangentialCompliance("a", "b"))
            with self.assertRaises(ValueError):
                obj.setMaterialPairAreaCompliance("a", "b", 2.e5, 0., -1.)

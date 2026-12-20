import unittest

import numpy as np
import raisimpy as r


@unittest.skipUnless(hasattr(r.World, "setAnisotropicFriction"), "requires directional friction")
class AnisotropicFrictionTests(unittest.TestCase):
    def test_axis_and_sliding(self):
        world = r.World()
        world.addGround(0., "floor")
        ball = world.addSphere(.1, 1., "slider")
        ball.setPosition(0., 0., .09999)
        ball.setVelocity(2., 2., 0., 0., 0., 0.)
        materials = r.MaterialManager()
        materials.setAnisotropicFriction("slider", "floor", np.array([2., 0., 0.]), 0., .6,
                                         static_across=.9)
        world.updateMaterialProp(materials)
        pair = world.getAnisotropicFriction("floor", "slider")
        np.testing.assert_array_equal(pair["local_axis"], [1., 0., 0.])
        self.assertEqual(pair["static_across"], .9)
        world.integrate()
        self.assertEqual(ball.getLinearVelocity()[0], 2.)
        self.assertLess(ball.getLinearVelocity()[1], 2.)
        with self.assertRaises(ValueError):
            world.setAnisotropicFriction("slider", "floor", np.zeros(3), .3, .5)
        world.setMaterialPairProp("floor", "slider", .3, 0., .01)
        self.assertIsNone(world.getAnisotropicFriction("slider", "floor"))

"""Public API inventory and real OpenGL integration tests for the optional backend."""
import gc
import hashlib
import ast
import builtins
import json
import os
from pathlib import Path
import threading
import tempfile
import subprocess
import sys
import unittest

import numpy as np
import raisimpy as raisim

ROOT = Path(__file__).resolve().parents[2]
SDK_ROOT = Path(os.environ.get('RAISIMPY_TEST_SDK_ROOT', ROOT))
WINDOW_HEADER_PATH = SDK_ROOT / 'rayrai/include/rayrai/RayraiWindow.hpp'
WINDOW_HEADER = WINDOW_HEADER_PATH.read_text(encoding='utf-8') if WINDOW_HEADER_PATH.is_file() else ''
MOUNTED_LIGHTS = 'mountedLightCount()' in WINDOW_HEADER
PATH_TRACING = 'setPathTracingSettings(' in WINDOW_HEADER
SCENE_LIGHTS = (SDK_ROOT / 'rayrai/include/rayrai/PointLightGrid.hpp').is_file()
SHADER_CACHE = '/tmp/raisimpy-rayrai-test-shaders'


def sensor_mount_urdf(width=32, height=24):
    """A fixed link 3 m above the origin with downward-looking cameras."""
    camera = ("<camera horizontal_fov='1.2'><image width='%d' height='%d'/>"
              "<clip near='0.1' far='10'/>%%s</camera>" % (width, height))

    def sensor(name, kind, extra='', data=''):
        return ("<sensor name='%s' type='%s' update_rate='100'>%s"
                "<origin rpy='0 1.5707963267948966 0'/>" % (name, kind, data)
                + camera % extra + "</sensor>")

    coordinates = "<data type='coordinates'/>"
    sensors = (sensor('depth', 'depth', data=coordinates)
               + sensor('stereo', 'depth', data=coordinates,
                        extra="<depth_model type='active_stereo' preset='realsense_d435'/>")
               + sensor('rgb', 'rgb')
               + sensor('seg', 'segmentation', extra="<segmentation type='instance'/>")
               + sensor('normal', 'normal', extra="<normal frame='world'/>"))
    return ("<robot name='mount'><link name='world'/><link name='mount'><inertial><mass value='1'/>"
            "<inertia ixx='0.1' iyy='0.1' izz='0.1' ixy='0' ixz='0' iyz='0'/></inertial>"
            + sensors + "</link><joint name='fixed' type='fixed'><origin xyz='0 0 3'/>"
            "<parent link='world'/><child link='mount'/></joint></robot>")


def sensor_world(floor_reflectance=0.2):
    world = raisim.World()
    ground = world.addGround(0., 'floor')
    floor = raisim.SensorMaterialProperties()
    floor.nirReflectance = floor_reflectance
    world.setSensorMaterial('floor', floor)
    mount = world.addArticulatedSystem(sensor_mount_urdf())
    return world, ground, mount.getSensorSet('mount')


@unittest.skipUnless(raisim.hasRayrai, "Rayrai backend disabled at build time")
class RayraiApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rr = raisim.rayrai
        # Force the optional module to load without constructing a GL context.
        cls.rr.Material

    def test_inventory_has_no_unimplemented_members(self):
        inventory = json.loads((ROOT / 'raisimPy/rayrai/coverage.json').read_text())
        self.assertEqual(hasattr(self.rr, 'GridPointLight'), SCENE_LIGHTS)
        for entry in inventory:
            if entry.get('requires') == 'mounted_lights' and not MOUNTED_LIGHTS:
                continue
            if entry.get('requires') == 'path_tracing' and not PATH_TRACING:
                continue
            if entry.get('requires') == 'scene_lights_and_weather' and not SCENE_LIGHTS:
                continue
            self.assertIn(entry['status'], ('generated', 'manual', 'excluded'), entry)
            if entry['status'] == 'excluded':
                self.assertTrue(entry['reason'])
                continue
            owner = self.rr
            path = entry['class'].removeprefix('raisin::').split('::')
            if entry['kind'] in ('FunctionDecl','FunctionTemplate'):
                path = path[:-1]
            for part in path:
                owner = getattr(owner, part)
            name = '__init__' if entry['kind'] == 'CXXConstructor' else entry.get('python_name', entry['name'])
            self.assertTrue(hasattr(owner, name), (entry['class'], name))

    def test_inventory_matches_sdk_headers(self):
        headers = json.loads((ROOT / 'raisimPy/rayrai/header_hashes.json').read_text())
        if not MOUNTED_LIGHTS and not PATH_TRACING:
            headers.update(json.loads((ROOT / 'raisimPy/rayrai/v2_23_header_overrides.json').read_text()))
        if not SCENE_LIGHTS:
            headers.update(json.loads((ROOT / 'raisimPy/rayrai/legacy_header_overrides.json').read_text()))
        for path, expected in headers.items():
            if expected is None:
                self.assertFalse((SDK_ROOT / path).exists(), path)
                continue
            self.assertEqual(hashlib.sha256((SDK_ROOT / path).read_bytes()).hexdigest(), expected,
                             f"SDK header changed: {path}; regenerate the bindings")

    def test_value_types_need_no_opengl_context(self):
        rr = self.rr
        material = rr.Material()
        material.roughnessFactor = .37
        material.baseColorFactor = [1., .2, .3, 1.]
        np.testing.assert_allclose(material.baseColorFactor, [1., .2, .3, 1.])
        self.assertAlmostEqual(material.roughnessFactor, .37, places=6)
        settings = rr.RayraiWindow.defaultRenderQualitySettings(rr.RenderQualityPreset.Fast)
        settings.fogSkyEnabled = True
        self.assertTrue(settings.fogSkyEnabled)
        settings.bloomEnabled = True
        self.assertTrue(settings.bloomEnabled)
        bloom = settings.bloom()
        bloom.strength = .29
        settings.setBloom(bloom)
        self.assertAlmostEqual(settings.bloomStrength, .29, places=6)
        water = rr.defaultWaterBody(rr.WaterPreset.CalmLake)
        self.assertIsInstance(water, rr.WaterBody)
        self.assertIsInstance(rr.sampleWaterSurface(water, [0., 0.], 0.), rr.WaterSurfaceSample)
        self.assertIsInstance(rr.RayraiWindow.analyzeRgbaLuminance([0, 0, 0, 255] * 4, 2, 2),
                              rr.RayraiWindow.RgbaLuminanceMetrics)

    def test_cpu_physics_snapshot(self):
        world = raisim.World()
        world.addSphere(.2, 1.)
        capture = self.rr.PhysicsSnapshotCapture()
        frame = capture.capture(world)
        self.assertEqual(len(frame.objects), 1)
        self.assertGreater(frame.objects[0].id, 0)
        self.assertIsNotNone(frame.objects[0].description)

    def test_explosion_effect_values_and_snapshot(self):
        rr = self.rr
        settings = rr.ExplosionEffectSettings()
        self.assertTrue(settings.enabled)
        self.assertEqual(settings.volumeDownsample, 2)
        settings.volumeDownsample = 3
        settings.smokeColor = [.2, .3, .4]
        self.assertEqual(settings.volumeDownsample, 3)
        np.testing.assert_allclose(settings.smokeColor, [.2, .3, .4], rtol=1e-6)
        effect = rr.ExplosionEffect()
        effect.position = [1., 2., 3.]
        effect.chargeMass = 4.
        effect.onGround = True
        np.testing.assert_allclose(effect.position, [1., 2., 3.])
        self.assertTrue(effect.onGround)
        fire = rr.FireEffect()
        fire.duration = 5.
        self.assertAlmostEqual(fire.duration, 5.)
        world = raisim.World()
        world.addGround()
        properties = raisim.ExplosionProperties()
        properties.chargeMass = 1.
        world.addExplosion(np.array([0., 0., .5]), properties)
        frame = rr.PhysicsSnapshotCapture().capture(world)
        self.assertEqual(len(frame.explosions), 1)
        self.assertAlmostEqual(frame.explosions[0].properties.chargeMass, 1.)
        self.assertEqual(len(frame.projectiles), 0)
        np.testing.assert_allclose(frame.wind, [0., 0., 0.])

    def test_missing_numpy_is_an_import_error(self):
        env = os.environ.copy()
        env['PYTHONPATH'] = str(Path(raisim.__file__).parent)
        proc = subprocess.run([sys.executable, '-S', '-X', 'faulthandler', '-c',
                               'import raisimpy; import raisimpy_rayrai'],
                              env=env, capture_output=True, text=True, timeout=20)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("No module named 'numpy'", proc.stderr)
        self.assertNotIn('Aborted', proc.stderr)

    def test_optional_backend_introspection_without_numpy(self):
        env=os.environ.copy()
        env['PYTHONPATH']=str(Path(raisim.__file__).parent)
        script='''
import raisimpy as r
assert not hasattr(r, 'RayraiWindow')
assert not hasattr(r.rayrai, 'Material')
assert 'available' in dir(r.rayrai)
try:
    r.RayraiWindow
except AttributeError as error:
    assert isinstance(error.__cause__, ImportError)
else:
    raise AssertionError('Missing backend must give AttributeError')
'''
        result=subprocess.run([sys.executable,'-S','-c',script],env=env,capture_output=True,text=True,timeout=20)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_safe_metadata_and_material_bounds(self):
        rr=self.rr
        material=rr.Material()
        with self.assertRaises(ValueError):
            material.textureUvTransform(rr.Material.TextureSlot.Count)
        info=rr.Material.textureSlotInfo(rr.Material.TextureSlot.Count)
        self.assertEqual(info.name,'unknown')
        with self.assertRaises(AttributeError):
            info.name='temporary Python string'
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'file.obj'
            path.write_text('v 0 0 0\n')
            source=rr.assimp.ModelSourceFile.current(str(path))
            self.assertLess(abs(source.time-path.stat().st_mtime_ns),1000000)
            timestamp=1700000000123456789
            source.time=timestamp
            self.assertEqual(source.time,timestamp)
        overrides=rr.RenderOverrides()
        self.assertIsNone(overrides.mesh)
        self.assertFalse(hasattr(rr,'ExternalFrameCache'))
        self.assertFalse(hasattr(rr.ImportVisualSceneOptions(),'report'))

    def test_stub_readback_returns(self):
        tree = ast.parse((ROOT / 'raisimPy/typings/raisimpy_rayrai/__init__.pyi').read_text())
        camera = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Camera')
        returns = {}
        for method in camera.body:
            if isinstance(method, ast.FunctionDef) and method.name in ('getRawImage', 'readSegmentation'):
                sensor = [ast.unparse(arg.annotation) for arg in method.args.args if arg.arg == 'sensor']
                returns[(method.name, sensor[0] if sensor else None)] = ast.unparse(method.returns)
        images = 'tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]'
        self.assertEqual(returns[('getRawImage', 'raisimpy.RGBCamera')], 'numpy.ndarray | None')
        self.assertEqual(returns[('getRawImage', 'raisimpy.DepthCamera')], 'numpy.ndarray | None')
        self.assertEqual(returns[('getRawImage', 'raisimpy.SegmentationCamera')], images + ' | None')
        self.assertEqual(returns[('readSegmentation', None)], images)

    def test_path_tracing_camera_settings(self):
        tree = ast.parse((ROOT / 'raisimPy/typings/raisimpy_rayrai/__init__.pyi').read_text())
        settings = [node for node in ast.walk(tree)
                    if isinstance(node, ast.ClassDef) and node.name == 'RenderQualitySettings']
        self.assertEqual(len(settings), 1)
        aliases = {node.targets[0].id: ast.unparse(node.value) for node in tree.body
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
        for name in ('RenderQualitySettings', 'AdditionalLight'):
            self.assertEqual(aliases[name], f'RayraiWindow.{name}')
            self.assertIs(getattr(self.rr, name), getattr(self.rr.RayraiWindow, name))
        for cls in settings:
            methods = [m for m in cls.body
                       if isinstance(m, ast.FunctionDef) and m.name == 'pathTracingApertureRadius']
            self.assertEqual([ast.unparse(m.returns) for m in methods], ['float', 'None'])
        if hasattr(self.rr.RayraiWindow, 'renderPathTracingExposureSample'):
            q = self.rr.RenderQualitySettings()
            self.assertEqual(q.pathTracingApertureRadius, 0.)
            q.pathTracingApertureRadius = .075
            self.assertAlmostEqual(q.pathTracingApertureRadius, .075)

    def test_stub_new_readback_returns(self):
        tree = ast.parse((ROOT / 'raisimPy/typings/raisimpy_rayrai/__init__.pyi').read_text())
        returns = {}
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name in ('Camera', 'SensorBatchRenderer'):
                for method in node.body:
                    if isinstance(method, ast.FunctionDef):
                        returns[(node.name, method.name)] = ast.unparse(method.returns)
        self.assertEqual(returns[('Camera', 'readReturnStrength')], 'numpy.ndarray')
        self.assertEqual(returns[('Camera', 'readNormals')], 'numpy.ndarray')
        self.assertEqual(returns[('SensorBatchRenderer', 'depthImage')], 'numpy.ndarray')
        self.assertEqual(returns[('SensorBatchRenderer', 'rgbImage')], 'numpy.ndarray')
        self.assertEqual(returns[('SensorBatchRenderer', 'segmentationImages')],
                         'tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]')

    def test_sensor_batch_value_types(self):
        batch = self.rr.SensorBatchRenderer
        uniform = batch.Distribution.uniform(.5, 2.)
        self.assertEqual(uniform.type, batch.Distribution.Type.UNIFORM)
        self.assertEqual((uniform.a, uniform.b), (.5, 2.))
        self.assertTrue(np.isinf(batch.Distribution.normal(1., .1).high))
        self.assertEqual(batch.Distribution.logUniform(.5, 2.).type, batch.Distribution.Type.LOG_UNIFORM)
        randomization = batch.AppearanceRandomization()
        self.assertEqual(randomization.lightIntensityScale.type, batch.Distribution.Type.CONSTANT)
        randomization.hueShift = batch.Distribution.uniform(-.1, .1)
        randomization.seed = 11
        self.assertEqual(randomization.hueShift.type, batch.Distribution.Type.UNIFORM)
        self.assertEqual(randomization.seed, 11)
        group = batch.DepthGroup()
        self.assertFalse(group.activeStereo)
        self.assertEqual(group.returnStrength, [])
        self.assertAlmostEqual(batch.RgbLighting().gamma, 2.2, places=6)
        self.assertEqual(batch.AppearanceSample().episode, 0)

    def test_gaussian_splat_values(self):
        rr = self.rr
        cloud = rr.makeProceduralGaussianSplatCloud(64, 1, 7)
        self.assertEqual((cloud.count, cloud.shDegree, cloud.shRestCount()), (64, 1, 3))
        self.assertTrue(cloud.hasConsistentSizes())
        self.assertEqual(len(cloud.positions), 3 * 64)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'cloud.ply')
            ok, error = rr.writeGaussianSplatPly(path, cloud)
            self.assertTrue(ok, error)
            loaded = rr.GaussianSplatCloud()
            ok, error = rr.readGaussianSplatFile(path, loaded)
            self.assertTrue(ok, error)
            self.assertEqual(loaded.count, 64)
            ok, error = rr.readGaussianSplatFile(os.path.join(directory, 'missing.ply'), loaded)
            self.assertFalse(ok)
            self.assertTrue(error)
        chunks = rr.buildGaussianSplatChunks(cloud, 16)
        self.assertEqual(len(chunks), 4)
        self.assertEqual(sum(chunk.count for chunk in chunks), 64)
        for chunk in chunks:
            self.assertEqual(len(chunk.boundsMin), 3)
            self.assertTrue(all(low <= high for low, high in zip(chunk.boundsMin, chunk.boundsMax)))
        chunks[0].boundsMin = [1., 2., 3.]
        self.assertEqual(chunks[0].boundsMin, [1., 2., 3.])
        keys = np.array([3., 1., np.nan, 2.], dtype=np.float32)
        np.testing.assert_array_equal(rr.countingSortGaussianSplatKeys(keys), [1, 3, 0, 2])
        pose = rr.GaussianSplatPose()
        pose.rotation = rr.gaussianSplatYDownToZUp()
        np.testing.assert_allclose(pose.rotation, [.70710678, -.70710678, 0., 0.], atol=1e-6)
        options = rr.GaussianSplatSceneOptions()
        self.assertTrue(options.detectable)
        np.testing.assert_array_equal(options.segmentationIds, [-2, -2, 0])
        self.assertEqual(rr.GaussianSplatRenderSettings().depthMode, rr.GaussianSplatDepthMode.MEDIAN)
        self.assertEqual(rr.GaussianSplatReadOptions().format, rr.GaussianSplatFileFormat.AUTO)

    def test_gaussian_splat_collision(self):
        rr = self.rr
        options = rr.GaussianSplatCollisionOptions()
        self.assertEqual((options.voxelSize, options.opacityThreshold, options.maxSplatSize), (0.02, 0.2, 0.3))
        self.assertTrue(np.all(np.isinf(options.regionMin)))
        cloud = rr.makeProceduralGaussianSplatCloud(20000, 0, 7)
        pose = rr.GaussianSplatPose()
        pose.position = [0., 0., 0.45]
        world = raisim.World()
        references = sys.getrefcount(world)
        voxels = rr.addGaussianSplatCollision(world, cloud, pose, raisim.ObjectType.VOXELMAP)
        self.assertEqual(sys.getrefcount(world), references + 1)
        self.assertIsInstance(voxels, raisim.VoxelMap)
        self.assertEqual(voxels.getAppearance(), 'hidden')
        self.assertGreater(voxels.getOccupiedCount(), 1000)
        hit = world.rayTest(np.array([-0.65, 0., 2.]), np.array([0., 0., -1.]), 3.)
        self.assertEqual(len(hit), 1)
        self.assertAlmostEqual(hit[0].getPosition()[2], 0.72, delta=0.021)
        options.regionMax = [10., 10., 0.5]
        shared = rr.makeGaussianSplatCollision(cloud, pose, options)
        self.assertLess(world.addVoxelMap(shared).getOccupiedCount(), voxels.getOccupiedCount())
        orphan = rr.addGaussianSplatCollision(raisim.World(), cloud, pose, raisim.ObjectType.VOXELMAP)
        gc.collect()
        self.assertEqual(orphan.getOccupiedCount(), voxels.getOccupiedCount())
        options.voxelSize = 0.
        with self.assertRaises(RuntimeError):
            rr.makeGaussianSplatCollision(cloud, pose, options)
        with self.assertRaises(RuntimeError):
            rr.addGaussianSplatCollision(world, cloud, pose, raisim.ObjectType.VOXELMAP, options)
        objects = len(world.getObjList())
        for shape in (raisim.ObjectType.BOX, raisim.ObjectType.HEIGHTMAP):
            with self.assertRaises(RuntimeError):
                rr.addGaussianSplatCollision(world, cloud, pose, shape)
        self.assertEqual(len(world.getObjList()), objects)

    def test_gaussian_splat_collision_mesh(self):
        rr = self.rr
        options = rr.GaussianSplatCollisionOptions()
        self.assertEqual(options.meshTolerance, 0.01)
        cloud = rr.makeProceduralGaussianSplatCloud(20000, 0, 7)
        pose = rr.GaussianSplatPose()
        pose.position = [0., 0., 0.45]
        world = raisim.World()
        references = sys.getrefcount(world)
        mesh = rr.addGaussianSplatCollision(world, cloud, pose, raisim.ObjectType.MESH)
        self.assertEqual(sys.getrefcount(world), references + 1)
        self.assertIsInstance(mesh, raisim.Mesh)
        self.assertEqual(mesh.getAppearance(), 'hidden')
        self.assertEqual(mesh.getMeshFileName(), '')
        self.assertGreater(len(mesh.getIndicies()), 300)
        hit = world.rayTest(np.array([-0.651, 0.003, 2.]), np.array([0., 0., -1.]), 3.)
        self.assertEqual(len(hit), 1)
        self.assertAlmostEqual(hit[0].getPosition()[2], 0.72, delta=0.03)
        shared = rr.makeGaussianSplatCollisionMesh(cloud, pose, options)
        self.assertIsInstance(shared, raisim.MeshResource)
        self.assertEqual(len(raisim.World().addMesh(shared, 1.0).getIndicies()), len(mesh.getIndicies()))
        options.meshTolerance = -1.
        with self.assertRaises(RuntimeError):
            rr.makeGaussianSplatCollisionMesh(cloud, pose, options)
        with self.assertRaises(RuntimeError):
            rr.addGaussianSplatCollision(world, cloud, pose, raisim.ObjectType.MESH, options)

    def test_stub_annotation_names(self):
        for path in (ROOT / 'raisimPy/typings/raisimpy_rayrai').glob('*.pyi'):
            tree = ast.parse(path.read_text())
            names = set(dir(builtins))
            for node in tree.body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                    names.add(node.name)
                elif isinstance(node, ast.Import):
                    names.update(alias.asname or alias.name.split('.')[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    names.update(alias.asname or alias.name for alias in node.names)
                elif isinstance(node, ast.Assign):
                    names.update(target.id for target in node.targets if isinstance(target, ast.Name))

            def check(body, scope):
                for node in body:
                    if isinstance(node, ast.ClassDef):
                        local = scope | {child.name for child in node.body
                                         if isinstance(child, (ast.ClassDef, ast.FunctionDef))}
                        check(node.body, local)
                    elif isinstance(node, ast.FunctionDef):
                        annotations = [node.returns] + [arg.annotation for arg in
                            node.args.args + node.args.posonlyargs + node.args.kwonlyargs]
                        for annotation in filter(None, annotations):
                            for item in ast.walk(annotation):
                                if isinstance(item, ast.Name):
                                    self.assertIn(item.id, scope, f'{path.name}:{node.lineno}: {item.id}')
            check(tree.body, names)

    def test_lens_metadata(self):
        lens = raisim.CameraLensModel()
        lens.setOpenCvFisheye(100., 101., 80., 60., .01)
        self.assertTrue(lens.isFisheye())
        prop = raisim.RGBCameraProperties()
        prop.lens = lens
        self.assertEqual(prop.lens.intrinsics.fx, 100.)


@unittest.skipUnless(raisim.hasRayrai and os.environ.get('RAISIMPY_TEST_RAYRAI') == '1',
                     "Set RAISIMPY_TEST_RAYRAI=1 to run real OpenGL tests")
class RayraiRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rr = raisim.rayrai
        cls.world = raisim.World()
        cls.world.addGround()
        cls.sphere = cls.world.addSphere(.3, 1.)
        cls.sphere.setPosition(0., 0., 1.)
        cls.viewer = cls.rr.RayraiWindow(cls.world, 160, 120, visible=False,
                                       shaderBinaryCacheDirectory='/tmp/raisimpy-rayrai-test-shaders')
        cls.viewer.setRenderQualityPreset(cls.rr.RenderQualityPreset.Fast)

    @classmethod
    def tearDownClass(cls):
        cls.viewer.close()

    def test_render_and_owned_image(self):
        v = self.viewer
        self.assertTrue(v.render())
        image = v.readRgba()
        self.assertEqual(image.shape, (120, 160, 4))
        self.assertEqual(image.dtype, np.uint8)
        self.assertGreater(float(image[..., :3].std()), 1.)
        copy = image.copy()
        v.render()
        np.testing.assert_array_equal(image, copy)
        self.assertTrue(v.getCamera().renderTargetDiagnostics())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'render.png'
            v.saveScreenshot(path)
            import struct
            data = path.read_bytes()
            self.assertEqual(data[:8], b'\x89PNG\r\n\x1a\n')
            self.assertEqual(struct.unpack('>II', data[16:24]), (160, 120))

    def test_visual_material_instances_points(self):
        rr, v = self.rr, self.viewer
        visual = v.addVisualSphere('python-test', .15, [1., 0., 0., 1.])
        visual.setPosition([0., .7, 1.])
        np.testing.assert_allclose(visual.getPosition(), [0., .7, 1.], atol=1e-6)
        material = rr.Material()
        material.roughnessFactor = .4
        visual.setMaterialOverride(material)
        self.assertAlmostEqual(visual.materialOverride().roughnessFactor, .4, places=6)
        bounds = visual.approximateBounds()
        self.assertEqual(len(bounds), 3)
        points = v.addPointCloud('python-points')
        points.positions = [[0., 0., 2.], [0., 1., 2.]]
        points.colors = [[1., 0., 0., 1.], [0., 1., 0., 1.]]
        points.updatePointBuffer()
        group = v.addInstancedVisuals('python-instances', raisim.ShapeType.Box,
                                     [1., 1., 1.], [1., 0., 0., 1.], [0., 1., 0., 1.])
        spec = rr.InstancedVisuals.InstanceSpec()
        spec.position = [1., 1., 1.]
        group.addInstances([spec])
        v.render()
        v.removeVisualObject('python-test')
        v.removeInstancedVisuals('python-instances')
        v.removePointCloud('python-points')
        # Shared native ownership keeps explicitly retained visuals safe.
        np.testing.assert_allclose(visual.getPosition(), [0., .7, 1.], atol=1e-6)

    def test_native_fatal_is_python_exception(self):
        with self.assertRaises(RuntimeError):
            self.viewer.getVisualObject('not-a-real-visual')
        self.assertTrue(self.viewer.render())

    def test_mesh_shader_and_async_import(self):
        rr, v = self.rr, self.viewer
        vertices = []
        for position in ([0., 0., 1.], [1., 0., 1.], [0., 1., 1.]):
            vertex = rr.Vertex()
            vertex.Position = position
            vertex.Normal = [0., 0., 1.]
            vertices.append(vertex)
        mesh = rr.OpenGLMesh(v, vertices, [0, 1, 2])
        material = mesh.material
        material.roughnessFactor = .7
        mesh.material = material
        chain = rr.RayraiGlobalAsset.MeshLodChain(v)
        chain.levels = [[mesh]]
        chain.triangleCounts = [1]
        self.assertEqual(chain.triangleCounts, [1])
        self.assertEqual(len(chain.levels[0][0].vertices), 3)
        custom = v.addVisualCustomMesh('python-mesh', [mesh])
        self.assertTrue(custom.isValid())
        shader = rr.Shader(v)
        self.assertTrue(shader.compile(
            '#version 330 core\nlayout(location=0) in vec3 p; void main(){gl_Position=vec4(p,1.);}',
            '#version 330 core\nout vec4 c; void main(){c=vec4(1.,0.,0.,1.);}'))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'triangle.obj'
            path.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
            pending = rr.assimp.loadModelSceneAsync(str(path))
            imported = pending.result()
            self.assertTrue(pending.done())
            meshes = rr.assimp.finishImportedModelScene(imported)
            self.assertTrue(meshes)
            self.assertEqual(len(meshes[0].vertices), 3)
            loaded, sources = rr.assimp.loadModelWithSourceFiles(str(path))
            self.assertTrue(loaded)
            self.assertTrue(sources)
            assets = rr.RayraiGlobalAsset(v)
            assets.setAsyncMeshLoadingEnabled(False)
            cached, key = assets.getMeshesWithCanonicalKey(str(path))
            self.assertTrue(cached)
            self.assertEqual(key, assets.canonicalMeshKey(str(path)))
        v.removeVisualObject('python-mesh')

    @unittest.skipUnless(SCENE_LIGHTS, 'SDK predates scene lights and weather')
    def test_scene_lights_and_weather(self):
        rr, v = self.rr, self.viewer
        roof = rr.PrecipitationRoof()
        roof.halfExtent = [2., 4.]
        roof.height = 3.
        v.setPrecipitationRoofs([roof])
        v.setWeatherAnimationTimeSeconds(86400.001)
        v.setPointLightGrid([rr.GridPointLight()])
        self.assertEqual(v.pointLightGridSize(), 1)
        v.setPointLightGrid([])
        v.setPrecipitationRoofs([])
        self.assertEqual(v.pointLightGridSize(), 0)

    @unittest.skipUnless(MOUNTED_LIGHTS, 'SDK predates mounted lights')
    def test_mounted_lights(self):
        rr, viewer = self.rr, self.viewer
        light = rr.AdditionalLight()
        light.range = 5.
        snapshot = rr.PhysicsSnapshot()
        snapshot.mountedLights = [light]
        self.assertEqual(snapshot.mountedLights[0].range, 5.)
        previous = viewer.additionalLightCount()
        try:
            viewer.setRemoteMountedLights(snapshot.mountedLights)
            self.assertEqual(viewer.mountedLightCount(), 1)
            self.assertEqual(viewer.additionalLightCount(), previous)
        finally:
            viewer.setRemoteMountedLights([])
        self.assertEqual(viewer.mountedLightCount(), 0)

    def test_weather_water_and_diagnostics(self):
        rr, v = self.rr, self.viewer
        events, errors = [], []
        def on_thunder(diagnostics):
            events.append(diagnostics)
            v.getWeatherSettings()
            try:
                v.close()
            except RuntimeError as exc:
                errors.append(str(exc))
        v.setWeatherThunderCallback(on_thunder)
        storm = rr.RayraiWindow.defaultWeatherSettings(rr.WeatherPreset.Storm)
        storm.quality = rr.WeatherQuality.High
        storm.lightningRate = 16.
        v.setWeatherSettings(storm)
        for _ in range(1200):
            v.updateWeather(.1)
        self.assertTrue(events)
        self.assertEqual(len(events), len(errors))
        self.assertIn('requestClose', errors[0])
        v.setWeatherThunderCallback(None)
        v.setWeatherPreset(rr.WeatherPreset.Rain)
        v.updateWeather(.1)
        water = rr.defaultWaterBody(rr.WaterPreset.CalmLake)
        v.setWaterBody('python-water', water)
        self.assertIsNotNone(v.findWaterBody('python-water'))
        self.assertIsInstance(v.sampleWaterSurface([0., 0.]), rr.WaterSurfaceSample)
        v.render()
        self.assertIsInstance(json.loads(v.renderDiagnosticsJson()), dict)
        self.assertEqual(len(v.printWeatherDiagnostics()), 1)
        v.removeWaterBody('python-water')
        v.setWeatherPreset(rr.WeatherPreset.Clear)

    def test_explosion_and_fire_effects_render(self):
        rr, v = self.rr, self.viewer
        original = v.getExplosionEffectSettings()
        settings = v.getExplosionEffectSettings()
        settings.useWorldTime = False
        v.setExplosionEffectSettings(settings)
        self.assertTrue(v.render())
        before = v.readRgba().astype(np.int32)
        effect = rr.ExplosionEffect()
        effect.position = [0., 0., 1.]
        effect.chargeMass = 2.
        v.addExplosionEffect(effect)
        fire = rr.FireEffect()
        fire.position = [0., 1., 0.]
        v.addFireEffect(fire)
        self.assertEqual(v.activeExplosionEffectCount(), 2)
        self.assertTrue(v.render())
        after = v.readRgba().astype(np.int32)
        self.assertGreater(np.abs(after[..., :3] - before[..., :3]).mean(), 1.)
        v.clearExplosionEffects()
        self.assertEqual(v.activeExplosionEffectCount(), 0)
        v.setExplosionEffectSettings(original)

    def test_removed_physics_object_invalidates_debug_handle(self):
        world = self.world
        obj = world.addSphere(.1, 1.)
        self.viewer.render()
        handle = self.viewer.debugObjectFor(obj)
        self.assertEqual(handle.sourceObject().getId(), obj.getId())
        self.assertEqual(handle.objectId(), obj.getId())
        world.removeObject(obj)
        self.viewer.render()
        with self.assertRaises(RuntimeError):
            handle.worldPosition()

    def test_cached_hdr_texture_lifetime(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tiny.hdr'
            path.write_bytes(b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 4\n' + bytes([180, 120, 80, 128]) * 8)
            texture = self.viewer.acquireSceneHdrCubemapCached(str(path), 4)
            self.assertGreater(texture.id, 0)
            again = self.viewer.acquireSceneHdrCubemapCached(str(path), 4)
            self.assertEqual(texture.id, again.id)

    def test_swap_world_and_material_copy_lifetime(self):
        rr = self.rr
        with rr.RayraiWindow(raisim.World(), 64, 48, visible=False) as viewer:
            vertices = []
            for position in ([0., 0., 0.], [1., 0., 0.], [0., 1., 0.]):
                vertex = rr.Vertex()
                vertex.Position = position
                vertices.append(vertex)
            mesh = rr.OpenGLMesh(viewer, vertices, [0, 1, 2])
            material = mesh.material
            old_camera = viewer.getCamera()
            world = raisim.World()
            world.addGround()
            viewer.swapWorld(world)
            viewer.setRenderQualityPreset(rr.RenderQualityPreset.Fast)
            self.assertIs(viewer.world, world)
            self.assertTrue(viewer.render())
            self.assertEqual(old_camera.rtWidth(), 64)
        self.assertGreaterEqual(material.roughnessFactor, 0.)

    def test_async_color_and_depth(self):
        camera = self.viewer.getCamera()
        camera.setAsyncReadbackEnabled(True, 3)
        color = depth = None
        for _ in range(12):
            self.viewer.render()
            candidate = camera.readSceneColorRgbaAsync()
            if candidate is not None:
                color = candidate
            self.viewer.renderDepthPlaneDistance(camera)
            candidate = camera.readLinearDepthAsync()
            if candidate is not None:
                depth = candidate
        self.assertIsNotNone(color)
        self.assertIsNotNone(depth)
        self.assertEqual(color.shape, (120, 160, 4))
        self.assertEqual(depth.shape, (120, 160))
        camera.setAsyncReadbackEnabled(False)

    def test_collection_on_foreign_thread(self):
        # The final C++ state deleter must defer GL cleanup to the owner thread.
        viewer = self.rr.RayraiWindow(raisim.World(), 32, 32, visible=False)
        retained = [viewer.getCamera()]
        del viewer
        gc.collect()
        self.assertEqual(retained[0].getPosition().shape, (3,))
        thread = threading.Thread(target=retained.clear)
        thread.start()
        thread.join()
        gc.collect()
        # Any owner API call drains cleanup, including a render without polling.
        self.assertTrue(self.viewer.render(processEvents=False))

    def test_concurrent_callbacks_and_finalizers(self):
        probe = Path(__file__).with_name('rayrai_thread_probe.py')
        modes=['wrong_thread', 'foreign_gc', 'world_lock', 'finalizer', 'callback_render',
               'manual_locks','callback_cycle','target_lifetimes','contexts','visible_font']
        if os.environ.get('RAISIMPY_TEST_FRAME_FAULTS')=='1':
            modes.append('failure_paths')
        for mode in modes:
            with self.subTest(mode=mode):
                result = subprocess.run([sys.executable, '-X', 'faulthandler', str(probe), mode],
                                        capture_output=True, text=True, timeout=45)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(mode + ' passed', result.stdout)

    def test_render_override_shader_ownership(self):
        rr,v=self.rr,self.viewer
        overrides=rr.RenderOverrides()
        overrides.mesh=rr.Shader(v)
        gc.collect()
        self.assertIsInstance(overrides.mesh,rr.Shader)
        overrides.mesh.compile(
            '#version 330 core\nvoid main(){gl_Position=vec4(0.);}',
            '#version 330 core\nout vec4 c;void main(){c=vec4(1.);}')
        with rr.RayraiWindow(raisim.World(),32,32,visible=False) as other:
            with self.assertRaises(ValueError):
                other.renderWithExternalCamera(other.getCamera(),overrides)
        overrides.mesh=None

    def test_thread_rejection(self):
        errors = []
        def wrong_thread():
            try:
                self.viewer.render()
            except RuntimeError as exc:
                errors.append(str(exc))
        thread = threading.Thread(target=wrong_thread)
        thread.start()
        thread.join()
        self.assertEqual(len(errors), 1)
        self.assertIn('thread', errors[0])

    @unittest.skipUnless(os.environ.get('RAISIMPY_TEST_VULKAN') == '1',
                         "Set RAISIMPY_TEST_VULKAN=1 on a Vulkan ray-query device")
    def test_path_tracing_exposure(self):
        rr = self.rr
        world = raisim.World()
        world.addGround()
        viewer = rr.RayraiWindow(world, 96, 64, visible=False)
        try:
            sphere = viewer.addVisualSphere('exposure', .4)
            sphere.setDetectable(True)
            q = viewer.getRenderQualitySettings()
            q.pathTracingEnabled = True
            q.pathTracingSamples = 2
            q.pathTracingMaxSamples = 8
            q.pathTracingApertureRadius = .02
            viewer.setPathTracingSettings(q)
            camera = viewer.getCamera()
            camera.setDOFParams(3., 0., 0.)
            options = rr.RayraiWindow.RenderOverrides()
            for i in range(4):
                sphere.setPosition(i * .2, 0., .5)
                viewer.renderPathTracingExposureSample(camera, options, i, 4)
                self.assertEqual(viewer.pathTracingSampleCount(), 2 * (i + 1))
            self.assertEqual(camera.readRgba().shape, (64, 96, 4))
            viewer.renderWithExternalCamera(camera, options)
            self.assertEqual(viewer.pathTracingSampleCount(), 2)
        finally:
            viewer.close()

    def test_external_camera_color_and_depth(self):
        rr, v = self.rr, self.viewer
        properties = raisim.RGBCameraProperties()
        properties.width, properties.height = 80, 60
        properties.hFOV = 1.2
        properties.clipNear, properties.clipFar = .1, 50.
        camera = rr.Camera(v, properties)
        camera.position = [4., 3., 3.]
        camera.yaw = -135.
        camera.pitch = -25.
        camera.update(False)
        overrides = rr.RayraiWindow.RenderOverrides()
        v.renderWithExternalCamera(camera, overrides)
        self.assertEqual(camera.readRgba().shape, (60, 80, 4))
        v.renderDepthPlaneDistance(camera)
        depth = camera.readLinearDepth()
        self.assertEqual(depth.shape, (60, 80))
        self.assertEqual(depth.dtype, np.float32)
        self.assertTrue(np.isfinite(depth).all())

    def test_segmentation_sensor_readback(self):
        rr = self.rr
        world = raisim.World()
        ground = world.addGround()
        box = world.addBox(1., 1., .5, 1.)
        box.setPosition(0., 0., .25)
        box.setSegmentationLabel(world.addSegmentationClass('box'))
        mount = world.addArticulatedSystem(
            "<robot name='mount'><link name='world'/><link name='mount'><inertial><mass value='1'/>"
            "<inertia ixx='0.1' iyy='0.1' izz='0.1' ixy='0' ixz='0' iyz='0'/></inertial>"
            "<sensor name='seg' type='segmentation' update_rate='100'><origin rpy='0 1.5707963267948966 0'/>"
            "<camera horizontal_fov='1.5707963267948966'><image width='16' height='12'/>"
            "<clip near='0.1' far='10'/></camera></sensor></link><joint name='fixed' type='fixed'>"
            "<origin xyz='0 0 3'/><parent link='world'/><child link='mount'/></joint></robot>")
        sensor = mount.getSensorSet('mount').getSensor('seg')
        with rr.RayraiWindow(world, 16, 12, visible=False,
                             shaderBinaryCacheDirectory='/tmp/raisimpy-rayrai-test-shaders') as viewer:
            camera = rr.Camera(viewer, sensor)
            viewer.renderSegmentation(sensor, camera)
            objects, bodies, labels = camera.readSegmentation()
            self.assertEqual(objects.shape, (12, 16))
            self.assertEqual(objects.dtype, np.int32)
            self.assertEqual(objects[6, 8], box.getIndexInWorld())
            self.assertEqual(bodies[6, 8], 0)
            self.assertEqual(labels[6, 8], world.getSegmentationClassLabel('box'))
            self.assertEqual(objects[0, 0], ground.getIndexInWorld())
            self.assertIsNone(camera.getRawImage(sensor))
            np.testing.assert_array_equal(sensor.getObjectImage(), objects)
            np.testing.assert_array_equal(sensor.getLabelImage(), labels)
            custom = camera.getRawImage(sensor, rr.Camera.SensorStorageMode.CUSTOM_BUFFER)
            for rendered, read in zip(custom, (objects, bodies, labels)):
                np.testing.assert_array_equal(rendered, read)
            sensor.update(world)
            self.assertEqual(sensor.getObjectImage()[6, 8], objects[6, 8])
            self.assertEqual(sensor.getLabelImage()[6, 8], labels[6, 8])

    def test_lens_remap_and_active_stereo_readback(self):
        rr = self.rr
        world, _, sensors = sensor_world()
        depth, stereo = sensors.getSensor('depth'), sensors.getSensor('stereo')
        depth.getProperties().lens.setOpenCvPinhole(20., 20., 15.5, 11.5, [-.3, .08, 0., 0., 0.])
        depth.updateRayDirections()
        with rr.RayraiWindow(world, 32, 24, visible=False, shaderBinaryCacheDirectory=SHADER_CACHE) as viewer:
            camera = rr.Camera(viewer, depth)
            viewer.renderDepthPlaneDistance(depth, camera)
            self.assertTrue(camera.needsLensRemap())
            self.assertEqual((camera.outputWidth(), camera.outputHeight()), (32, 24))
            self.assertEqual(camera.readLinearDepth().shape, (24, 32))
            image = camera.getRawImage(depth, rr.Camera.SensorStorageMode.CUSTOM_BUFFER)
            self.assertEqual(image.shape, (24, 32))
            self.assertAlmostEqual(float(image[12, 16]), 3., delta=.01)

            stereoCamera = rr.Camera(viewer, stereo)
            viewer.renderDepthPlaneDistance(stereo, stereoCamera)
            strength = stereoCamera.readReturnStrength()
            self.assertEqual(strength.shape, (24, 32))
            self.assertEqual(strength.dtype, np.float32)
            self.assertAlmostEqual(float(strength[12, 16]), .2, delta=.02)
            self.assertIsNone(stereoCamera.getRawImage(stereo))
            np.testing.assert_allclose(stereo.getReturnStrengthArray(), strength, atol=1e-6)

    def test_capture_times_and_normals(self):
        rr = self.rr
        world, _, sensors = sensor_world()
        depth, normal = sensors.getSensor('depth'), sensors.getSensor('normal')
        image = rr.Camera.ShutterImage
        with rr.RayraiWindow(world, 32, 24, visible=False, shaderBinaryCacheDirectory=SHADER_CACHE) as viewer:
            camera = rr.Camera(viewer, depth)
            world.integrate()
            viewer.renderDepthPlaneDistance(depth, camera)
            self.assertEqual(camera.getSensorCaptureTime(image.LINEAR_DEPTH), world.getWorldTime())
            self.assertEqual(camera.getSensorCaptureTime(image.RETURN_STRENGTH), world.getWorldTime())
            self.assertTrue(np.isnan(camera.getSensorCaptureTime(image.SEGMENTATION)))
            camera.setSensorCaptureTime(image.LINEAR_DEPTH, 0.5)
            self.assertEqual(camera.getSensorCaptureTime(image.LINEAR_DEPTH), 0.5)

            normalCamera = rr.Camera(viewer, normal)
            viewer.renderNormals(normal, normalCamera)
            self.assertEqual(normalCamera.getSensorCaptureTime(image.NORMAL), world.getWorldTime())
            normals = normalCamera.readNormals()
            self.assertEqual(normals.shape, (24, 32, 3))
            self.assertEqual(normals.dtype, np.float32)
            np.testing.assert_allclose(normals[12, 16], [0., 0., 1.], atol=1e-4)

    def test_sensor_batch_renderer(self):
        rr = self.rr
        world, ground, sensors = sensor_world()
        with rr.RayraiWindow(world, 32, 24, visible=False, shaderBinaryCacheDirectory=SHADER_CACHE) as viewer:
            batch = rr.SensorBatchRenderer(viewer)
            index = batch.addWorld(world)
            depthIndex = batch.addDepthCamera(index, sensors.getSensor('depth'))
            batch.addDepthCamera(index, sensors.getSensor('stereo'))
            rgbIndex = batch.addRgbCamera(index, sensors.getSensor('rgb'))
            segIndex = batch.addSegmentationCamera(index, sensors.getSensor('seg'))
            with self.assertRaises(ValueError):
                batch.addWorld(world)
            randomization = rr.SensorBatchRenderer.AppearanceRandomization()
            randomization.seed = 7
            randomization.lightIntensityScale = rr.SensorBatchRenderer.Distribution.uniform(.5, 1.5)
            batch.setAppearanceRandomization(randomization)
            self.assertEqual(batch.appearanceRandomization().seed, 7)
            batch.randomizeAppearance(index, 3)
            first = batch.appearance(index)
            self.assertEqual(first.episode, 3)
            batch.randomizeAppearance(index, 3)
            np.testing.assert_array_equal(batch.appearance(index).lighting.lightColor,
                                          first.lighting.lightColor)
            batch.capture(index)
            batch.render()
            depth = batch.depthImage(depthIndex)
            self.assertEqual(depth.shape, (24, 32))
            self.assertAlmostEqual(float(depth[12, 16]), 3., delta=.01)
            self.assertEqual(batch.rgbImage(rgbIndex).shape, (24, 32, 4))
            objects, bodies, labels = batch.segmentationImages(segIndex)
            self.assertEqual(objects.shape, (24, 32))
            self.assertEqual(objects[12, 16], ground.getIndexInWorld())
            stereoGroups = [group for group in batch.depthGroups() if group.activeStereo]
            self.assertEqual(len(stereoGroups), 1)
            self.assertEqual(len(stereoGroups[0].returnStrength), 24 * 32)
            batch.writeDepthToSensor(depthIndex)
            np.testing.assert_allclose(np.asarray(sensors.getSensor('depth').getDepthArray()),
                                       depth.ravel(), atol=1e-6)
            batch.clearAppearance(index)
            cloud = rr.makeProceduralGaussianSplatCloud(256, 0, 1)
            scene = batch.addGaussianSplatScene(cloud)
            self.assertIn(batch.gaussianSplatBackend(),
                          (rr.GaussianSplatBackend.COMPUTE, rr.GaussianSplatBackend.TRANSFORM_FEEDBACK))
            self.assertTrue(batch.setGaussianSplatScenePose(scene, rr.GaussianSplatPose()))
            batch.capture(index)
            batch.render()
            self.assertTrue(batch.removeGaussianSplatScene(scene))
            self.assertFalse(batch.removeGaussianSplatScene(scene))

    def test_viewer_gaussian_splat_scene(self):
        rr, v = self.rr, self.viewer
        pose = rr.GaussianSplatPose()
        pose.position = [0., 0., 1.]
        pose.scale = .5
        options = rr.GaussianSplatSceneOptions()
        options.detectable = False
        scene = v.addGaussianSplatScene(rr.makeProceduralGaussianSplatCloud(512, 1, 3), pose, options)
        self.assertEqual(v.gaussianSplatSceneCount(), 1)
        self.assertTrue(v.render())
        self.assertTrue(v.setGaussianSplatScenePose(scene, rr.GaussianSplatPose()))
        settings = rr.GaussianSplatRenderSettings()
        settings.depthMode = rr.GaussianSplatDepthMode.EXPECTED
        v.setGaussianSplatRenderSettings(settings)
        self.assertEqual(v.gaussianSplatRenderSettings().depthMode, rr.GaussianSplatDepthMode.EXPECTED)
        self.assertTrue(v.removeGaussianSplatScene(scene))
        self.assertEqual(v.gaussianSplatSceneCount(), 0)
        v.setGaussianSplatRenderSettings(rr.GaussianSplatRenderSettings())

    def test_sync_rgb_and_depth_sensor_pose(self):
        world=raisim.World()
        robot=world.addArticulatedSystem(str(ROOT/'rsc/anymal_c/urdf/anymal_sensored.urdf'))
        sensors=robot.getSensorSet('depth_camera_front_camera_parent')
        with self.rr.RayraiWindow(world,32,32,visible=False) as viewer:
            camera=viewer.getCamera()
            for name in ('color','depth'):
                sensor=sensors.getSensor(name)
                self.rr.syncRaisimCameraPose(sensor,camera)
                np.testing.assert_allclose(camera.position,sensor.getPosition(),atol=1e-6)
                np.testing.assert_allclose(camera.front,sensor.getOrientation()[:,0],atol=1e-6)

    def test_multiple_contexts_and_close_invalidation(self):
        rr, first = self.rr, self.viewer
        with rr.RayraiWindow(self.world, 96, 64, visible=False,
                             shaderBinaryCacheDirectory='/tmp/raisimpy-rayrai-test-shaders') as second:
            second.setRenderQualityPreset(rr.RenderQualityPreset.Fast)
            camera = second.getCamera()
            for _ in range(2):
                with second.synchronousMeshLoading():
                    pass
            visual = second.addVisualBox('owned', .1, .1, .1)
            second.render()
            self.assertEqual(second.readRgba().shape, (64, 96, 4))
            first.render()
            self.assertEqual(first.readRgba().shape, (120, 160, 4))
            with self.assertRaises(ValueError):
                first.setTargetVisual(visual)
        for call in (camera.getPosition, visual.getPosition, second.render):
            with self.assertRaises(RuntimeError):
                call()
        second.close()
        self.assertTrue(first.render())

    def test_slider_and_cache_control(self):
        v = self.viewer
        slider = v.addSlider('test-slider', 0., 1., .3)
        self.assertAlmostEqual(v.getSlider(slider), .3, places=6)
        v.setSliderValue('test-slider', .6)
        self.assertAlmostEqual(v.getSliderValue('test-slider'), .6, places=6)
        v.invalidateExternalFrameCache(False)
        self.assertTrue(v.render())


if __name__ == '__main__':
    unittest.main()

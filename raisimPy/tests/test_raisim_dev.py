import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from raisim_dev.model import check_model
from raisim_dev.simplify import simplify


DROP = """<mujoco model="drop"><worldbody><geom name="floor" type="plane" size="2 2 .1"/>
<body name="ball" pos="0 0 .18"><freejoint/><geom type="sphere" size=".2" mass="1"/>
</body></worldbody></mujoco>"""
CUBE = """v 0 -1 -1
v 2 -1 -1
v 2 1 -1
v 0 1 -1
v 0 -1 1
v 2 -1 1
v 2 1 1
v 0 1 1
f 1 3 2
f 1 4 3
f 5 6 7
f 5 7 8
f 1 2 6
f 1 6 5
f 4 8 7
f 4 7 3
f 1 5 8
f 1 8 4
f 2 3 7
f 2 7 6
"""
MESH = """<robot name="test"><link name="box"><inertial><mass value="1"/>
<inertia ixx="1" iyy="1" izz="1"/></inertial><collision>
<origin xyz="1 2 3" rpy="0 0 1.5707963267948966"/>
<geometry><mesh filename="cube.obj" scale="0.5 1 1"/></geometry></collision></link></robot>"""


class DeveloperTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.scene = self.write("drop.xml", DROP)

    def write(self, name, contents):
        path = self.folder / name
        path.write_text(contents, encoding="utf-8")
        return path

    def test_initial_penetration(self):
        result = check_model(self.scene)
        self.assertTrue(result["native_checked"], result)
        self.assertAlmostEqual(result["issues"][0]["depth_m"], 0.02)
        self.assertEqual(result["issues"][0]["object_and_link_indices"], [[0, 0], [1, 0]])
        self.assertEqual(check_model(self.scene, tolerance=.03)["issues"], [])

    def test_invalid_inertia(self):
        for bad in ['ixx="3"', 'ixx="1" ixy="2"', 'ixx="nan"']:
            report = check_model(self.write("bad.urdf", MESH.replace('ixx="1"', bad)))
            self.assertEqual(report["issues"][0]["code"], "invalid_inertia")
            self.assertFalse(report["native_checked"])

    def test_mjcf_inertia_and_mass(self):
        scene = """<mujoco><worldbody><body><inertial mass="3" diaginertia="1 1 1"/>
          <body><inertial mass=".001" fullinertia="1 1 1 0 0 2"/></body></body></worldbody></mujoco>"""
        result = check_model(self.write("mass.xml", scene))
        self.assertEqual([i["code"] for i in result["issues"]], ["invalid_inertia", "mass_ratio"])

    def test_fit(self):
        self.write("cube.obj", CUBE)
        source = self.write("model.urdf", MESH)
        target = self.folder / "out.urdf"
        report = simplify(source, target, 0)
        self.assertEqual(report["replaced"], 1)
        root = ET.parse(target)
        self.assertEqual(root.find(".//box").get("size"), "1 2 2")
        self.assertEqual(root.find(".//origin").get("xyz"), "1 2.5 3")
        self.assertEqual(source.read_text(), MESH)
        self.assertTrue(check_model(target)["native_checked"])
        with self.assertRaises(ValueError):
            simplify(source, source, 1)

    def test_keep_unverified_mesh(self):
        for i, mesh in enumerate([CUBE[:-8], CUBE.replace("v 2 1 1", "v 1.8 1 1")]):
            self.write("cube.obj", mesh)
            target = self.folder / f"out{i}.urdf"
            report = simplify(self.write("model.urdf", MESH), target, .001)
            self.assertEqual(report["replaced"], 0)
            self.assertIsNotNone(ET.parse(target).find(".//mesh"))

    def test_health(self):
        result = check_model(self.scene, steps=10)
        self.assertTrue(result["native_checked"], result)
        a, b = result["health"]["baseline"], result["health"]["half_step"]
        self.assertAlmostEqual(a["steps"] * a["dt_s"], b["steps"] * b["dt_s"])
        self.assertGreater(a["solve_steps"], 0)
        self.assertGreater(a["peak_iterations"], 0)
        self.assertIn("initial overlap", result["health"]["recommendations"][0])

    def test_replay_with_control_and_divergence(self):
        from raisim_dev.recording import record, replay
        path = self.folder / "run.jsonl"
        record(self.scene, path, 30, dt=.001,
               commands=lambda i, w: [{"object": 1, "force": [i, 0, 0, 0, 0, 0]}])
        self.scene.unlink()
        self.assertTrue(replay(path)["matched"])
        rows = path.read_text().splitlines()
        frame = json.loads(rows[4])
        frame["state"][0][0][0] += .01
        rows[4] = json.dumps(frame)
        path.write_text("\n".join(rows))
        self.assertEqual(replay(path)["step"], 1)
        self.assertTrue(replay(path, .02)["matched"])
        path.write_text("\n".join(rows[:2]))
        self.assertIn("stopped", replay(path)["difference"])

    def test_asset_bundle(self):
        from raisim_dev.recording import record, replay
        mesh = self.write("cube.obj", CUBE)
        model = self.write("model.urdf", MESH)
        target = self.folder / "mesh.jsonl"
        self.assertEqual(record(model, target, 3)["assets"], 1)
        mesh.unlink()
        model.unlink()
        self.assertTrue(replay(target)["matched"])
        data = target.read_text().replace('"cube.obj":', '"../outside.obj":')
        target.write_text(data)
        with self.assertRaises(ValueError):
            replay(target)

    def test_physics_gallery(self):
        from raisim_dev.gallery import gallery, GRAVITY
        out = self.folder / "validation.html"
        results = gallery(out)
        coarse, _, fine = results["runs"]
        expected = 10 - GRAVITY / 2
        self.assertAlmostEqual(fine["height"], expected, places=9)
        self.assertLess(abs(fine["period"] - results["analytical_period_s"]),
                        abs(coarse["period"] - results["analytical_period_s"]))
        self.assertAlmostEqual(fine["velocity"], -GRAVITY, places=9)
        self.assertLess(abs(fine["period"] - results["analytical_period_s"]), 1e-5)
        self.assertLess(abs(fine["period"] - results["measured_period_s"]), .002)
        self.assertEqual(out.read_text(encoding="utf-8").count("<article>"), 4)

    def test_diagnostics(self):
        from raisim_dev.diagnostics import diagnostics
        mj = ET.fromstring("""<mujoco><option integrator="RK4" timestep=".001" iterations="50"/>
          <equality><weld/><joint joint1="a" joint2="b" polycoef="0 1 0 0 0"/></equality>
          <actuator><motor joint="a"/></actuator></mujoco>""")
        self.assertEqual([r["code"] for r in diagnostics(mj)],
                         ["approximated_integrator", "ignored_attribute", "unsupported_equality", "ignored_element"])
        robot = ET.fromstring('<robot><transmission name="drive"/><gazebo/></robot>')
        self.assertEqual(diagnostics(robot)[0]["where"], "robot/transmission[drive]")
        self.assertEqual(len(diagnostics(robot)), 2)

    def test_cli_json_and_exit_codes(self):
        import subprocess
        import sys
        command = [sys.executable, "-m", "raisim_dev"]
        self.scene.write_text(DROP.replace("<worldbody>", '<option integrator="RK4"/><worldbody>'))
        output = str(self.folder / "cli.jsonl")
        record = subprocess.run(command + ["record", str(self.scene), output, "--steps", "5"],
                                capture_output=True, check=True)
        self.assertEqual(json.loads(record.stdout)["steps"], 5)
        invalid = self.write("broken.xml", "<invalid/>")
        failure = subprocess.run(command + ["validate", str(invalid)], capture_output=True)
        self.assertEqual(failure.returncode, 1)
        self.assertEqual(json.loads(failure.stdout)["issues"][0]["code"], "invalid_model")

    def test_massless_markers(self):
        xml = """<mujoco><worldbody><body name="root"><inertial mass="0" pos="0 0 0" diaginertia="0 0 0"/>
        <body name="arm"><joint name="pin" axis="0 1 0"/>
        <inertial mass="1" pos=".2 0 0" diaginertia=".01 .01 .01"/>
        </body></body></worldbody></mujoco>"""
        result = check_model(self.write("fixed.xml", xml))
        self.assertTrue(result["native_checked"], result)
        self.assertEqual(result["issues"], [])
        invalid = xml.replace('diaginertia="0 0 0"', 'diaginertia="1 1 1"')
        self.assertEqual(check_model(self.write("bad.xml", invalid))["issues"][0]["code"], "invalid_inertia")
        moving = xml.replace('<body name="root">', '<body name="root"><freejoint/>')
        self.assertEqual(check_model(self.write("moving.xml", moving))["issues"][0]["code"], "invalid_mass")

    def test_binary_stl_and_sphere_budget(self):
        import struct
        from raisim_dev.simplify import triangles
        path = self.write("cube.obj", CUBE)
        data = b"".join(struct.pack("<12fH", 0., 0., 0., *tri.flatten(), 0) for tri in triangles(path))
        (self.folder / "cube.stl").write_bytes(bytes(80) + struct.pack("<I", 12) + data)
        source = self.write("box.urdf", MESH.replace("cube.obj", "cube.stl"))
        report = simplify(source, self.folder / "proxy.urdf", 0.)
        self.assertEqual(report["meshes"][0]["replacement"], "box")
        octahedron = """v 1 0 0
v -1 0 0
v 0 1 0
v 0 -1 0
v 0 0 1
v 0 0 -1
f 1 3 5
f 3 2 5
f 2 4 5
f 4 1 5
f 3 1 6
f 2 3 6
f 4 2 6
f 1 4 6
"""
        self.write("cube.obj", octahedron)
        source = self.write("sphere.urdf", MESH.replace('scale="0.5 1 1"', 'scale="1 1 1"'))
        self.assertEqual(simplify(source, self.folder / "keep.urdf", .42)["replaced"], 0)
        row = simplify(source, self.folder / "accept.urdf", .43)["meshes"][0]
        self.assertEqual(row["replacement"], "sphere")
        self.assertAlmostEqual(row["bound_m"], 1 - 1 / 3**.5)

    def test_merged_mass_ratio(self):
        xml = """<robot name="weld">
        <link name="base"><inertial><mass value="10"/><inertia ixx="1" iyy="1" izz="1"/></inertial></link>
        <link name="arm"><inertial><mass value="1"/><inertia ixx=".1" iyy=".1" izz=".1"/></inertial></link>
        <link name="marker"><inertial><mass value=".001"/><inertia ixx="0" iyy="0" izz="0"/></inertial></link>
        <joint name="pivot" type="continuous"><parent link="base"/><child link="arm"/><axis xyz="1 0 0"/></joint>
        <joint name="weld" type="fixed"><parent link="arm"/><child link="marker"/></joint>
        </robot>"""
        path = self.write("weld.urdf", xml)
        self.assertEqual(check_model(path, static_only=True)["issues"][0]["code"], "mass_ratio")
        report = check_model(path)
        self.assertTrue(report["native_checked"], report)
        self.assertEqual(report["issues"], [])
        self.assertEqual(check_model(path, mass_ratio=5)["issues"][0]["code"], "mass_ratio")

    def test_recording_incomplete_before_input(self):
        from raisim_dev.recording import record, replay
        path = self.folder / "partial.jsonl"

        def interrupted(i, world):
            if i == 1:
                raise RuntimeError("stopped")
            return []

        with self.assertRaises(RuntimeError):
            record(self.scene, path, 3, commands=interrupted)
        result = replay(path)
        self.assertFalse(result["matched"])
        self.assertEqual(result["step"], 1)
        self.assertIn("before input", result["difference"])

    def test_nonportable_references(self):
        from raisim_dev.recording import record
        for xml in [MESH.replace("cube.obj", r"meshes\cube.obj"),
                    MESH.replace('<link name="box">', '<link name="box" sensor="cam.xml">'),
                    MESH.replace('</robot>', '<actuator file="a.xml"/></robot>'),
                    r'<mujoco><compiler meshdir="a\b"/><asset><mesh file="box.stl"/></asset></mujoco>']:
            out = self.folder / "invalid.jsonl"
            with self.assertRaises(ValueError):
                record(self.write("invalid.xml", xml), out, 1)
            self.assertFalse(out.exists())

    def test_symlink_and_ignored_plugins(self):
        from raisim_dev.recording import record, replay
        obj = self.write("store.obj", CUBE)
        try:
            (self.folder / "cube.obj").symlink_to(obj)
        except OSError as exc:
            self.skipTest(str(exc))
        source = self.write("model.urdf", MESH.replace("</robot>",
                            '<gazebo><plugin filename="unused.so"/></gazebo></robot>'))
        out = self.folder / "run.jsonl"
        record(source, out, 2)
        obj.unlink()
        self.assertIn("cube.obj", json.loads(out.read_text().splitlines()[0])["files"])
        self.assertTrue(replay(out)["matched"])

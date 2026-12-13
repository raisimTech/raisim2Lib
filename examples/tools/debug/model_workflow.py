"""Run the RaiSim development tools on a deliberately overlapping ball and floor."""
import argparse
import json
from pathlib import Path
import tempfile
from time import perf_counter

from raisim_dev.diagnostics import diagnostics
from raisim_dev.gallery import gallery
from raisim_dev.model import check_model, read_model
from raisim_dev.recording import record, replay
from raisim_dev.simplify import simplify


DROP = """<mujoco model="drop"><option timestep="0.001" integrator="RK4"/>
<worldbody><geom type="plane" size="2 2 .1"/>
<body name="ball" pos="0 0 .18"><freejoint/>
<geom type="sphere" size=".2" mass="1"/></body></worldbody></mujoco>"""
BOX = """<robot name="box"><link name="box"><inertial><mass value="1"/>
<inertia ixx="0.006" iyy="0.006" izz="0.006"/></inertial>
<collision><geometry><mesh filename="box.obj"/></geometry></collision></link></robot>"""


def write_cube(path):
    vertices = [f"v {x} {y} {z}" for z in (-.1, .1) for y in (-.1, .1) for x in (-.1, .1)]
    for a, b, c, d in [(1, 3, 4, 2), (5, 6, 8, 7), (1, 2, 6, 5),
                       (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)]:
        vertices.extend([f"f {a} {b} {c}", f"f {a} {c} {d}"])
    path.write_text("\n".join(vertices) + "\n", encoding="ascii")


def run(folder, steps):
    scene = folder / "drop.xml"
    scene.write_text(DROP, encoding="utf-8")
    box = folder / "box.urdf"
    box.write_text(BOX, encoding="utf-8")
    write_cube(folder / "box.obj")
    trace = folder / "drop.jsonl"
    metrics = {}
    results = {}

    def measure(name, operation, *args, **kwargs):
        start = perf_counter()
        results[name] = operation(*args, **kwargs)
        metrics[name] = round((perf_counter() - start) * 1000, 3)

    def control(i, world):
        return [{"object": 1, "force": [1. if i < 10 else 0., 0., 0., 0., 0., 0.]}]

    measure("validate", check_model, scene)
    measure("simplify", simplify, box, folder / "fast.urdf", .0001)
    measure("health", check_model, scene, steps=steps)
    measure("record", record, scene, trace, steps, commands=control)
    measure("replay", replay, trace)
    measure("gallery", gallery, folder / "validation.html")
    measure("diagnose", diagnostics, read_model(scene))
    if (not results["replay"]["matched"] or not results["health"]["native_checked"]
            or results["simplify"]["replaced"] != 1 or not results["validate"]["native_checked"]):
        raise RuntimeError(results)
    return {"elapsed_ms": metrics, "reports": results}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, help="Create a new directory and keep the reports")
    cli.add_argument("--steps", type=int, default=250)
    args = cli.parse_args()
    if args.output:
        args.output.mkdir()
        report = run(args.output, args.steps)
        (args.output / "reports.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            report = run(Path(tmp), args.steps)
    print(json.dumps(report["elapsed_ms"], indent=2))

"""Portable, stepwise JSON Lines recordings for trusted URDF and MJCF models."""
import base64
import json
import math
from pathlib import Path, PureWindowsPath
import posixpath
import tempfile

import numpy as np
import raisimpy as rs

from .model import read_model
from .probe import contacts, load_world, objects


FORMAT = "raisim-replay-1"


def check_relative(relative):
    if PureWindowsPath(relative).anchor or ":" in relative or "\\" in relative:
        raise ValueError(f"Expected a portable relative path: {relative}")


def contained(root, relative):
    check_relative(relative)
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError(f"File outside asset root: {relative}")
    return path


def asset_paths(model):
    if model.tag == "robot":
        if model.find("link[@sensor]") is not None or model.find("actuator[@file]") is not None:
            raise ValueError("Expand external sensor and actuator XML before recording")
        for kind in ("collision", "visual"):
            for mesh in model.findall(f"link/{kind}/geometry/mesh"):
                yield "", mesh.attrib["filename"]
        for texture in model.findall(".//material/texture[@filename]"):
            yield "", texture.get("filename")
    else:
        if model.find(".//include") is not None:
            raise ValueError("Expand included XML before recording")
        compiler = model.find("compiler")
        for element in model.findall("asset/*[@file]"):
            if element.tag not in ("mesh", "texture", "hfield"):
                raise ValueError(f"Unsupported external asset on {element.tag}")
            directory = ""
            if compiler is not None:
                attr = "texturedir" if element.tag == "texture" else "meshdir"
                directory = compiler.get(attr, compiler.get("assetdir", ""))
            yield directory, element.get("file")


def bundle(source, asset_root):
    source = Path(source).resolve()
    root = source.parent if asset_root is None else Path(asset_root).resolve()
    name = source.relative_to(root).as_posix()
    check_relative(name)
    files = {name: source}
    for directory, value in asset_paths(read_model(source)):
        check_relative(directory)
        check_relative(value)
        relative = posixpath.join(posixpath.dirname(name), directory, value)
        # Preserve the spelling used by the model, even when a symlink supplies the bytes.
        key = posixpath.normpath(relative)
        item = contained(root, relative)
        if key.startswith("../") or key == ".." or (key in files and files[key] != item):
            raise ValueError(f"Ambiguous or escaping asset reference: {relative}")
        files[key] = item
    return name, {key: base64.b64encode(path.read_bytes()).decode("ascii") for key, path in files.items()}


def unpack(header, folder):
    if header["format"] != FORMAT:
        raise ValueError("Unsupported recording format")
    for filename, encoded in header["files"].items():
        target = contained(folder, filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as out:
            out.write(base64.b64decode(encoded, validate=True))
    model = contained(folder, header["model"])
    if bundle(model, folder) != (header["model"], header["files"]):
        raise ValueError("Inconsistent asset manifest")
    return model


def snapshot(world, bodies):
    state = []
    for body in bodies:
        if isinstance(body, rs.ArticulatedSystem):
            vectors = [body.getGeneralizedCoordinate(), body.getGeneralizedVelocity()]
        elif body.getBodyType() != rs.BodyType.STATIC:
            vectors = [body.getPosition(), body.getQuaternion(), body.getLinearVelocity(), body.getAngularVelocity()]
        else:
            continue
        state.append([v.tolist() for v in vectors])
    pairs = [[i, c.getPairObjectIndex(), c.getlocalBodyIndex(), c.getDepth(), c.getImpulse().tolist()]
             for i, c in contacts(bodies)]
    return {"time": world.getWorldTime(), "state": state, "contacts": pairs,
            "iterations": world.getContactSolver().getLoopCounter() if world.getContactProblem() else 0}


def vector(values, size):
    data = np.asarray(values, dtype=float)
    if data.shape != (size,) or not np.isfinite(data).all():
        raise ValueError(f"Expected {size} finite values")
    return data


def apply(bodies, commands):
    for command in commands:
        index = command["object"]
        if not isinstance(index, int) or not 0 <= index < len(bodies):
            raise ValueError("Unknown object index")
        body = bodies[index]
        if not isinstance(body, rs.ArticulatedSystem):
            raise ValueError("Commands require an articulated system")
        if set(command) == {"object", "force"}:
            body.setGeneralizedForce(vector(command["force"], body.getDOF()))
        elif set(command) == {"object", "q", "v"}:
            body.setState(vector(command["q"], body.getGeneralizedCoordinateDim()),
                          vector(command["v"], body.getDOF()))
        else:
            raise ValueError("Expected a force or a q/v command")


def record(source, output, steps, *, commands=None, asset_root=None, dt=None):
    """commands(step, world) returns a list of declarative inputs, without mutating world."""
    if steps < 1 or (dt is not None and (not math.isfinite(dt) or dt <= 0)):
        raise ValueError("Expected positive steps and time step")
    name, files = bundle(source, asset_root)
    with tempfile.TemporaryDirectory() as tmp:
        header = {"format": FORMAT, "version": rs.__version__, "model": name,
                  "files": files, "steps": steps, "dt": dt}
        world = load_world(unpack(header, Path(tmp).resolve()))
        if dt is not None:
            world.setTimeStep(dt)
        bodies = objects(world)
        with Path(output).open("x", encoding="utf-8") as out:
            def emit(value):
                out.write(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n")
                out.flush()

            emit(header)
            for i in range(steps):
                inputs = commands(i, world) if commands else []
                emit({"step": i, "inputs": inputs})
                apply(bodies, inputs)
                world.integrate()
                emit(snapshot(world, bodies))
    return {"steps": steps, "assets": len(files) - 1, "bytes": Path(output).stat().st_size}


def matches(a, b, tolerance):
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(matches(x, y, tolerance) for x, y in zip(a, b))
    if isinstance(a, float):
        return isinstance(b, (int, float)) and math.isclose(a, b, abs_tol=tolerance, rel_tol=0.)
    return a == b


def replay(path, tolerance=0.):
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Expected a finite nonnegative tolerance")
    with tempfile.TemporaryDirectory() as tmp, Path(path).open(encoding="utf-8") as stream:
        header = json.loads(stream.readline())
        if type(header["steps"]) is not int or header["steps"] <= 0:
            raise ValueError("Invalid step count")
        world = load_world(unpack(header, Path(tmp).resolve()))
        if header["dt"] is not None:
            if not math.isfinite(header["dt"]) or header["dt"] <= 0:
                raise ValueError("Invalid time step")
            world.setTimeStep(header["dt"])
        bodies = objects(world)
        result = {"recorded_version": header["version"], "version": rs.__version__, "matched": False}
        for i in range(header["steps"]):
            line = stream.readline()
            if not line:
                return dict(result, step=i, difference="Recording stopped before input")
            command = json.loads(line)
            if command["step"] != i:
                raise ValueError(f"Out-of-order input at step {i}")
            apply(bodies, command["inputs"])
            world.integrate()
            line = stream.readline()
            if not line:
                return dict(result, step=i, difference="Recording stopped after input. Replay completed this step.")
            expected = json.loads(line)
            for key, value in snapshot(world, bodies).items():
                if not matches(value, expected[key], tolerance):
                    return dict(result, step=i, difference=key, expected=expected[key], actual=value)
        if stream.read().strip():
            raise ValueError("Unexpected trailing frames")
        return dict(result, matched=True, steps=header["steps"])

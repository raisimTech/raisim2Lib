"""Model checks that run before native import, then in an isolated RaiSim world."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np


def read_model(path):
    # Some distributed URDFs have an extra declaration after the license header.
    text = Path(path).read_text(encoding="utf-8-sig")
    root = ET.fromstring(re.sub(r"<\?xml\s+[^?]*\?>", "", text),
                         parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    if root.tag not in ("robot", "mujoco"):
        raise ValueError("Expected a URDF <robot> or MJCF <mujoco> root")
    return root


def issue(code, where, message, severity="warning", **data):
    return dict(code=code, where=where, message=message, severity=severity, **data)


def inertia_values(node, urdf):
    if urdf:
        tensor = node.find("inertia")
        if tensor is None:
            raise ValueError("Missing inertia tensor")
        values = [float(tensor.attrib[k]) for k in ("ixx", "iyy", "izz")]
        values.extend(float(tensor.get(k, "0")) for k in ("ixy", "ixz", "iyz"))
    else:
        keys = [k for k in ("diaginertia", "fullinertia") if k in node.attrib]
        if len(keys) != 1:
            raise ValueError("Provide exactly one of diaginertia or fullinertia")
        values = list(map(float, node.get(keys[0]).split()))
        if len(values) != (3 if keys[0] == "diaginertia" else 6):
            raise ValueError("Expected three diagonal or six full inertia entries")
    if not np.isfinite(values).all():
        raise ValueError("Non-finite inertia")
    a, b, c, d, e, f = (values + [0.] * 3)[:6]
    return np.linalg.eigvalsh([[a, d, e], [d, b, f], [e, f, c]])


def mass_warning(masses, limit):
    if len(masses) < 2:
        return []
    lo, hi = min(masses), max(masses)
    ratio = hi[0] / lo[0]
    if ratio <= limit:
        return []
    return [issue("mass_ratio", f"{hi[1]} / {lo[1]}",
                  f"Mass ratio {ratio:.4g} exceeds {limit:g}. Check units and tiny moving links.")]


def inspect_model(root, limit):
    urdf = root.tag == "robot"
    issues, masses = [], []
    bodies = root.findall("link" if urdf else "worldbody//body")
    if not bodies and (urdf or root.find("worldbody") is None) and root.find("include") is None:
        issues.append(issue("empty_model", root.tag, "Missing links or worldbody", "error"))
    movable = {j.find("child").get("link") for j in root.findall("joint")
               if j.get("type") != "fixed" and j.find("child") is not None}
    fixed = {j.find("child").get("link") for j in root.findall("joint")
             if j.get("type") == "fixed" and j.find("child") is not None}
    for i, body in enumerate(bodies):
        name = body.get("name", f"{body.tag}[{i}]")
        node = body.find("inertial")
        if node is None:
            if name in movable:
                issues.append(issue("missing_inertial", name, "Check the moving link's mass and inertia."))
            continue
        is_fixed = (name == "world" or name in fixed) if urdf else (
            body.find("joint") is None and body.find("freejoint") is None)
        massless = False
        try:
            source = node.find("mass") if urdf else node
            if source is None:
                raise ValueError("Missing mass")
            mass = float(source.get("value" if urdf else "mass", "nan"))
            massless = mass == 0 and is_fixed
            if not math.isfinite(mass) or (mass <= 0 and not massless):
                raise ValueError("Expected a positive finite mass")
            if not massless:
                masses.append((mass, name))
        except ValueError as exc:
            issues.append(issue("invalid_mass", name, str(exc), "error"))
        try:
            low, mid, high = inertia_values(node, urdf)
            if massless:
                if low != 0 or high != 0:
                    raise ValueError("Massless fixed bodies need zero inertia")
                continue
            if low < 0 or not np.isfinite([low, mid, high]).all() or (low == 0 and not (urdf and is_fixed)):
                raise ValueError("Principal moments must be finite and positive")
            if high > (low + mid) * (1 + 1e-10):
                raise ValueError("Largest principal moment exceeds the sum of the other two")
        except (KeyError, ValueError, np.linalg.LinAlgError) as exc:
            issues.append(issue("invalid_inertia", name, f"{exc}. Check the tensor about the center of mass.", "error"))
    return issues + mass_warning(masses, limit)


def check_model(path, *, mass_ratio=1000., tolerance=1e-5, steps=0, static_only=False):
    if not math.isfinite(mass_ratio) or mass_ratio <= 1 or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Expected a mass ratio above one and a nonnegative penetration tolerance")
    if steps < 0 or (static_only and steps):
        raise ValueError("Health checks require a native run")
    path = Path(path).resolve()
    report = {"model": path.name, "native_checked": False, "issues": []}
    issues = report["issues"]
    try:
        root = read_model(path)
        from .diagnostics import diagnostics
        issues.extend(diagnostics(root))
        issues.extend(inspect_model(root, mass_ratio))
    except (OSError, ValueError, ET.ParseError) as exc:
        issues.append(issue("invalid_model", path.name, str(exc), "error"))
    if static_only or any(i["severity"] == "error" for i in issues):
        return report
    # A native fatal callback can terminate the interpreter on invalid input.
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / "result.json"
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
        try:
            run = subprocess.run([sys.executable, "-m", "raisim_dev.probe", str(path), str(result),
                                  str(tolerance), str(steps), str(mass_ratio)],
                                 capture_output=True, env=env, timeout=120)
        except subprocess.TimeoutExpired:
            issues.append(issue("timeout", path.name, "Native check exceeded 120 seconds", "error"))
            return report
        log = (run.stdout + run.stderr).decode(errors="replace").strip()
        log = re.sub(r"\x1b\[[0-9;]*m", "", log)
        log = "\n".join(dict.fromkeys(log.splitlines()))
        if run.returncode or not result.exists():
            issues.append(issue("native_error", path.name, log[-2000:] or f"Exit {run.returncode}", "error"))
        else:
            native = json.loads(result.read_text(encoding="utf-8"))
            # The native masses include inertia aggregation across welded links.
            issues[:] = [i for i in issues if i["code"] != "mass_ratio"]
            issues.extend(native.pop("issues"))
            report.update(native, native_checked=True)
            if log:
                report["loader_output"] = log[-4000:]
    return report

"""Fit enclosing primitives to closed URDF collision meshes with a distance bound."""
from collections import Counter
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np

from .model import read_model


def triangles(path):
    if path.suffix.lower() == ".obj":
        vertices, faces = [], []
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.partition("#")[0].split()
            if not parts:
                continue
            if parts[0] == "v":
                if len(parts) != 4:
                    raise ValueError("Expected xyz vertices")
                vertices.append(list(map(float, parts[1:])))
            elif parts[0] == "f":
                if len(parts) != 4:
                    raise ValueError("Triangulate OBJ faces first")
                indices = [int(v.partition("/")[0]) for v in parts[1:]]
                if any(not i or abs(i) > len(vertices) for i in indices):
                    raise ValueError("Invalid face index")
                faces.append([vertices[i - 1 if i > 0 else i] for i in indices])
        return np.asarray(faces)
    if path.suffix.lower() == ".stl":
        raw = path.read_bytes()
        if len(raw) >= 84 and 84 + struct.unpack_from("<I", raw, 80)[0] * 50 == len(raw):
            return np.ndarray((len(raw[84:]) // 50, 3, 3), dtype="<f4", buffer=raw,
                              offset=96, strides=(50, 12, 4)).astype(float)
        lines = (line.split() for line in raw.decode("ascii").splitlines())
        return np.array([list(map(float, v[1:])) for v in lines if v and v[0] == "vertex"]).reshape(-1, 3, 3)
    raise ValueError("Only triangulated OBJ and STL meshes are supported")


def fit(faces):
    if faces.ndim != 3 or faces.shape[1:] != (3, 3) or len(faces) < 4 or not np.isfinite(faces).all():
        raise ValueError("Expected a finite triangular surface")
    vertices, ids = np.unique(faces.reshape(-1, 3), axis=0, return_inverse=True)
    edges = Counter((a, b) for tri in ids.reshape(-1, 3)
                    for a, b in zip(tri, (tri[1], tri[2], tri[0])))
    if any(a == b or n != 1 or edges[b, a] != 1 for (a, b), n in edges.items()):
        raise ValueError("Surface is open or inconsistently oriented")
    lo, hi = vertices.min(0), vertices.max(0)
    center, half = (hi + lo) / 2, (hi - lo) / 2
    local = faces - center
    normals = np.cross(local[:, 1] - local[:, 0], local[:, 2] - local[:, 0])
    offsets = np.einsum("ij,ij->i", normals, local[:, 0])
    if not (np.all(offsets > 0) or np.all(offsets < 0)):
        raise ValueError("No verified interior center for this mesh")
    # Every face plane lies outside the scaled inner box and the inner sphere.
    # The paired outer primitives contain all vertices. The radial gap bounds
    # the bidirectional surface distance, including between mesh vertices.
    offsets = abs(offsets)
    scale = min(1., float(np.min(offsets / (abs(normals) @ half))))
    radius = float(np.linalg.norm(vertices - center, axis=1).max())
    inner = float(np.min(offsets / np.linalg.norm(normals, axis=1)))
    box_error = float(np.linalg.norm(half) * (1 - scale))
    sphere_error = max(0., radius - inner)
    if not np.isfinite([radius, inner, box_error, scale]).all() or min(half) <= 0:
        raise ValueError("Degenerate geometry")
    if sphere_error < box_error:
        return center, "sphere", {"radius": str(radius)}, sphere_error
    return center, "box", {"size": vector_text(2 * half)}, box_error


def vector_text(values):
    return " ".join(format(float(v), ".17g") for v in values)


def vector(node, key, default):
    values = np.array(list(map(float, node.get(key, default).split())))
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError(f"Invalid {key}")
    return values


def rotated_center(origin, center):
    if set(origin.attrib) - {"rpy", "xyz"}:
        raise ValueError("Only xyz and rpy origins are supported")
    roll, pitch, yaw = vector(origin, "rpy", "0 0 0")
    cr, cp, cy = np.cos([roll, pitch, yaw])
    sr, sp, sy = np.sin([roll, pitch, yaw])
    rotation = np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                         [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr], [-sp, cp*sr, cp*cr]])
    return vector(origin, "xyz", "0 0 0") + rotation @ center


def simplify(source, target, budget):
    source, target = Path(source).resolve(), Path(target).resolve()
    if source.parent != target.parent or target.exists():
        raise ValueError("Choose a new file beside the URDF to preserve asset references")
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Expected a finite nonnegative budget in metres")
    root = read_model(source)
    if root.tag != "robot":
        raise ValueError("Collision rewriting requires a URDF")
    results = []
    for link in root.findall("link"):
        for collision in link.findall("collision"):
            geometry = collision.find("geometry")
            mesh = collision.find("geometry/mesh")
            if mesh is None:
                continue
            filename = mesh.get("filename", "")
            row = dict(link=link.get("name"), file=filename, replacement=None)
            results.append(row)
            try:
                if set(mesh.attrib) - {"filename", "scale"} or len(geometry) != 1:
                    raise ValueError("Mesh has additional collision properties")
                faces = triangles(source.parent / filename)
                center, shape, params, error = fit(faces * vector(mesh, "scale", "1 1 1"))
                row.update(triangles=len(faces), bound_m=error)
                if error > budget:
                    row["reason"] = "Distance bound exceeds budget"
                    continue
                origin = collision.find("origin")
                if origin is None:
                    origin = ET.Element("origin")
                    collision.insert(0, origin)
                origin.set("xyz", vector_text(rotated_center(origin, center)))
                geometry.remove(mesh)
                ET.SubElement(geometry, shape, params)
                row["replacement"] = shape
            except (ValueError, OSError, IndexError) as exc:
                row["reason"] = str(exc)
    with target.open("xb") as out:
        ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    return {"budget_m": budget, "meshes": results,
            "replaced": sum(r["replacement"] is not None for r in results)}

"""Native checks. Invoke through check_model to contain native loader failures."""
import json
import os
from pathlib import Path
import sys

import raisimpy as rs

from .model import issue, mass_warning, read_model


def new_world():
    key = os.environ.get("RAISIM_ACTIVATION_KEY")
    if key:
        rs.World.setActivationKey(key)
    return rs.World()


def load_world(path):
    world = new_world()
    if read_model(path).tag == "robot":
        world.addArticulatedSystem(str(path))
    else:
        world.loadMjcfFile(str(path))
    return world


def objects(world):
    return [world.getObject(i) for i in range(world.getObjectCount())]


def contacts(bodies):
    for i, body in enumerate(bodies):
        for c in body.getContacts():
            if not c.skip():
                yield i, c


def probe(path, tolerance, mass_ratio):
    world = load_world(path)
    bodies = objects(world)
    masses, names = [], []
    for index, body in enumerate(bodies):
        name = body.getName() or f"{type(body).__name__}[{index}]"
        names.append(name)
        if isinstance(body, rs.ArticulatedSystem):
            masses.extend((m, f"{name}/{link}") for m, link in zip(body.getMass(), body.getBodyNames()) if m > 0)
        elif body.getBodyType() == rs.BodyType.DYNAMIC:
            masses.append((body.getMass(0), name))
    issues = mass_warning(masses, mass_ratio)
    report = {"objects": len(bodies), "issues": issues}
    def label(index, link):
        body = bodies[index]
        name = names[index]
        if isinstance(body, rs.ArticulatedSystem):
            links = body.getBodyNames()
            if 0 <= link < len(links) and links[link] != name:
                name += "/" + links[link]
        return name

    deepest = {}
    world.integrate1()
    try:
        for _, c in contacts(bodies):
            depth = -c.getDepth()
            if depth <= tolerance:
                continue
            pair = tuple(sorted((h.objectIndex, h.localIdx)
                                for h in (c.getCollisionBodyA(), c.getCollisionBodyB())))
            deepest[pair] = max(depth, deepest.get(pair, 0.))
    finally:
        world.discardPendingStep()
    for (a, b), depth in deepest.items():
        issues.append(issue("initial_penetration", f"{label(*a)} / {label(*b)}",
                            f"Overlap {depth:.6g} m. Check initial poses and collision origins.",
                            depth_m=depth, object_and_link_indices=[a, b]))
    return report


if __name__ == "__main__":
    _, source, target, tolerance, steps, ratio = sys.argv
    result = probe(source, float(tolerance), float(ratio))
    if int(steps):
        from .health import health
        result["health"] = health(source, int(steps), result["issues"])
    Path(target).write_text(json.dumps(result, allow_nan=False), encoding="utf-8")

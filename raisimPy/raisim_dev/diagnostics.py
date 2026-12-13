"""Explicit import differences for RaiSim's URDF and MJCF loaders."""
from .model import issue


def diagnostics(root):
    results = []
    urdf = root.tag == "robot"
    ignored = {
        "transmission": "Configure the actuator or controller in RaiSim.",
        "gazebo": "Translate Gazebo extensions into RaiSim properties.",
        "safety_controller": "Implement soft limits in the controller.",
        "calibration": "Apply the calibration offset to the initial joint coordinates.",
    } if urdf else {
        "actuator": "Recreate the actuator inputs in RaiSim.",
        "sensor": "Configure RaiSim sensors explicitly.",
        "keyframe": "Set the initial generalized state explicitly.",
    }

    def visit(node, path):
        tag = node.tag
        if tag in ignored:
            results.append(issue("ignored_element", path, ignored[tag]))
        if not urdf:
            if tag == "option" and node.get("integrator", "Euler") not in ("Euler", "euler"):
                results.append(issue("approximated_integrator", path,
                                     "RaiSim uses its own integrator.", requested=node.get("integrator")))
            attrs = {"option": ("solver", "iterations", "tolerance", "cone", "jacobian"),
                     "geom": ("solref", "solimp", "condim", "margin", "gap"),
                     "joint": ("frictionloss", "solreffriction", "solimpfriction")}
            for key in attrs.get(tag, ()):
                if key in node.attrib:
                    results.append(issue("ignored_attribute", path + "/@" + key,
                                         "Configure the corresponding RaiSim solver or material property.",
                                         requested=node.get(key)))
            if tag == "geom" and node.get("type") == "mesh" and "size" in node.attrib:
                results.append(issue("ignored_mesh_size", path, "Use scale on the mesh asset."))
            if tag == "equality":
                for equality in node:
                    if not isinstance(equality.tag, str) or equality.tag == "tendon":
                        continue
                    where = path + "/" + equality.tag
                    if equality.get("active") == "false":
                        results.append(issue("inactive_equality", where, "Inactive equalities are skipped."))
                    elif equality.tag not in ("connect", "joint"):
                        results.append(issue("unsupported_equality", where, "Unsupported equality type.", "error"))
                    elif equality.tag == "joint":
                        coeffs = list(map(float, equality.get("polycoef", "0 1").split()))
                        if not equality.get("joint2") or any(coeffs[2:]):
                            results.append(issue("unsupported_equality", where,
                                                 "Use a linear relation between two joints.", "error"))
        for i, child in enumerate(node):
            if isinstance(child.tag, str):
                visit(child, f"{path}/{child.tag}[{child.get('name', i)}]")

    visit(root, root.tag)
    return results

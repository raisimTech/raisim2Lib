#!/usr/bin/env python3
"""Generate the RaisimGymTorch page's diagrams and its thread-scaling chart.

Standalone: needs only python3 and Pillow (to measure text with Liberation Sans, which has
Arial's metrics; ``fonts-liberation`` on Debian/Ubuntu).

    python3 docs/image_generators/raisim_gym_figures.py

The chart's numbers were measured with the scripts named in its footnote; update THREAD_SCALING
when you measure again. Boxes are sized from measured text, so no label overflows its frame.
"""
import html
import os
import sys

from PIL import ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_chart_style import LinearAxis, fixed, line_panels  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "rsc", "docs", "image", "raisimGymTorch")
SANS = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
SANS_BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
MONO = "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"

INK, MUTED, RULE, FRAME = "#24313d", "#596674", "#d5dbe0", "#f4f6f8"
BLUE, ORANGE, GREEN, GRAY = "#2a78d6", "#eb6834", "#1a9e77", "#8a8f94"
FONT = "Arial,Helvetica,sans-serif"
MONO_FONT = "'Liberation Mono',Menlo,Consolas,monospace"
WIDTH = 760

# Rollout throughput (environment steps per second: policy inference and stepping, no learning
# update) of rsg_anymal_depth on an Intel Core Ultra 7 265K (20 cores) with an RTX 5070, per number
# of environment threads (env.set_num_threads()): the median of three 300-step (teacher, 1024
# environments) or 500-step (student, 256 environments, depth every 5 steps) rollouts with the
# trained policies, on all terrain levels; modules built with GCC (libgomp, threads bound to cores).
THREAD_SCALING = {
    "teacher": {1: 10512, 2: 21384, 4: 39889, 8: 66920, 12: 81108, 16: 106920, 19: 107240},
    "student": {1: 9137, 2: 15385, 4: 23440, 8: 32804, 12: 35493, 16: 38666, 19: 37562},
}

_fonts = {}


def measure(content, size, bold=False, mono=False):
    face = MONO if mono else SANS_BOLD if bold else SANS
    if (face, size) not in _fonts:
        _fonts[(face, size)] = ImageFont.truetype(face, size)
    return _fonts[(face, size)].getlength(content)


def text(x, y, content, size=14, bold=False, mono=False, fill=INK, anchor="start", italic=False):
    attributes = [f'x="{x:.1f}"', f'y="{y:.1f}"', f'font-family="{MONO_FONT if mono else FONT}"',
                  f'font-size="{size}"', f'fill="{fill}"']
    if bold:
        attributes.append('font-weight="700"')
    if italic:
        attributes.append('font-style="italic"')
    if anchor != "start":
        attributes.append(f'text-anchor="{anchor}"')
    return f'<text {" ".join(attributes)}>{html.escape(content)}</text>'


def rect(x, y, w, h, fill="#fff", stroke=RULE, rx=6, width=1, dash=False):
    dashes = ' stroke-dasharray="5 4"' if dash else ""
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{width}"{dashes}/>')


def arrow(points, color, dashed=False, both=False):
    path = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in points)
    dashes = ' stroke-dasharray="6 5"' if dashed else ""
    start = f' marker-start="url(#head-{color[1:]})"' if both else ""
    return (f'<path d="{path}" fill="none" stroke="{color}" stroke-width="1.8"{dashes}{start} '
            f'marker-end="url(#head-{color[1:]})"/>')


def markers():
    out = ["<defs>"]
    for color in (BLUE, ORANGE, GREEN, GRAY, MUTED):
        out.append(f'<marker id="head-{color[1:]}" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="8" '
                   f'refX="9" refY="4" orient="auto-start-reverse"><path d="M0,0 L10,4 L0,8 z" fill="{color}"/></marker>')
    out.append("</defs>")
    return "".join(out)


def card(x, y, w, title, lines, accent, code=None):
    """A white card with a colored top rule, a bold title and lines of text; returns (svg, height)."""
    height = 34 + 20 * len(lines) + (26 if code else 0) + 8
    out = [rect(x, y, w, height),
           f'<path d="M{x + 1:.1f} {y + 1.5:.1f} H{x + w - 1:.1f}" stroke="{accent}" stroke-width="3" '
           f'stroke-linecap="round"/>',
           text(x + 14, y + 25, title, 15, bold=True)]
    cursor = y + 48
    for line in lines:
        assert measure(line, 13) <= w - 28, f"'{line}' overflows its card"
        out.append(text(x + 14, cursor, line, 13, fill=MUTED))
        cursor += 20
    if code:
        assert measure(code, 12, mono=True) + 16 <= w - 28, f"'{code}' overflows its card"
        out.append(rect(x + 14, cursor - 8, measure(code, 12, mono=True) + 16, 22, fill="#f6f7f8", rx=3))
        out.append(text(x + 22, cursor + 7, code, 12, mono=True, fill="#c0392b"))
    return "".join(out), height


def frame(x, y, w, h, title, subtitle=""):
    out = [rect(x, y, w, h, fill=FRAME, stroke=RULE, rx=10), text(x + 16, y + 26, title, 16, bold=True)]
    if subtitle:
        out.append(text(x + 22 + measure(title, 16, bold=True), y + 26, subtitle, 13, fill=MUTED))
    return "".join(out)


def svg(height, title, description, body):
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" '
        f'role="img" aria-labelledby="title desc">',
        f'<title id="title">{html.escape(title)}</title>',
        f'<desc id="desc">{html.escape(description)}</desc>',
        markers(),
        f'<rect width="{WIDTH}" height="{height}" fill="#fff"/>',
        *body,
        "</svg>",
    ]) + "\n"


def overview():
    body = []
    # The Python process: the training script and its networks, and the vectorized environment wrapper.
    python_frame = len(body)
    body.append(None)
    left, height_left = card(26, 46, 400, "runner.py / student.py (PyTorch)",
                             ["Policy and value networks, on the GPU if there is one:",
                              "one forward pass computes the actions of all N robots.",
                              "PPO (teacher) or DAgger (student) updates."], BLUE)
    right, height_right = card(442, 46, 292, "RaisimGymVecEnv (Python)",
                               ["NumPy arrays allocated once and",
                                "filled in place by the C++ module.",
                                "Statistics, videos, depth images."], BLUE)
    body += [left, right]

    # The arrays that cross the boundary every step, between the wrapper and the vectorized environment.
    top = 46 + max(height_left, height_right)
    body[python_frame] = frame(10, 10, WIDTH - 20, top + 16 - 10, "Python process")
    module_top = top + 98
    vec_top = module_top + 42
    flows = [(520, BLUE, False, "actions  N × 12"),
             (588, GREEN, True, "observations  N × D, rewards and dones  N"),
             (656, ORANGE, True, "depth images  N × 1 × 48 × 64, at 10 Hz (student)")]
    module_frame = len(body)
    body.append(None)
    for index, (x, color, up, label) in enumerate(flows):
        ends = [(x, top + 2), (x, vec_top - 2)]
        body.append(arrow(ends[::-1] if up else ends, color, dashed=color == ORANGE))
        body.append(text(46, top + 42 + 20 * index, ("↑  " if up else "↓  ") + label, 13, fill=color))

    # The C++ module: the vectorized environment, the environments, and what they share.
    vec, vec_height = card(26, vec_top, WIDTH - 52, "VectorizedEnvironment",
                           ["OpenMP workers (num_threads) step, reset and observe the environments in parallel,",
                            "then the observations are normalized in place: one call per step for all N robots."],
                           BLUE)
    body.append(vec)
    envs_top = module_top + 42 + vec_height + 16
    labels = ["env 0", "env 1", "env 2", "env 3", "…", "env N−1"]
    pitch = (WIDTH - 52 + 12) / len(labels)
    for index, label in enumerate(labels):
        x = 26 + index * pitch
        if label == "…":
            body.append(text(x + (pitch - 12) / 2, envs_top + 34, "…", 22, fill=MUTED, anchor="middle"))
            continue
        body.append(rect(x, envs_top, pitch - 12, 56, rx=5))
        body.append(text(x + 12, envs_top + 23, label, 14, bold=True))
        body.append(text(x + 12, envs_top + 43, "World, robot", 12, fill=MUTED))
    shared_top = envs_top + 56 + 36
    for index in range(len(labels)):
        if labels[index] == "…":
            continue
        x = 26 + index * pitch + (pitch - 12) / 2
        body.append(f'<path d="M{x:.1f} {envs_top + 56:.1f} V{shared_top - 4:.1f}" stroke="{GRAY}" '
                    f'stroke-width="1.2" stroke-dasharray="3 3"/>')
    cards = [
        ("Shared resources", ["one robot model, parsed once", "terrain heights, collision tiles"],
         GREEN, "ArticulatedSystemResource"),
        ("SensorBatchRenderer", ["all depth cameras in one pass,", "one context, one readback"],
         ORANGE, "renderDepth()"),
        ("VideoRecorder", ["renders env 0 in-process,", "no viewer needed (ffmpeg)"],
         ORANGE, "policy_<N>.mp4"),
    ]
    gap = 12
    w = (WIDTH - 52 - 2 * gap) / 3
    for index, (title, lines, accent, code) in enumerate(cards):
        part, card_height = card(26 + index * (w + gap), shared_top, w, title, lines, accent, code)
        body.append(part)
    module_bottom = shared_top + card_height + 16
    body[module_frame] = frame(10, module_top, WIDTH - 20, module_bottom - module_top, "C++ module",
                               "rsg_<name>, built by setup.py (nanobind)")
    return svg(module_bottom + 10, "RaisimGymTorch overview",
               "A Python training script exchanges batched NumPy arrays with a C++ module that steps N "
               "environments in parallel with OpenMP; the environments share their robot model and terrains, "
               "and one batch renderer draws all their depth cameras.", body)


def sharing():
    body = []
    column = (WIDTH - 52 - 40) / 2
    left_x, right_x = 26, 26 + column + 40
    body.append(text(left_x, 30, "Each environment owns (× N)", 16, bold=True))
    body.append(text(right_x, 30, "All environments share (× 1)", 16, bold=True))
    rows = [
        ("Robot", ["joint positions and velocities, contacts,", "PD targets, sensors and their noise"],
         ["parsed URDF, collision meshes, camera rays", "(ArticulatedSystemResource)"], BLUE),
        ("Terrain", ["a HeightMap that points at one terrain", "of the pool, swapped at a reset"],
         ["height samples and collision tiles", "of every terrain (HeightMapResource)"], BLUE),
        ("Depth camera", ["a snapshot of its World (object poses),", "one tile of the shared render target"],
         ["OpenGL context, render target, robot meshes,", "one set of chunked meshes per distinct terrain"],
         ORANGE),
        ("Episode", ["random generator, command, curriculum", "levels, rewards and statistics"],
         ["configuration (cfg.yaml), observation", "mean and variance (normalization)"], GRAY),
    ]
    y = 46
    for title, own, shared, accent in rows:
        left, left_height = card(left_x, y, column, title, own, accent)
        right, right_height = card(right_x, y, column, title, shared, accent)
        body += [left, right]
        middle = y + max(left_height, right_height) / 2
        body.append(arrow([(left_x + column + 4, middle), (right_x - 4, middle)], GRAY))
        y += max(left_height, right_height) + 14
    return svg(y + 4, "What RaisimGymTorch environments own and share",
               "Each environment owns the state of its robot, its terrain choice, its camera pose and its episode; "
               "all environments share the robot model, the terrain pool, the renderer's meshes and the "
               "configuration.", body)


def thread_scaling():
    teacher, student = THREAD_SCALING["teacher"], THREAD_SCALING["student"]
    threads = sorted(teacher)
    top = max(max(teacher.values()), max(student.values())) / 1000
    lines = [("raisim", "teacher", [(t, teacher[t] / 1000) for t in threads], [len(threads) - 1]),
             ("rayrai", "student", [(t, student[t] / 1000) for t in threads], [len(threads) - 1])]
    return line_panels(
        "Rollout throughput against environment threads",
        "Environment steps per second of rsg_anymal_depth rollouts, policy inference included, for 1 to 19 "
        "environment threads: the teacher with 1024 environments and the student with 256 environments and "
        "depth images.",
        "rsg_anymal_depth, policy inference and stepping, no learning update",
        [("", lines)], LinearAxis(max(threads), ticks=threads, label=str), LinearAxis(top),
        ["Teacher: 1024 environments, terrain heights. Student: 256 environments, depth images at 10 Hz.",
         "Intel Core Ultra 7 265K (8 performance and 12 efficient cores), RTX 5070; built with GCC."],
        "environment threads (num_threads)", "thousand steps per second",
        lambda value: f"{fixed(value, 1)}k", [("raisim", "teacher (heights)"), ("rayrai", "student (depth)")])


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    figures = {"overview.svg": overview(), "sharing.svg": sharing()}
    if THREAD_SCALING["teacher"] and THREAD_SCALING["student"]:
        figures["thread_scaling.svg"] = thread_scaling()
    for name, content in figures.items():
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as stream:
            stream.write(content)
        print("wrote", os.path.normpath(os.path.join(OUT, name)))

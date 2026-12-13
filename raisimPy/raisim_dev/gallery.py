"""Analytical and experimental comparisons using the installed physics engine."""
import math
from pathlib import Path
import tempfile

import numpy as np

from .probe import new_world


SOURCE = ("https://www.pas.rochester.edu/~badolato/PHY_123/Resources_files/"
          "The%20pendulum%20-%20Rich%20physics%20from%20a%20simple%20system.pdf#page=2")
LENGTH = 3.0044
GRAVITY = 9.8026
ANGLE = math.radians(3)
MASS = .8567
RADIUS = .0305
MEASURED = 3.47880
INERTIA = .4 * MASS * RADIUS**2


def analytical_period():
    # Complete elliptic integral via the arithmetic-geometric mean.
    a, b = 1., math.cos(ANGLE / 2)
    for _ in range(8):
        a, b = .5 * (a + b), math.sqrt(a * b)
    return 2 * math.pi * math.sqrt((LENGTH + INERTIA / (MASS * LENGTH)) / GRAVITY) / a


def experiment(dt):
    world = new_world()
    world.setTimeStep(dt)
    world.setGravity(np.array([0., 0., -GRAVITY]))
    world.setSleepingEnabled(False)
    ball = world.addSphere(.05, 1.)
    ball.setPosition(5., 0., 10.)
    model = f"""<robot name="pendulum">
      <link name="world"/><link name="bob"><inertial>
      <origin xyz="0 0 -{LENGTH}"/><mass value="{MASS}"/>
      <inertia ixx="{INERTIA}" iyy="{INERTIA}" izz="{INERTIA}"/>
      </inertial></link><joint name="pivot" type="continuous">
      <parent link="world"/><child link="bob"/><axis xyz="0 1 0"/></joint></robot>"""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "pendulum.urdf"
        path.write_text(model, encoding="utf-8")
        bob = world.addArticulatedSystem(str(path))
        bob.setGeneralizedCoordinate(np.array([ANGLE]))
        last = ANGLE
        crossings = []
        for i in range(round(6 / dt)):
            world.integrate()
            if i + 1 == round(1 / dt):
                height = float(ball.getPosition()[2])
                speed = float(ball.getLinearVelocity()[2])
            angle = float(bob.getGeneralizedCoordinate()[0])
            if last > 0 >= angle:
                crossings.append((i + last / (last - angle)) * dt)
                if len(crossings) == 2:
                    break
            last = angle
    if len(crossings) != 2:
        raise RuntimeError("Pendulum did not complete one oscillation")
    return dict(dt_ms=dt * 1000, height=height, velocity=speed, period=crossings[1] - crossings[0])


def gallery(output):
    rows = [experiment(dt) for dt in (.004, .002, .001)]
    references = [("Free fall after 1 s", "height", 10 - GRAVITY / 2, "m", "Analytical"),
                  ("Vertical velocity after 1 s", "velocity", -GRAVITY, "m/s", "Analytical"),
                  ("Physical pendulum", "period", analytical_period(), "s", "Analytical"),
                  ("Laboratory pendulum", "period", MEASURED, "s", "Experimental")]
    cards = []
    for title, key, expected, unit, kind in references:
        errors = [abs(row[key] - expected) for row in rows]
        body = ""
        for row, error in zip(rows, errors):
            width = 100 * error / max(max(errors), 1e-12)
            body += f"""<tr><td>{row['dt_ms']:g} ms</td><td>{row[key]:.8f}</td>
            <td>{error:.4g}</td><td><div style="width:{width:.3f}%"></div></td></tr>"""
        cards.append(f"""<article><strong>{kind}</strong><h2>{title}</h2>
        <p>Reference {expected:.8f} {unit}</p>
        <table><tr><th>Step</th><th>RaiSim ({unit})</th><th>Error ({unit})</th><th>Magnitude</th></tr>
        {body}</table></article>""")
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>RaiSim physics validation</title><style>
    body{{max-width:1060px;margin:5vw auto;padding:0 16px;font:16px/1.5 system-ui;color:#183145;background:#f3f6f8}}
    main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,450px),1fr));gap:18px}}
    article{{background:white;padding:20px;border-radius:14px;overflow:auto}}
    h2{{margin:4px 0}}strong,a{{color:#006f65}}table{{width:100%;text-align:left;font:14px/2 system-ui;
    font-variant-numeric:tabular-nums}}td div{{background:#008579;height:9px;border-radius:4px}}
    </style><h1>RaiSim physics validation</h1><p>Absolute errors at three time steps. Each panel uses its own scale.</p>
    <main>{''.join(cards)}</main><h2>What the comparisons measure</h2>
    <p>Free fall starts at 10 m from rest with gravity {GRAVITY} m/s². The pendulum uses a rigid spherical bob
    of {MASS} kg and radius {RADIUS} m, suspended {LENGTH} m from its pivot and released at 3°.
    Periods use successive downward zero crossings with linear interpolation. Sleeping is off.</p>
    <p>The analytical solution includes finite amplitude and rotational inertia. The experiment includes air,
    wire and suspension effects omitted from this model. Nelson and Olsson measured 3.47880 ± 0.00017 s.
    See <a href="{SOURCE}">The pendulum, Table I and Eq. 4</a> (1986).</p></html>"""
    with Path(output).open("x", encoding="utf-8") as out:
        out.write(page)
    return {"runs": rows, "analytical_period_s": analytical_period(), "measured_period_s": MEASURED}



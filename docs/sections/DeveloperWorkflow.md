# Model checks, validation and replay

Build [RaiSimPy](./RaiSimPy.md) and install NumPy. Use the Python
environment that imports the freshly built or installed extension. These
headless tools also work with the Rayrai backend disabled.

From the `raisim2Lib` root, run the complete example in a new directory.

```bash
python examples/tools/debug/model_workflow.py --output demo-run
```

Open `demo-run/validation.html` for the physics comparisons and
`demo-run/reports.json` for the model and replay results. The example places
a sphere 20 mm inside the floor and requests an unsupported MJCF integrator
so you can see both diagnostics. Without `--output` it runs as a benchmark
in a temporary directory. Elapsed milliseconds include file I/O, and the
validator and health checks include a worker process.

## Validate a model

```bash
python -m raisim_dev validate demo-run/drop.xml
python -m raisim_dev validate rsc/anymal/urdf/anymal.urdf --mass-ratio 1000 --tolerance 0.00001
python -m raisim_dev diagnose demo-run/drop.xml
```

The validator checks explicit inertial elements for positive finite mass
and positive principal moments satisfying the triangle inequality. Fixed
markers can have zero mass with zero inertia. The
ratio compares the largest and smallest positive masses after RaiSim merges
fixed links. The static check uses authored masses before merging.
A warning is a prompt to check units and link aggregation. Fixed links can
share mass with other links.

By default, an isolated worker imports the file, checks the masses after
import and calls `integrate1()` at the default pose. It reports the deepest
overlap per link pair above the tolerance in metres. Only collisions
enabled by the model are considered. A bare URDF has no implicit floor.
A native load failure or timeout is reported as an error. Static errors
prevent the native run. Check `native_checked` before relying on contact
results.

Use `--static-only` for XML and inertia checks alone. The separate
`diagnose` command reports known importer differences, including URDF
transmissions and Gazebo extensions, MJCF integrators, solver attributes,
ignored mesh size and unsupported equalities. These checks cover explicit
properties in the given XML. They do not expand external includes, resolve
every default, or implement full schema validation. Native messages are
also available in the validation report.

The CLI writes JSON to stdout. Exit code 1 signals validation errors or
a replay mismatch. Warnings alone return 0. Invalid arguments and file
errors can return 2.

## Simplify collision geometry

```bash
python -m raisim_dev simplify demo-run/box.urdf demo-run/proxy.urdf --budget 0.0005
python -m raisim_dev validate demo-run/proxy.urdf
```

Specify a new filename beside the source URDF and a surface distance
budget in metres. Each eligible local triangulated OBJ or STL collision
mesh is fitted independently. The tool preserves the visual and inertial
elements and accounts for mesh scale and collision frame rotation. It
requires a closed, consistently wound surface with a verified interior
center. Unsupported meshes stay in the output with a reason.

An enclosing sphere and an axis-aligned box in mesh coordinates each
contain all vertices. The face planes bound the size of a corresponding
inner primitive about the same center. The largest gap between the inner
and outer primitive along a ray gives a conservative bound on surface
displacement. The smaller verified bound must fit the budget. Recheck
contact forces and trajectories for your task. Surface accuracy does
not guarantee equal contact dynamics.

## Compare time steps

```bash
python -m raisim_dev health demo-run/drop.xml --steps 250
```

Two fresh worlds run without external controls over the same duration.
The second uses half the time step and twice as many steps. The report
compares maximum contact penetration, solver sweeps and iteration-limit
hits. It suggests a smaller step if peak penetration falls by over 20%
and suggests testing a higher iteration limit if the solver hit its cap.
It does not alter the source or apply recommendations automatically.
A short unforced run cannot establish stability under a controller.

## Record and replay

```bash
python -m raisim_dev record demo-run/drop.xml run.jsonl --steps 250 --dt 0.001
python -m raisim_dev replay run.jsonl
python -m raisim_dev replay demo-run/drop.jsonl --atol 1e-10
```

Recordings start at model load. Each JSON Lines file contains the
RaiSim version, source XML, directly referenced local assets, optional
time step, step inputs and observed results. For meshes in a parent
directory supply an explicit enclosing `--asset-root`. Expand includes
and external sensor or actuator XML. Use forward slashes and replace
absolute paths, package URIs and indirect asset references
before recording. Only use trusted models and recordings. Inspect what
assets are embedded before sharing a file.

Use a read-only controller callback for controlled reproductions.

```python
from raisim_dev.recording import record, replay

def inputs(step, world):
    force = [1.0 if step < 10 else 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    return [{"object": 1, "force": force}]

record("demo-run/drop.xml", "controlled.jsonl", 250, commands=inputs)
print(replay("controlled.jsonl"))
```

Each command targets an articulated system by world index. Supply either
`force` or both `q` and `v` as JSON arrays. The writer flushes inputs
before each integration. A final input without a result can be retried.
Replay reports the first zero-based step with different state, contacts,
solver iterations or world time. Default comparisons use zero absolute
tolerance. Different builds can produce numerical differences.
Recordings do not capture arbitrary Python code, live edits, external
devices, or a checkpoint from an already-running world.

## Generate the validation gallery

```bash
python -m raisim_dev gallery comparisons.html
```

Open the new file in a browser. It compares free fall and a swinging
rigid spherical bob with their analytical solutions at three time steps.
The experimental panel uses the dimensions and measurements in
[Nelson and Olsson, Table I and Eq. 4](https://www.pas.rochester.edu/~badolato/PHY_123/Resources_files/The%20pendulum%20-%20Rich%20physics%20from%20a%20simple%20system.pdf#page=2).
The simulation omits air, wire and suspension effects. The laboratory
difference and numerical integration error are reported separately.

## Check Python API parity

In the **engine source checkout** with `raisim2Lib` alongside it, run the
following with the current extension on the Python path.

```bash
python tools/check_raisimpy_parity.py --eigen /path/to/eigen --runtime
```

The native Clang CTest compares public method and overload counts on
17 core classes with the Python stubs. The runtime option additionally
checks that the compiled extension exposes each counted name.
`tools/raisimpy_known_gaps.json` lists existing differences, including
C++ overloads consolidated in Python. The check fails for both new gaps
and exceptions that can be retired. After updating the bindings, inspect
`--show-gaps` and review each changed entry. The check does not verify
type conversions or discover every new standalone class.

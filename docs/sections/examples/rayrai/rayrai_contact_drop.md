# Compliant Sphere Drop

<video class="doc-video" src="../../../../rsc/docs/video/examples/rayrai_contact_drop.mp4" poster="../../../../rsc/docs/video/examples/rayrai_contact_drop.jpg" loop muted playsinline preload="metadata" aria-label="Compliant Sphere Drop"></video>

Drop three 1 kg spheres through 12 cm. The blue sphere uses hard contact,
the green sphere uses a linear spring and damper, and the gold sphere uses
Hunt–Crossley contact. Each graph shows the normal contact impulse divided
by the 0.5 ms step.

With the default settings, the green sphere reaches about **26.9 mm** of
overlap and the gold sphere reaches **21.3 mm**. Their peak forces are
about 82 N and 115 N. These results depend on the chosen coefficients.

Increase the middle sphere’s stiffness and watch its peak force and overlap
change. Then increase damping and compare the rebounds. Only the middle
sphere changes, so the other two provide references.

See [soft contact per point](../../MaterialSystem.md#soft-contact-per-point)
for the two force laws and their different units.

## Run

Choose **Run on web** to simulate the scene in your browser. Use **Pause**
to inspect a frame and **Replay** to restart. Changing a slider restarts
the experiment.

The [WebAssembly SDK](../../WebAssemblySdk.md#compliant-contact) builds
`rayrai_contact_drop/rayrai_contact_drop.html`. On desktop, run
`rayrai_contact_drop` or add `--self-test` for a physics check without a window.

[View the C++ source](https://github.com/raisimTech/raisim2Lib/blob/master/examples/src/rayrai/dynamics/rayrai_contact_drop.cpp)

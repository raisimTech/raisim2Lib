# Per-Contact Stiffness

<video class="doc-video" src="../../../../rsc/docs/video/examples/rayrai_contact_corners.mp4" poster="../../../../rsc/docs/video/examples/rayrai_contact_corners.jpg" loop muted playsinline preload="metadata" aria-label="Per-Contact Stiffness"></video>

A 2 kg block rests on four contact points. Each step, the example calls
`integrate1()`, assigns the stiffness at each point according to its world
X coordinate, then calls `integrate2()`. Each override lasts one step.

Choose **Swap sides** to reverse the tilt. With the default stiffnesses of
500 and 5,000 N/m per point, the softer edge sinks about **9.7 mm** and
the stiffer edge sinks about **1.0 mm**. The readouts sum the normal forces
at each end. After settling, the two loads add up to the block’s 19.62 N
weight. Set both sliders to the same value to level the block.

See [overriding individual contacts](../../MaterialSystem.md#override-individual-points-for-one-step)
for the split integration sequence.

## Run

Choose **Run on web** to simulate the scene in your browser. Use **Pause**
to inspect a frame and **Replay** to restart. Changing a slider restarts
the experiment.

The [WebAssembly SDK](../../WebAssemblySdk.md#compliant-contact) builds
`rayrai_contact_corners/rayrai_contact_corners.html`. On desktop, run
`rayrai_contact_corners` or add `--self-test` for a physics check without a window.

[View the C++ source](https://github.com/raisimTech/raisim2Lib/blob/master/examples/src/rayrai/dynamics/rayrai_contact_corners.cpp)

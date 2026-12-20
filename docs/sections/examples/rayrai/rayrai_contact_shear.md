# Elastic Shear and Recovery

<video class="doc-video" src="../../../../rsc/docs/video/examples/rayrai_contact_shear.mp4" poster="../../../../rsc/docs/video/examples/rayrai_contact_shear.jpg" loop muted playsinline preload="metadata" aria-label="Elastic Shear and Recovery"></video>

A 1 kg pad settles on a 20 cm square footprint. Four contact points share
the area-based normal load. The pad then receives a horizontal push for
300 ms. Choose **Magnify front left corner** and **Replay** to see it move
and recoil when the force stops.

The first plot tracks the centre of the pad. The second averages the
recoverable shear across its contacts in the push direction. Each point
has a tangential stiffness of 1,000 N/m, so the default 2 N push gives
about **0.5 mm** of elastic deflection at release. Adjust the push to see
how the deflection changes.

See [area-based normal compliance](../../MaterialSystem.md#area-based-normal-compliance)
and [tangential compliance](../../MaterialSystem.md#tangential-compliance)
for the two material settings.

## Run

Choose **Run on web** to simulate the scene in your browser. Use **Pause**
to inspect a frame and **Replay** to restart. Changing a slider restarts
the experiment.

The [WebAssembly SDK](../../WebAssemblySdk.md#compliant-contact) builds
`rayrai_contact_shear/rayrai_contact_shear.html`. On desktop, run
`rayrai_contact_shear` or add `--self-test` for a physics check without a window.

[View the C++ source](https://github.com/raisimTech/raisim2Lib/blob/master/examples/src/rayrai/dynamics/rayrai_contact_shear.cpp)

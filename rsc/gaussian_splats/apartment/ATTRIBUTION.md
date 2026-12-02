# Apartment patio scan: license and attribution

`apartment.compressed.ply` is a 3D Gaussian Splatting capture licensed under
**CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/): copying,
modification, commercial use and redistribution are allowed, provided the
author is credited as below.

* Title: "SA3D_R&D_XP47"
* Author: Stephane Agullo (https://sa3d.fr)
* Source: https://superspl.at/view?id=cdcec084
* License: CC BY 4.0

## Changes

The file was taken from the PlayCanvas engine repository
(https://github.com/playcanvas/engine, `examples/assets/splats/apartment.sog`,
commit 3077c94ae933630739f514d009efd64c1743c885, SHA-256
961aad67c47e6ee236bd3789978745da6b2ae6afe7f1a0863e05617ef03881d5) and converted
from SOG to the PlayCanvas compressed PLY format with
`splat-transform` 3.12.0, without other changes. Both formats are quantized, so
positions, scales, rotations, colours and opacities differ slightly from the
original capture. The 661,466 splats have no view-dependent colour.

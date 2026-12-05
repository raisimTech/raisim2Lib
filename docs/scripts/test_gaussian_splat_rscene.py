#!/usr/bin/env python3
"""Checks the .rscene file of the Gaussian splat guide: the scene the guide lists
(sections/rayrai/GaussianSplats.md, ".rscene files") is the shipped
rsc/gaussian_splats/apartment/apartment.rscene without its comments, and the
apartment example loads that file instead of placing the scan in C++.

Run with: python3 -m unittest discover -s docs/scripts
"""

import re
import unittest
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent
LIB = DOCS.parent
SCENE = LIB / "rsc" / "gaussian_splats" / "apartment" / "apartment.rscene"
GUIDE = DOCS / "sections" / "rayrai" / "GaussianSplats.md"
EXAMPLE = LIB / "examples" / "src" / "rayrai" / "visuals" / "rayrai_gaussian_splat_apartment.cpp"


class GaussianSplatRsceneTest(unittest.TestCase):
    def test_the_guide_lists_the_shipped_scene(self):
        records = [line for line in SCENE.read_text(encoding="utf-8").splitlines()
                   if line.strip() and not line.startswith("#")]
        guide = GUIDE.read_text(encoding="utf-8")
        section = guide[guide.index("## .rscene files"):]
        listed = re.search(r"```text\n(.*?)```", section, re.S).group(1).splitlines()
        self.assertEqual(listed, records)
        self.assertIn("rsc/gaussian_splats/apartment/apartment.rscene", section)

    def test_the_apartment_example_loads_the_scene(self):
        source = EXAMPLE.read_text(encoding="utf-8")
        self.assertIn('"gaussian_splats/apartment/apartment.rscene"', source)
        self.assertIn("getRscene()", source)
        self.assertNotIn("addGaussianSplatScene", source)
        # The collision takes the record's file and pose, not copies of them.
        self.assertIn("scene.resolve(scan.file)", source)
        for field in ("scan.position.x", "scan.rotation.w", "scan.scale"):
            self.assertIn(field, source)
        self.assertIn("const auto* collision = raisin::addGaussianSplatCollision(*world, cloud, pose, "
                      "raisim::VOXELMAP);", source)
        self.assertRegex(source, r"// const auto\* collision = raisin::addGaussianSplatCollision\(\n"
                                 r"\s*//\s*\*world, cloud, pose, raisim::MESH, ")
        self.assertNotIn(".compressed.ply", source)
        self.assertNotIn("4.33", source)
        self.assertNotIn("gaussianSplatYDownToZUp", source)


if __name__ == "__main__":
    unittest.main()

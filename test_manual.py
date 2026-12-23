"""Regression tests: python -m unittest test_manual.py (requirements.txt needed)."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image
import nanoproc as npc


class ManualTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "jeol.jpg"
        Image.new("RGB", (160, 128), (100, 100, 100)).save(self.path)
        self.path.with_suffix(".txt").write_text(
            "$CM_FORMAT JEOL-SEM\n$CM_TITLE previous_shot\n$$SM_MICRON_BAR 100\n"
            "$$SM_MICRON_MARKER 1um\n$CM_FULL_SIZE 160 120\n")

    def test_manual_start_and_edit(self):
        with patch.object(npc, "segment", side_effect=AssertionError("segment called")), \
             patch.object(npc, "find_candidates", side_effect=AssertionError("detector called")), \
             patch.object(npc.circ8, "place", side_effect=AssertionError("circle detection called")), \
             patch.object(npc, "pack_components", side_effect=AssertionError("packing called")):
            r = npc.analyze_image(str(self.path), {"manual": True})
            self.assertEqual(r["s"], 10)
            self.assertEqual(r["shape"], (128, 160))
            self.assertFalse(r["valid"][120:, :].any())
            self.assertFalse(r["m_all"].any())
            self.assertEqual(r["objects"], [])
            self.assertEqual(r["circles"], [])
            saved = npc.snapshot(r)
            npc.apply_edits(r, [
                dict(op="add", cls="prim", shape=("circle", 30, 30, 6)),
                dict(op="add", cls="mod", shape=("circle", 80, 80, 5)),
                dict(op="add", cls="prim", shape=("rect", 10, 10, 50, 50)),
                dict(op="add", cls="prim", shape=("circle", 100, 124, 3)),
            ])
            self.assertEqual(len(r["circles"]), 1)
            self.assertEqual(r["circles"][0][2], 120)
            self.assertEqual(len(r["objects"]), 1)
            st = npc.compute_masses(r, 2.7)
            self.assertEqual(st["n_prim_vis"], 1)
            self.assertEqual(st["n_mod"], 1)
            self.assertGreater(st["mass_agg_flat_fg"], 0)
            self.assertEqual(st["mass_agg_3d_fg"], st["mass_agg_flat_fg"])
            self.assertEqual(npc.draw_overlay(r).size, (160, 128))
            npc.toggle_object(r, 80, 80)
            self.assertEqual(r["objects"][0]["cls"], "agg")
            npc.toggle_object(r, 80, 80)
            self.assertEqual(r["objects"][0]["cls"], "irr")
            npc.restore(r, saved)
            self.assertEqual(r["circles"], [])
            self.assertEqual(r["objects"], [])

    def test_bad_metadata_fallback(self):
        self.path.with_suffix(".txt").write_text("$CM_FORMAT JEOL-SEM\n")
        self.assertIsNone(npc.metadata_scale(self.path))
        r = npc.analyze_image(str(self.path), {"manual": True, "nm_per_px": 2})
        self.assertEqual(r["s"], 2)


if __name__ == "__main__":
    unittest.main()

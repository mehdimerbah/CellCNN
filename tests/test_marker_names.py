import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data.loaders import load_marker_names


class TestMarkerNames(unittest.TestCase):
    def test_reads_all_markers_from_nk_manifest(self):
        manifest = Path(__file__).resolve().parents[1] / "data" / "NK_markers.csv"
        markers = load_marker_names(manifest)
        self.assertEqual(len(markers), 37)
        self.assertEqual(markers[:2], ["CD3", "CD27"])
        self.assertEqual(markers[-1], "CD25")

    def test_reads_legacy_column_manifest(self):
        with TemporaryDirectory() as directory:
            manifest = Path(directory) / "markers.csv"
            manifest.write_text("CD3\nCD27\n", encoding="utf-8")
            self.assertEqual(load_marker_names(manifest), ["CD3", "CD27"])


if __name__ == "__main__":
    unittest.main()

import json, os, unittest

ROOT = os.path.join(os.path.dirname(__file__), "..")

class Manifest(unittest.TestCase):
    def test_manifest_structure(self):
        with open(os.path.join(ROOT, "data", "manifest.json")) as f:
            m = json.load(f)
        self.assertIsInstance(m, dict)
        self.assertIn("items", m)
        self.assertIsInstance(m["items"], list)
        self.assertGreater(len(m["items"]), 0)

if __name__ == "__main__":
    unittest.main()

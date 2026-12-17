import tempfile, unittest, json, hashlib, subprocess, sys
from pathlib import Path
from verify import verify, ROOT


class Release(unittest.TestCase):
    def test_modified_file(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "manifest.json").write_text(
                json.dumps({"x": hashlib.sha256(b"test").hexdigest()})
            )
            (d / "x").write_bytes(b"test")
            verify(d)
            (d / "x").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify(d)

    def test_resolved_root_and_escape(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "repo"
            (d / "child").mkdir(parents=True)
            alias = d / "child" / ".."
            valid = hashlib.sha256(b"test").hexdigest()
            for x in (d / "inside", d.parent / "outside"):
                x.write_bytes(b"test")
            manifest = d / "manifest.json"
            manifest.write_text(json.dumps({"inside": valid}))
            verify(alias)
            manifest.write_text(json.dumps({"../outside": valid}))
            with self.assertRaises(ValueError):
                verify(alias)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            target = d / "summary.json"
            target.write_bytes(b"original")
            script = "demo.py" if (ROOT / "demo.py").exists() else "reproduce.py"
            p = subprocess.run(
                [sys.executable, "-B", ROOT / script, "--out", d],
                capture_output=True,
                cwd=d,
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertIn(b"new", p.stderr)
            self.assertEqual(target.read_bytes(), b"original")

    def test_release_files(self):
        verify()

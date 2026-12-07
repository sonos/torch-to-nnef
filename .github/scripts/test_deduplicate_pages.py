"""Preserve version-pinned demo loaders while deduplicating Pages payloads."""

import hashlib
import tempfile
import unittest
from pathlib import Path

from deduplicate_pages import migrate, published_size


class PagesAssetsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def demo(self, version, payload=b"original-wasm"):
        folder = self.root / version / "html"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "demo_bg.wasm").write_bytes(payload)
        (folder / "demo.js").write_text(
            "export default new URL('demo_bg.wasm', import.meta.url);\n"
        )
        (folder / "demo.html").write_text(
            '<script type="module" src="demo.js"></script>'
        )
        return folder

    def test_duplicates_and_distinct_versions(self):
        a = self.demo("v1")
        b = self.demo("v2")
        c = self.demo("v3", b"new-wasm")
        html = (a / "demo.html").read_bytes()
        migrate(self.root, "/project/")
        self.assertEqual(
            len(list((self.root / "shared-assets").glob("*.wasm"))), 2
        )
        self.assertEqual(
            (a / "demo.js").read_bytes(), (b / "demo.js").read_bytes()
        )
        self.assertNotEqual(
            (a / "demo.js").read_bytes(), (c / "demo.js").read_bytes()
        )
        self.assertEqual((a / "demo.html").read_bytes(), html)
        for version, payload in [
            ("v1", b"original-wasm"),
            ("v2", b"original-wasm"),
            ("v3", b"new-wasm"),
        ]:
            sha = hashlib.sha256(payload).hexdigest()
            self.assertIn(
                f"/project/shared-assets/{sha}.wasm",
                (self.root / version / "html/demo.js").read_text(),
            )
            self.assertEqual(
                (self.root / f"shared-assets/{sha}.wasm").read_bytes(), payload
            )

    def test_idempotent_and_rebuild_preserves_old_payload(self):
        folder = self.demo("v1")
        migrate(self.root, "/project/")
        before = {
            p.relative_to(self.root): p.read_bytes()
            for p in self.root.rglob("*")
            if p.is_file()
        }
        result = migrate(self.root, "/project/")
        self.assertEqual(result["migrated_binaries"], 0)
        self.assertEqual(
            before,
            {
                p.relative_to(self.root): p.read_bytes()
                for p in self.root.rglob("*")
                if p.is_file()
            },
        )
        self.demo("v1", b"replacement")
        migrate(self.root, "/project/")
        self.assertEqual(
            len(list((self.root / "shared-assets").glob("*.wasm"))), 2
        )
        self.assertIn(
            hashlib.sha256(b"replacement").hexdigest(),
            (folder / "demo.js").read_text(),
        )

    def test_alias_kept_and_counted(self):
        self.demo("v1")
        (self.root / "latest").symlink_to("v1", target_is_directory=True)
        migrate(self.root, "/project/")
        self.assertTrue((self.root / "latest").is_symlink())
        self.assertEqual(
            (self.root / "latest/html/demo.js").read_bytes(),
            (self.root / "v1/html/demo.js").read_bytes(),
        )
        physical = sum(
            p.stat().st_size for p in self.root.rglob("*") if p.is_file()
        )
        version_size = sum(
            p.stat().st_size
            for p in (self.root / "v1").rglob("*")
            if p.is_file()
        )
        self.assertEqual(published_size(self.root), physical + version_size)

    def test_unknown_loader_fails_without_modifications(self):
        folder = self.demo("v1")
        (folder / "demo.js").write_text("fetch('demo_bg.wasm')")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            migrate(self.root, "/project/")
        self.assertTrue((folder / "demo_bg.wasm").exists())
        self.assertFalse((self.root / "shared-assets").exists())

    def test_additional_reference_fails_without_modifications(self):
        folder = self.demo("v1")
        (folder / "demo.html").write_text('<a href="demo_bg.wasm">download</a>')
        with self.assertRaisesRegex(ValueError, "Additional WASM reference"):
            migrate(self.root, "/project/")
        self.assertTrue((folder / "demo_bg.wasm").exists())

    def test_corrupt_payload_rejected(self):
        self.demo("v1")
        migrate(self.root, "/project/")
        next((self.root / "shared-assets").glob("*.wasm")).write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Corrupt shared payload"):
            migrate(self.root, "/project/")

    def test_size_budget(self):
        self.demo("v1")
        with self.assertRaisesRegex(ValueError, "budget"):
            migrate(self.root, "/project/", max_bytes=1)

    def test_symlink_escape_rejected(self):
        (self.root / "outside").symlink_to("/tmp", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "escapes"):
            migrate(self.root, "/project/")

    def test_prefix_change_rejected(self):
        self.demo("v1")
        migrate(self.root, "/project/")
        with self.assertRaisesRegex(ValueError, "different site-prefix"):
            migrate(self.root, "/other/")


if __name__ == "__main__":
    unittest.main()

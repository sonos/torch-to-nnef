"""Preserve version-pinned demo loaders while deduplicating Pages payloads."""

import hashlib
import json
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

    def test_extra_reference_in_loader_fails_before_any_changes(self):
        self.demo("v1")
        folder = self.demo("v2")
        loader = folder / "demo.js"
        loader.write_text(loader.read_text() + "fetch('demo_bg.wasm');\n")
        before = {
            p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()
        }
        with self.assertRaisesRegex(ValueError, "Additional WASM reference"):
            migrate(self.root, "/project/")
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        self.assertFalse((self.root / "shared-assets").exists())

    def test_removed_loader_retires_mapping_and_preserves_payload(self):
        folder = self.demo("v1")
        migrate(self.root, "/project/")
        loader = folder / "demo.js"
        original_loader = loader.read_text()
        loader.unlink()
        result = migrate(self.root, "/project/")
        self.assertEqual(result["retired_mappings"], 1)
        manifest_path = self.root / "shared-assets/wasm-manifest.json"
        entry = json.loads(manifest_path.read_text())["binaries"][
            "v1/html/demo_bg.wasm"
        ]
        self.assertTrue(entry["retired"])
        self.assertEqual(
            (self.root / entry["path"]).read_bytes(), b"original-wasm"
        )
        before = manifest_path.read_bytes()
        migrate(self.root, "/project/")
        self.assertEqual(before, manifest_path.read_bytes())
        # A returning loader can reuse the original immutable payload.
        loader.write_text(original_loader)
        self.assertEqual(migrate(self.root, "/project/")["retired_mappings"], 0)
        self.assertNotIn(
            "retired",
            json.loads(manifest_path.read_text())["binaries"][
                "v1/html/demo_bg.wasm"
            ],
        )

    def test_renamed_demo_keeps_old_mapping_and_migrates_new_binary(self):
        folder = self.demo("v1")
        migrate(self.root, "/project/")
        (folder / "demo.js").unlink()
        (folder / "renamed.js").write_text(
            "new URL('renamed_bg.wasm', import.meta.url)"
        )
        (folder / "renamed_bg.wasm").write_bytes(b"new-wasm")
        result = migrate(self.root, "/project/")
        self.assertEqual(result["retired_mappings"], 1)
        self.assertEqual(result["migrated_binaries"], 1)
        self.assertEqual(result["retained_shared_binaries"], 2)

    def test_retired_mapping_does_not_allow_incorrect_restored_loader(self):
        folder = self.demo("v1")
        migrate(self.root, "/project/")
        (folder / "demo.js").unlink()
        migrate(self.root, "/project/")
        (folder / "demo.js").write_text(
            "new URL('missing.wasm', import.meta.url)"
        )
        with self.assertRaisesRegex(ValueError, "no longer pins"):
            migrate(self.root, "/project/")

    def test_retired_payload_is_still_checked(self):
        folder = self.demo("v1")
        migrate(self.root, "/project/")
        (folder / "demo.js").unlink()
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

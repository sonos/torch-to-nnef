"""Changelog validation and stamping tests for the release workflow."""

import unittest

from release_changelog import bump, stamp

HEADER = "# Changelog\n\n"
RELEASED = "## [0.25.2] - 2026-11-20\n\n### Fixed\n- Old fix.\n"


def changelog(unreleased):
    return HEADER + "## Unreleased\n" + unreleased + "\n" + RELEASED


class BumpTests(unittest.TestCase):
    def test_parts(self):
        self.assertEqual(bump("0.25.2", "patch"), "0.25.3")
        self.assertEqual(bump("0.25.2", "minor"), "0.26.0")
        self.assertEqual(bump("0.25.2", "major"), "1.0.0")

    def test_unknown_part(self):
        with self.assertRaises(ValueError):
            bump("0.25.2", "pre")


class StampTests(unittest.TestCase):
    def run_stamp(self, unreleased, part="patch", current="0.25.2"):
        return stamp(changelog(unreleased), current, part, "2026-12-05")

    def test_moves_entries_under_new_version_and_keeps_unreleased(self):
        notes, new = self.run_stamp(
            "\n### Added\n- New op.\n  continued line.\n\n### Fixed\n- Bug.\n"
        )
        self.assertEqual(new, "0.25.3")
        self.assertEqual(
            notes,
            HEADER
            + "## Unreleased\n\n## [0.25.3] - 2026-12-05\n"
            + "\n### Added\n- New op.\n  continued line.\n\n### Fixed\n- Bug.\n"
            + "\n"
            + RELEASED,
        )

    def test_minor_and_major(self):
        unreleased = "\n### Changed\n- Thing.\n"
        self.assertEqual(self.run_stamp(unreleased, "minor")[1], "0.26.0")
        self.assertEqual(self.run_stamp(unreleased, "major")[1], "1.0.0")

    def assert_rejects(self, unreleased, message, **kwargs):
        with self.assertRaisesRegex(ValueError, message):
            self.run_stamp(unreleased, **kwargs)

    def test_rejects_empty_unreleased(self):
        self.assert_rejects("\n", "is empty")

    def test_rejects_section_without_entries(self):
        self.assert_rejects("\n### Added\n\n", "### Added is empty")
        self.assert_rejects(
            "\n### Added\n\n### Fixed\n- Bug.\n", "### Added is empty"
        )

    def test_rejects_unknown_or_duplicate_section(self):
        self.assert_rejects("\n### Features\n- New.\n", "Unknown")
        self.assert_rejects(
            "\n### Added\n- A.\n\n### Added\n- B.\n", "Duplicate"
        )

    def test_rejects_entries_outside_sections_or_badly_bulleted(self):
        self.assert_rejects("\n- Orphan.\n", "outside a ### section")
        self.assert_rejects("\n### Added\n* Star bullet.\n", "start with '- '")
        self.assert_rejects(
            "\n### Added\n- A.\n#### Sub\n", "Unexpected heading"
        )

    def test_rejects_version_mismatch_with_bumpversion(self):
        self.assert_rejects(
            "\n### Added\n- A.\n", "bumpversion", current="0.25.1"
        )

    def test_rejects_missing_or_misplaced_unreleased(self):
        with self.assertRaisesRegex(ValueError, "first ## heading"):
            stamp(HEADER + RELEASED, "0.25.2", "patch", "2026-12-05")
        with self.assertRaisesRegex(ValueError, "first ## heading"):
            stamp(
                HEADER + RELEASED + "## Unreleased\n### Added\n- A.\n",
                "0.25.2",
                "patch",
                "2026-12-05",
            )

    def test_rejects_badly_formatted_latest_release(self):
        with self.assertRaisesRegex(ValueError, "YYYY-MM-DD"):
            stamp(
                HEADER + "## Unreleased\n### Added\n- A.\n\n## 0.25.2\n",
                "0.25.2",
                "patch",
                "2026-12-05",
            )

    def test_rejects_existing_target_version(self):
        with self.assertRaisesRegex(ValueError, "already has"):
            stamp(
                changelog("\n### Added\n- A.\n")
                + "\n## [0.25.3] - 2026-01-01\n",
                "0.25.2",
                "patch",
                "2026-12-05",
            )


if __name__ == "__main__":
    unittest.main()

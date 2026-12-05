"""Check the Unreleased changelog section and stamp it with the next version.

`## Unreleased` must be the first `##` heading and hold at least one
Keep a Changelog section (`### Added`, `### Fixed`, ...) with at least
one `- ` entry. The latest released heading must match the version in
`.bumpversion.cfg`. The entries move under `## [X.Y.Z] - YYYY-MM-DD`,
and an empty `## Unreleased` heading stays on top for the next changes.
"""

import argparse
import datetime
import os
import re
from pathlib import Path

PARTS = ("patch", "minor", "major")
SECTIONS = ("Added", "Changed", "Deprecated", "Removed", "Fixed", "Security")
UNRELEASED = "## Unreleased"
RELEASED = re.compile(
    r"## \[(?P<version>[0-9]+\.[0-9]+\.[0-9]+)\] - [0-9]{4}-[0-9]{2}-[0-9]{2}"
)
CURRENT = re.compile(r"^current_version = ([0-9]+\.[0-9]+\.[0-9]+)$", re.M)


def bump(version, part):
    """Next `part` version after `version`, as bump2version computes it."""
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}, got {part!r}")
    major, minor, patch = map(int, version.split("."))
    if part == "major":
        return f"{major + 1}.0.0"
    if part == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _check_unreleased(lines):
    """Raise unless `lines` are non-empty Keep a Changelog sections."""
    seen = []
    entries = 0
    for line in lines:
        if not line.strip():
            continue
        if line.startswith("### "):
            name = line[4:].strip()
            if name not in SECTIONS:
                raise ValueError(
                    f"Unknown changelog section {line!r}, "
                    f"expected one of {', '.join(SECTIONS)}"
                )
            if name in seen:
                raise ValueError(f"Duplicate changelog section {line!r}")
            if seen and entries == 0:
                raise ValueError(f"Changelog section ### {seen[-1]} is empty")
            seen.append(name)
            entries = 0
        elif line.startswith("#"):
            raise ValueError(f"Unexpected heading in Unreleased: {line!r}")
        elif not seen:
            raise ValueError(
                f"Unreleased entry outside a ### section: {line!r}"
            )
        elif line.startswith("- "):
            entries += 1
        elif not line.startswith("  "):
            raise ValueError(
                f"Changelog entries must start with '- ': {line!r}"
            )
    if not seen:
        raise ValueError("The Unreleased changelog section is empty")
    if entries == 0:
        raise ValueError(f"Changelog section ### {seen[-1]} is empty")


def stamp(changelog, current, part, date):
    """Return (new changelog, new version) for a `part` release."""
    new = bump(current, part)
    lines = changelog.split("\n")
    level2 = [i for i, line in enumerate(lines) if line.startswith("## ")]
    if not level2 or lines[level2[0]].rstrip() != UNRELEASED:
        raise ValueError(f"{UNRELEASED!r} must be the first ## heading")
    if len(level2) < 2:
        raise ValueError("No released version found after Unreleased")
    start, end = level2[0], level2[1]
    latest = RELEASED.fullmatch(lines[end].rstrip())
    if latest is None:
        raise ValueError(
            f"Latest release heading {lines[end]!r} is not "
            "'## [X.Y.Z] - YYYY-MM-DD'"
        )
    if latest["version"] != current:
        raise ValueError(
            f"Latest changelog release is {latest['version']} but "
            f".bumpversion.cfg is at {current}"
        )
    if f"## [{new}]" in changelog:
        raise ValueError(f"CHANGELOG.md already has a {new} section")
    _check_unreleased(lines[start + 1 : end])
    heading = f"## [{new}] - {date}"
    lines[start : start + 1] = [UNRELEASED, "", heading]
    return "\n".join(lines), new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=PARTS)
    parser.add_argument("--changelog", type=Path, default=Path("CHANGELOG.md"))
    parser.add_argument(
        "--bumpversion", type=Path, default=Path(".bumpversion.cfg")
    )
    parser.add_argument(
        "--date", default=datetime.datetime.now(datetime.UTC).date().isoformat()
    )
    args = parser.parse_args()
    match = CURRENT.search(args.bumpversion.read_text())
    if match is None:
        raise ValueError(f"No current_version in {args.bumpversion}")
    current = match[1]
    changelog, new = stamp(
        args.changelog.read_text(), current, args.part, args.date
    )
    args.changelog.write_text(changelog)
    print(f"Unreleased CHANGELOG.md entries stamped as {new} (from {current})")
    if output := os.environ.get("GITHUB_OUTPUT"):
        with open(output, "a", encoding="utf-8") as stream:
            stream.write(f"current={current}\nnew={new}\n")


if __name__ == "__main__":
    main()

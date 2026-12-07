"""Share immutable demo WASM bytes without moving historical pages or loaders.

Run against a disposable gh-pages worktree, before pushing it. Only known
wasm-bindgen URL expressions are rewritten; an unfamiliar loader fails closed.
The manifest pins each original binary path to its SHA-256 payload. Old shared
payloads are retained, including when a later build replaces a version's demo.
"""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from urllib.parse import urlsplit

ASSETS = "shared-assets"
MANIFEST = "wasm-manifest.json"
LIMIT = 900_000_000  # Leave headroom below Pages' 1 GB published-site limit.


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def files(root):
    """List physical files once; mike's version aliases are symlinks."""
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and not p.is_symlink() and ".git" not in p.parts
    )


def published_size(root):
    """Count aliases as copies, as a Pages build may dereference them."""

    def walk(path, ancestors):
        resolved = path.resolve()
        if not resolved.is_relative_to(root.resolve()):
            raise ValueError(f"Site symlink escapes the site: {path}")
        if resolved in ancestors:
            raise ValueError(f"Site symlink cycle: {path}")
        if path.is_file():
            return path.stat().st_size
        return sum(
            walk(child, ancestors | {resolved})
            for child in path.iterdir()
            if child.name != ".git"
        )

    return walk(root, set())


def normalize_prefix(value):
    parsed = urlsplit(value)
    if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError("site-prefix must be a URL path, e.g. /torch-to-nnef/")
    if not value.startswith("/") or ".." in value.split("/"):
        raise ValueError("site-prefix must be absolute and contain no '..'")
    return value.rstrip("/") + "/"


def migrate(root, site_prefix, max_bytes=LIMIT):
    root = root.resolve()
    prefix = normalize_prefix(site_prefix)
    before = published_size(root)
    manifest_path = root / ASSETS / MANIFEST
    manifest = (
        json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    )
    if manifest and manifest.get("site_prefix") != prefix:
        raise ValueError("Existing manifest uses a different site-prefix")
    entries = dict(manifest.get("binaries", {}))
    site_files = files(root)
    plans = []
    for binary in site_files:
        relative = binary.relative_to(root)
        if binary.suffix != ".wasm" or relative.parts[0] == ASSETS:
            continue
        # All published demos use wasm-bindgen ES module loaders. Do not
        # guess at fetch/document-relative/dynamically assembled URLs.
        loader = binary.with_name(binary.name.removesuffix("_bg.wasm") + ".js")
        if not binary.name.endswith("_bg.wasm") or not loader.is_file():
            raise ValueError(
                f"No recognized wasm-bindgen loader for {relative}"
            )
        original = loader.read_text()
        pattern = re.compile(
            r"new URL\((['\"])"
            + re.escape(binary.name)
            + r"\1,\s*import\.meta\.url\)"
        )
        sha = digest(binary)
        destination = f"{ASSETS}/{sha}.wasm"
        url = prefix + destination
        replacement, count = pattern.subn(
            lambda _, url=url: f'new URL("{url}", import.meta.url)', original
        )
        if count != 1:
            raise ValueError(f"Expected exactly one binary URL in {loader}")
        if binary.name in replacement:
            raise ValueError(
                f"Additional WASM reference in {loader}: {binary.name}"
            )
        # Fail before changing anything if another file names this binary.
        # The published corpus has one loader per binary. New reference
        # styles need explicit support instead of silently breaking pages.
        for other in site_files:
            if other in {loader, manifest_path} or other.suffix not in {
                ".js",
                ".html",
                ".css",
                ".json",
            }:
                continue
            # Other versions' matching loaders are independently pinned.
            if (
                other.name == loader.name
                and other.with_name(binary.name).is_file()
            ):
                continue
            if binary.name in other.read_text(errors="replace"):
                raise ValueError(
                    f"Additional WASM reference in {other}: {binary.name}"
                )
        entries[relative.as_posix()] = {
            "sha256": sha,
            "path": destination,
            "size": binary.stat().st_size,
        }
        plans.append((binary, loader, replacement, destination))

    # Keep retired mappings and payloads, but do not require a loader that a
    # later mike build removed or renamed. A restored loader must still pin
    # its payload; rebuilding its binary above replaces the mapping normally.
    planned_loaders = {loader for _, loader, _, _ in plans}
    for old_path, entry in entries.items():
        loader = (root / old_path).with_name(
            Path(old_path).name.removesuffix("_bg.wasm") + ".js"
        )
        if not loader.is_file():
            entry["retired"] = True
        else:
            entry.pop("retired", None)
            if (
                loader not in planned_loaders
                and prefix + entry["path"] not in loader.read_text()
            ):
                raise ValueError(
                    f"Loader no longer pins its original payload: {loader}"
                )

    # Verify both existing retained payloads and collision-free destinations.
    for old_path, entry in entries.items():
        target = root / entry["path"]
        if entry["path"] != f"{ASSETS}/{entry['sha256']}.wasm":
            raise ValueError(f"Invalid manifest path for {old_path}")
        if target.exists() and digest(target) != entry["sha256"]:
            raise ValueError(f"Corrupt shared payload: {target}")
        if not target.exists() and not any(
            p[3] == entry["path"] for p in plans
        ):
            raise ValueError(f"Missing shared payload: {target}")

    changed = {p for binary, loader, _, _ in plans for p in (binary, loader)}
    unchanged = {
        p: digest(p)
        for p in site_files
        if p not in changed and p != manifest_path
    }
    for binary, loader, replacement, destination in plans:
        target = root / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(binary, target)
        loader.write_text(replacement)
        binary.unlink()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {"site_prefix": prefix, "binaries": entries},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    for path, sha in unchanged.items():
        if not path.is_file() or digest(path) != sha:
            raise ValueError(f"Unrelated published file changed: {path}")
    for old_path, entry in entries.items():
        loader = (root / old_path).with_name(
            Path(old_path).name.removesuffix("_bg.wasm") + ".js"
        )
        if (
            not entry.get("retired")
            and prefix + entry["path"] not in loader.read_text()
        ):
            raise ValueError(
                f"Loader no longer pins its original payload: {loader}"
            )
        if digest(root / entry["path"]) != entry["sha256"]:
            raise ValueError(f"Shared payload changed: {entry['path']}")
    after = published_size(root)
    if after > max_bytes:
        raise ValueError(
            f"Published site is {after:,} bytes; budget is {max_bytes:,}"
        )
    return {
        "before_bytes": before,
        "after_bytes": after,
        "saved_bytes": before - after,
        "migrated_binaries": len(plans),
        "retired_mappings": sum(
            bool(e.get("retired")) for e in entries.values()
        ),
        "unchanged_files_verified": len(unchanged),
        "retained_shared_binaries": len(list((root / ASSETS).glob("*.wasm"))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("--site-prefix", required=True)
    parser.add_argument("--max-bytes", type=int, default=LIMIT)
    args = parser.parse_args()
    print(
        json.dumps(
            migrate(args.site, args.site_prefix, args.max_bytes), indent=2
        )
    )


if __name__ == "__main__":
    main()

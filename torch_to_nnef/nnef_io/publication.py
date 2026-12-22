"""Stage and publish NNEF archives and directories."""

import contextlib
import errno
import logging
import os
import shutil
import tarfile
import tempfile
import typing as T
from enum import Enum
from pathlib import Path

from torch_to_nnef.exceptions import T2NErrorInvalidArgument

LOGGER = logging.getLogger(__name__)


def contract_first(names):
    """Put the export contract first, keeping other members in order.

    Hosts then read it without decompressing the weights stored after it.
    """
    return sorted(names, key=lambda name: name != "export_contract.json")


def write_plain_tar(src_folder, dest_archive) -> None:
    """Write a tar archive with members at root (no leading './')."""
    with tarfile.open(dest_archive, mode="w") as tf:
        for root, _, files in os.walk(src_folder):
            for fname in contract_first(files):
                fpath = os.path.join(root, fname)
                arcname = os.path.relpath(fpath, src_folder)
                tf.add(fpath, arcname=arcname)


class OnCheckFailure(str, Enum):
    """Choose what happens to an artifact that fails output verification.

    Passed as `on_check_failure` to `export_model_to_nnef`, as a member or
    its string value. It applies when the inference target's output check
    fails, such as Tract's `check_io` comparison with PyTorch. Either way
    the export raises the check error and `file_path_export` is left as it
    was: a previous archive there stays in place, and no directory is
    created.

    The artifact was fully serialized, so it is usually worth keeping: a
    small tolerance drift on a long export should not cost the whole run.
    An artifact whose serialization failed is incomplete and is always
    removed, whatever this setting. So is one whose check could not run,
    for example when the Tract binary cannot be downloaded: it was never
    verified, and a `.check-failed` name would say it was.

    Kept artifact naming inserts `.check-failed` before `.nnef`, so the
    `.nnef`, `.nnef.tar` or `.nnef.tgz` ending tract reads is unchanged:

    | Destination         | Kept artifact                    |
    |---------------------|----------------------------------|
    | `model.nnef/`       | `model.check-failed.nnef/`       |
    | `model.nnef.tar`    | `model.check-failed.nnef.tar`    |
    | `model.nnef.tgz`    | `model.check-failed.nnef.tgz`    |

    A later failure replaces an earlier failed archive. A failed directory
    that is not empty is never merged into or deleted: the next one is
    named `model.check-failed_1.nnef`, then `_2`, and so on. The error log
    and the exception notes (Python 3.11+) name the kept path.

    Examples:
        Keep the unverified archive to inspect or run it anyway:

        >>> from torch_to_nnef import OnCheckFailure
        >>> OnCheckFailure("keep") is OnCheckFailure.KEEP
        True

        Leave nothing on disk, for example in CI:

        >>> OnCheckFailure("discard") is OnCheckFailure.DISCARD
        True
    """

    KEEP = "keep"
    """Publish it beside the destination under a `.check-failed` name.

    If that is impossible, the artifact is removed with a warning and the
    check error is still raised. This happens when the parent directory is
    read-only, or the staging folder sits inside a destination on another
    device.
    """

    DISCARD = "discard"
    """Remove it, leaving nothing new on disk."""


_STAGING_PREFIX = ".nnef-"
_CHECK_FAILED_MARKER = ".check-failed"
# Bounds the search for a free name when earlier failed directories remain.
_MAX_CHECK_FAILED_NAMES = 100
# Filesystems such as exFAT, FAT, SMB or some FUSE and overlay mounts refuse
# hard links with one of these.
_NO_LINK_ERRNOS = {
    errno.EPERM,
    errno.EACCES,
    errno.EINVAL,
    errno.EXDEV,
    errno.ENOTSUP,
    errno.EOPNOTSUPP,
    errno.ENOSYS,
    errno.EMLINK,
}


def check_export_destination(destination: Path, kind: T.Optional[str]) -> None:
    """Reject a destination that publishing would fail on or merge into."""
    if destination.is_symlink() and not destination.exists():
        raise T2NErrorInvalidArgument(
            f"Export path is a symlink to a missing target: {destination}"
        )
    if kind is None:
        if destination.exists() and not destination.is_dir():
            raise T2NErrorInvalidArgument(
                f"Export directory path is not a directory: {destination}"
            )
        if destination.is_dir():
            # A directory can contain user files. Never merge or delete them.
            names = sorted(p.name for p in destination.iterdir())
            if names:
                hint = ""
                if any(n.startswith(_STAGING_PREFIX) for n in names):
                    hint = (
                        f"; {_STAGING_PREFIX}* entries are left by an"
                        " interrupted export and can be deleted"
                    )
                raise T2NErrorInvalidArgument(
                    f"Export directory must be empty: {destination}"
                    f" (contains {', '.join(names[:5])}{hint})"
                )
    elif destination.is_dir():
        raise T2NErrorInvalidArgument(
            f"Export archive path is a directory: {destination}"
        )


def _undo_file(published, target):
    # A concurrent writer may already have replaced our file.
    with contextlib.suppress(FileNotFoundError):
        if os.path.samestat(published, target.lstat()):
            target.unlink()


def _place_file(
    source: Path, target: Path, rollback: contextlib.ExitStack
) -> None:
    """Create target exclusively and track the identity we actually wrote."""
    try:
        os.link(source, target)
    except OSError as exc:
        if exc.errno not in _NO_LINK_ERRNOS:
            raise
        # A placeholder followed by replace() could overwrite another
        # writer's file. Keep writing through the exclusive handle instead.
        with source.open("rb") as src, target.open("xb") as dst:
            published = os.fstat(dst.fileno())
            rollback.callback(_undo_file, published, target)
            shutil.copyfileobj(src, dst)
    else:
        # The staged hard link still identifies our file even if target
        # was replaced immediately after link() returned.
        published = source.stat()
        rollback.callback(_undo_file, published, target)

    if not os.path.samestat(published, target.lstat()):
        raise T2NErrorInvalidArgument(
            f"Export file changed during publication: {target}"
        )


def _publish_new_directory(staged: Path, destination: Path) -> None:
    """Publish staged as destination in one rename, never replacing one."""
    try:
        if os.name == "nt":
            # Windows rename never replaces a directory, and cannot rename
            # over the empty one a claim would create.
            os.rename(staged, destination)
            return
        # Claim the name: a POSIX rename would silently replace an empty
        # directory another process created meanwhile.
        destination.mkdir()
    except FileExistsError:
        # Keep the identity of a directory created meanwhile, if empty.
        check_export_destination(destination, None)
        _publish_directory(staged, destination)
        return
    try:
        os.replace(staged, destination)
    except OSError as exc:
        with contextlib.suppress(OSError):
            destination.rmdir()
        raise T2NErrorInvalidArgument(
            f"Export directory changed during export: {destination}"
        ) from exc


def _publish_directory(staged: Path, destination: Path) -> None:
    """Publish the graph last without replacing late arrivals."""
    # A second export or an unrelated file may have appeared during
    # verification. Only our own staging folder may be there.
    if any(p.name != staged.parent.name for p in destination.iterdir()):
        raise T2NErrorInvalidArgument(
            f"Export directory changed during export: {destination}"
        )

    def undo_directory(target):
        # Never recursively remove a directory another writer populated.
        with contextlib.suppress(OSError):
            target.rmdir()

    with contextlib.ExitStack() as rollback:
        graph = staged / "graph.nnef"
        for source in sorted(staged.rglob("*"), key=lambda p: p == graph):
            target = destination / source.relative_to(staged)
            if source.is_dir():
                target.mkdir()
                rollback.callback(undo_directory, target)
            else:
                _place_file(source, target, rollback)
        rollback.pop_all()


def _check_failed_name(name: str, index: int) -> str:
    # Keep the `.nnef`, `.nnef.tar` or `.nnef.tgz` ending readers rely on.
    marker = _CHECK_FAILED_MARKER + (f"_{index}" if index else "")
    pos = name.rfind(".nnef")
    if pos < 0:
        return name + marker
    return name[:pos] + marker + name[pos:]


def check_failed_destination(destination: Path, kind: T.Optional[str]) -> Path:
    """Return where an artifact that failed verification can be kept.

    An earlier failed archive is replaced, as a published one would be. A
    directory is never merged into, so a nonempty one moves to the next
    indexed name.
    """
    for index in range(_MAX_CHECK_FAILED_NAMES):
        candidate = destination.with_name(
            _check_failed_name(destination.name, index)
        )
        try:
            check_export_destination(candidate, kind)
        except T2NErrorInvalidArgument:
            continue
        return candidate
    raise T2NErrorInvalidArgument(
        f"No free name to keep the artifact that failed verification beside"
        f" {destination}: remove old {_CHECK_FAILED_MARKER} artifacts"
    )


def keep_failed_export(staged: Path, destination: Path) -> T.Optional[Path]:
    """Publish a staged artifact that failed verification beside destination.

    Returns the kept path, or None when it could not be kept. The
    verification error must still reach the caller, so this never raises.
    """
    # Destination checks only tell a directory from an archive.
    kind = None if staged.is_dir() else "archive"
    try:
        target = check_failed_destination(destination, kind)
        if kind is None:
            _publish_new_directory(staged, target)
        else:
            os.replace(staged, target)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        # Staging inside a destination on another device cannot be renamed
        # beside it; copying a large artifact on an error path is not worth
        # the time and disk.
        LOGGER.warning(
            "could not keep the artifact that failed verification: %s", exc
        )
        return None
    return target


@contextlib.contextmanager
def stage_export(destination: Path, kind: T.Optional[str]):
    """Yield a temporary path and publish it only on successful exit."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    check_export_destination(destination, kind)
    # An existing directory may be a mount point or a symlink: renaming
    # over it would fail or replace the link, so its entries are moved
    # in. Staging stays next to it, out of the artifact, unless it lives
    # on another device: then only staging inside keeps moves cheap.
    in_place = kind is None and destination.is_dir()
    parent = destination.parent.absolute()
    if in_place and (
        destination.stat().st_dev != parent.stat().st_dev
        or not os.access(parent, os.W_OK | os.X_OK)
    ):
        # Another device, or a parent the user may not write to.
        parent = destination
    # A killed export leaves its staging folder; next to the
    # destination it stays outside the artifact and is never reused.
    tmp = tempfile.mkdtemp(dir=parent, prefix=_STAGING_PREFIX)
    try:
        staged = Path(tmp) / destination.name
        yield staged
        if in_place:
            _publish_directory(staged, destination)
        elif kind is None:
            _publish_new_directory(staged, destination)
        else:
            os.replace(staged, destination)
    finally:
        # A reader or a Windows file lock can hold a file. After a publish
        # the artifact is complete, and on failure the original error wins.
        shutil.rmtree(tmp, ignore_errors=True)
        if os.path.exists(tmp):
            LOGGER.warning("could not remove export staging folder: %s", tmp)
    LOGGER.info(
        "published NNEF %s: %s",
        "directory" if kind is None else kind,
        destination,
    )

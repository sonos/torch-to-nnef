"""Stage and publish NNEF archives and directories."""

import contextlib
import errno
import logging
import os
import shutil
import tempfile
import typing as T
from pathlib import Path

from torch_to_nnef.exceptions import T2NErrorInvalidArgument

LOGGER = logging.getLogger(__name__)

_STAGING_PREFIX = ".nnef-"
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


def _place_file(source: Path, target: Path) -> None:
    """Publish source at target without replacing an existing file."""
    try:
        # The staging tree is on the same filesystem. link() creates a
        # complete file exclusively, even if a writer races the check.
        os.link(source, target)
        return
    except OSError as exc:
        if exc.errno not in _NO_LINK_ERRNOS:
            raise
    # Claim the name exclusively, then rename the complete file over the
    # placeholder: still no overwrite, without needing hard links.
    os.close(os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    try:
        try:
            os.replace(source, target)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            # A bind mount can share the device yet refuse to rename across
            # it: copy next to the target, then rename within the target.
            fd, partial = tempfile.mkstemp(
                dir=target.parent, prefix=_STAGING_PREFIX, suffix=".partial"
            )
            os.close(fd)
            try:
                shutil.copyfile(source, partial)
                # mkstemp creates 0600; keep the mode the staged file had.
                shutil.copymode(source, partial)
                os.replace(partial, target)
            except BaseException:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(partial)
                raise
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            target.unlink()
        raise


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

    def undo_file(published, target):
        # A concurrent writer may already have replaced our file.
        with contextlib.suppress(FileNotFoundError):
            if os.path.samestat(published, target.lstat()):
                target.unlink()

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
                _place_file(source, target)
                rollback.callback(undo_file, target.lstat(), target)
        rollback.pop_all()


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

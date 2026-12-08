# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os
import shutil
import stat
import tempfile
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import BinaryIO, TextIO

_PublicationObserver = Callable[[Path, os.stat_result], None]


def is_windows_null(path: str | os.PathLike[str]) -> bool:
    """Recognize Windows' null device even when stat predicates hide it."""
    return os.name == "nt" and os.path.normcase(os.path.normpath(path)) in (
        os.devnull,
        r"\\.\nul",
    )


@contextmanager
def stage_output(
    path: Path,
    *,
    stage_linked_files: bool = False,
    _published: _PublicationObserver | None = None,
) -> Iterator[Path]:
    """Yield an output path, then publish a completed regular-file write.

    Symlinks, hard links, and special files keep normal write semantics.
    ``stage_linked_files`` defers writes through regular-file aliases and
    writable dangling symlinks until rendering succeeds. If adjacent staging
    or rules in a sticky directory block replacement of an existing writable
    regular file, render first and update that file in place. In-place updates
    are not atomic.
    """
    windows_null = is_windows_null(path)
    existing = None
    if not windows_null:
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = _stat_output_entry(path)

    if windows_null:
        yield path
        return
    if existing is not None and (
        not stat.S_ISREG(existing.st_mode) or existing.st_nlink > 1
    ):
        referent = _regular_referent(path, existing) if stage_linked_files else None
        if referent is None:
            target = (
                _missing_link_target(path)
                if stage_linked_files and stat.S_ISLNK(existing.st_mode)
                else None
            )
            if target is None:
                yield path
            else:
                with _stage_regular_output(target, None, _published) as staged:
                    yield staged
                    current = _stat_output_entry(path)
                    if not _same_output_entry(existing, current) or (
                        _missing_link_target(path) != target
                    ):
                        raise OSError(f"output file changed while preparing it: {path}")
        else:
            symlink = existing if stat.S_ISLNK(existing.st_mode) else None
            with _stage_in_place(
                path, referent, symlink=symlink, published=_published
            ) as staged:
                yield staged
        return

    with _stage_regular_output(path, existing, _published) as staged:
        yield staged


@contextmanager
def _stage_regular_output(
    path: Path,
    existing: os.stat_result | None,
    published: _PublicationObserver | None,
) -> Iterator[Path]:
    """Stage for an absent or regular entry observed before rendering."""
    if existing is not None:
        # A directory rename alone would bypass write permissions on the
        # existing file. Check them without truncating it.
        with _open_existing_output(path, existing):
            pass

    try:
        staging = tempfile.TemporaryDirectory(prefix=".quport-file-", dir=path.parent)
    except PermissionError:
        if existing is None:
            raise
        with _stage_in_place(path, existing, published=published) as staged:
            yield staged
        return

    with staging as work:
        staged = Path(work) / path.name
        yield staged
        if existing is not None:
            staged.chmod(stat.S_IMODE(existing.st_mode))
        current = _stat_output_entry(path)
        if not _same_output_entry(existing, current):
            raise OSError(f"output file changed while preparing it: {path}")
        prepared = staged.lstat() if published is not None else None
        replaced = False
        try:
            staged.replace(path)
            replaced = True
        except PermissionError:
            if existing is None or not _sticky_directory_blocks_replacement(
                path, existing
            ):
                raise
            _update_existing_file(staged, path, existing, published=published)
        finally:
            if published is not None and prepared is not None:
                try:
                    current = _stat_output_entry(path)
                except OSError:
                    current = None
                # A rename can change ctime. Record the renamed entry only
                # if it is still the prepared file we supplied. An interrupt
                # can be raised after the rename has already taken effect.
                if current is not None and _same_output_entry(prepared, current):
                    published(path, current)
                elif replaced:
                    published(path, prepared)


def _regular_referent(path: Path, entry: os.stat_result) -> os.stat_result | None:
    """Find the existing regular file reached by a linked output."""
    if stat.S_ISLNK(entry.st_mode):
        try:
            entry = path.stat()
        except FileNotFoundError:
            return None
    return entry if stat.S_ISREG(entry.st_mode) else None


def _stat_output_entry(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _missing_link_target(link: Path) -> Path | None:
    """Find the absent endpoint of a link whose parent already exists."""
    for _ in range(40):
        name = os.readlink(link)
        if os.path.basename(name) in ("", ".", ".."):
            return None
        target = link.parent / name
        try:
            # Resolve the parent strictly: a spell like missing/../out
            # cannot be opened through the link just because out's parent exists.
            link = target.parent.resolve(strict=True) / target.name
        except (FileNotFoundError, NotADirectoryError):
            return None
        entry = _stat_output_entry(link)
        if entry is None:
            return None if is_windows_null(link) else link
        if not stat.S_ISLNK(entry.st_mode):
            return None
    return None


@contextmanager
def _stage_in_place(
    path: Path,
    existing: os.stat_result,
    *,
    symlink: os.stat_result | None = None,
    published: _PublicationObserver | None = None,
) -> Iterator[Path]:
    """Prepare output before updating a file whose entry must stay in place."""
    follow_link = symlink is not None
    with _open_existing_output(path, existing, follow_link=follow_link):
        pass
    with tempfile.TemporaryDirectory(prefix="quport-file-") as work:
        staged = Path(work) / path.name
        yield staged
        if symlink is not None and not _same_output_entry(
            symlink, _stat_output_entry(path)
        ):
            raise OSError(f"output file changed while preparing it: {path}")
        _update_existing_file(
            staged, path, existing, follow_link=follow_link, published=published
        )


def _same_output_entry(
    existing: os.stat_result | None, current: os.stat_result | None
) -> bool:
    """Recognize the same unchanged output, or one that is still absent."""
    if existing is None or current is None:
        return existing is current
    return (
        os.path.samestat(existing, current)
        and existing.st_nlink == current.st_nlink
        and existing.st_mode == current.st_mode
        and existing.st_mtime_ns == current.st_mtime_ns
        and existing.st_size == current.st_size
    )


def _sticky_directory_blocks_replacement(path: Path, existing: os.stat_result) -> bool:
    """Whether POSIX sticky-bit ownership prevents renaming over this file."""
    if os.name != "posix":
        return False
    try:
        directory = path.parent.stat()
    except OSError:
        return False
    return bool(directory.st_mode & stat.S_ISVTX) and os.geteuid() not in (
        directory.st_uid,
        existing.st_uid,
    )


@contextmanager
def _open_existing_output(
    path: Path, existing: os.stat_result, *, follow_link: bool = False
) -> Iterator[BinaryIO]:
    """Open the observed file for writing without truncating it."""
    flags = os.O_WRONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    if not follow_link:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "wb") as output:
        if not _same_output_entry(existing, os.fstat(output.fileno())):
            raise OSError(f"output file changed while preparing it: {path}")
        yield output


def _update_existing_file(
    source: Path,
    path: Path,
    existing: os.stat_result,
    *,
    follow_link: bool = False,
    published: _PublicationObserver | None = None,
) -> None:
    """Write staged bytes to the same file that passed the access check."""
    written = None
    with (
        source.open("rb") as ready,
        _open_existing_output(path, existing, follow_link=follow_link) as output,
    ):
        output.truncate(0)
        shutil.copyfileobj(ready, output)
        if published is not None:
            output.flush()
            written = os.fstat(output.fileno())
    if published is not None and written is not None:
        # Some filesystems finalize write timestamps only after closing the
        # handle. Refresh that observation only if it still names our bytes.
        try:
            current = path.stat()
            if (
                os.path.samestat(written, current)
                and written.st_size == current.st_size
                and written.st_mode == current.st_mode
                and written.st_nlink == current.st_nlink
                and (written.st_mtime_ns, written.st_ctime_ns)
                != (current.st_mtime_ns, current.st_ctime_ns)
                and _has_written_bytes(source, path, current)
            ):
                written = current
        except OSError:
            # Retain the earlier observation so a changed file is never
            # mistaken for the output that can be restored.
            pass
        published(path, written)


@contextmanager
def _open_observed_input(path: Path, observed: os.stat_result) -> Iterator[BinaryIO]:
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as source:
        if not _same_output_entry(observed, os.fstat(source.fileno())):
            raise OSError(f"output file changed while preparing it: {path}")
        yield source


def _has_written_bytes(source: Path, path: Path, observed: os.stat_result) -> bool:
    with source.open("rb") as ready, _open_observed_input(path, observed) as current:
        while True:
            chunk = ready.read(64 * 1024)
            if chunk != current.read(64 * 1024):
                return False
            if not chunk:
                return True


@contextmanager
def stage_output_with_rollback(
    path: Path, recovery: ExitStack, companion_published: Callable[[], bool]
) -> Iterator[Path]:
    """Restore this output if the later publication raises an error.

    This does not make the two publications atomic or repair a partial write
    to the later file when that file needs an in-place update.
    """
    receipt: list[tuple[Path, os.stat_result]] = []

    def record(location: Path, observed: os.stat_result) -> None:
        receipt.append((location, observed))

    with stage_output(path, stage_linked_files=True, _published=record) as staged:
        recovery.enter_context(_restore_on_error(path, receipt, companion_published))
        yield staged


@contextmanager
def _restore_on_error(
    path: Path,
    receipt: list[tuple[Path, os.stat_result]],
    companion_published: Callable[[], bool],
) -> Iterator[None]:
    """Keep the prior bytes and only restore over this writer's publication."""
    destination = path.resolve()
    entry = _stat_output_entry(path)
    previous = _stat_output_entry(destination)
    if previous is not None and not stat.S_ISREG(previous.st_mode):
        yield
        return

    backup = None
    remove_backup = True
    if previous is not None:
        try:
            staging = Path(
                tempfile.mkdtemp(prefix=".quport-rollback-", dir=destination.parent)
            )
        except PermissionError:
            # A sticky or read-only parent can still allow an in-place write.
            staging = Path(tempfile.mkdtemp(prefix="quport-rollback-"))
        backup = staging / path.name

    try:
        if backup is not None and previous is not None:
            try:
                with (
                    _open_observed_input(destination, previous) as before,
                    backup.open("wb") as saved,
                ):
                    shutil.copyfileobj(before, saved)
                shutil.copystat(destination, backup)
            except PermissionError:
                # A write-only output remains usable, but there are no prior
                # bytes we can recover if the second publication fails.
                yield
                return
            current = _stat_output_entry(destination)
            if (
                current is None
                or not _same_output_entry(previous, current)
                or previous.st_ctime_ns != current.st_ctime_ns
            ):
                raise OSError(f"output file changed while preparing it: {path}")

        try:
            yield
        except BaseException as failure:
            if receipt and not companion_published():
                location, written = receipt[0]
                try:
                    current = _stat_output_entry(destination)
                    if (
                        location.resolve() != destination
                        or path.resolve() != destination
                        or current is None
                        or not _same_output_entry(written, current)
                        or written.st_ctime_ns != current.st_ctime_ns
                        or (
                            entry is not None
                            and stat.S_ISLNK(entry.st_mode)
                            and not _same_output_entry(entry, _stat_output_entry(path))
                        )
                    ):
                        raise OSError("the output changed before rollback")
                    if previous is None:
                        destination.unlink()
                    elif backup is not None:
                        if os.path.samestat(previous, written):
                            _update_existing_file(backup, destination, current)
                        else:
                            backup.replace(destination)
                except (OSError, RuntimeError) as rollback_error:
                    remove_backup = False
                    backup_hint = (
                        f" Prior bytes are in {backup}." if backup is not None else ""
                    )
                    raise OSError(
                        f"{failure}. Could not restore {path} because {rollback_error}.{backup_hint}"
                    ) from rollback_error
            raise
    finally:
        if backup is not None and remove_backup:
            shutil.rmtree(backup.parent)


@contextmanager
def open_text_output(path: Path, *, newline: str | None = None) -> Iterator[TextIO]:
    """Write UTF-8 and publish after a successful close when possible."""
    with (
        stage_output(path, stage_linked_files=True) as staged,
        staged.open("w", encoding="utf-8", newline=newline) as stream,
    ):
        yield stream

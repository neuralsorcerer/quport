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
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, TextIO


def is_windows_null(path: str | os.PathLike[str]) -> bool:
    """Recognize Windows' null device even when stat predicates hide it."""
    return os.name == "nt" and os.path.normcase(os.path.normpath(path)) in (
        os.devnull,
        r"\\.\nul",
    )


@contextmanager
def stage_output(path: Path, *, stage_linked_files: bool = False) -> Iterator[Path]:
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
                with _stage_regular_output(target, None) as staged:
                    yield staged
                    current = _stat_output_entry(path)
                    if not _same_output_entry(existing, current) or (
                        _missing_link_target(path) != target
                    ):
                        raise OSError(f"output file changed while preparing it: {path}")
        else:
            symlink = existing if stat.S_ISLNK(existing.st_mode) else None
            with _stage_in_place(path, referent, symlink=symlink) as staged:
                yield staged
        return

    with _stage_regular_output(path, existing) as staged:
        yield staged


@contextmanager
def _stage_regular_output(
    path: Path, existing: os.stat_result | None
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
        with _stage_in_place(path, existing) as staged:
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
        try:
            staged.replace(path)
        except PermissionError:
            if existing is None or not _sticky_directory_blocks_replacement(
                path, existing
            ):
                raise
            _update_existing_file(staged, path, existing)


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
    path: Path, existing: os.stat_result, *, symlink: os.stat_result | None = None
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
        _update_existing_file(staged, path, existing, follow_link=follow_link)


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
    source: Path, path: Path, existing: os.stat_result, *, follow_link: bool = False
) -> None:
    """Write staged bytes to the same file that passed the access check."""
    with (
        source.open("rb") as ready,
        _open_existing_output(path, existing, follow_link=follow_link) as output,
    ):
        output.truncate(0)
        shutil.copyfileobj(ready, output)


@contextmanager
def open_text_output(path: Path, *, newline: str | None = None) -> Iterator[TextIO]:
    """Write UTF-8 and publish after a successful close when possible."""
    with (
        stage_output(path, stage_linked_files=True) as staged,
        staged.open("w", encoding="utf-8", newline=newline) as stream,
    ):
        yield stream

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
from typing import TextIO


def is_windows_null(path: str | os.PathLike[str]) -> bool:
    """Recognize Windows' null device even when stat predicates hide it."""
    return os.name == "nt" and os.path.normcase(os.path.normpath(path)) in (
        os.devnull,
        r"\\.\nul",
    )


@contextmanager
def stage_output(path: Path) -> Iterator[Path]:
    """Yield an output path, then publish a completed regular-file write.

    Symlinks, hard links, and special files keep normal write semantics. If
    adjacent staging or ownership rules in a sticky directory block replacement
    of an existing writable regular file, render first and then update that
    file in place. That last update is not atomic.
    """
    windows_null = is_windows_null(path)
    existing = None
    if not windows_null:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            existing = path.lstat()
        except FileNotFoundError:
            pass

    if windows_null or (
        existing is not None
        and (not stat.S_ISREG(existing.st_mode) or existing.st_nlink > 1)
    ):
        yield path
        return

    if existing is not None:
        # A directory rename alone would bypass write permissions on the
        # existing file. Check them without truncating it.
        os.close(os.open(path, os.O_WRONLY))

    try:
        staging = tempfile.TemporaryDirectory(prefix=".quport-file-", dir=path.parent)
    except PermissionError:
        if existing is None:
            raise
        with tempfile.TemporaryDirectory(prefix="quport-file-") as work:
            staged = Path(work) / path.name
            yield staged
            _update_existing_file(staged, path, existing)
        return

    with staging as work:
        staged = Path(work) / path.name
        yield staged
        if existing is not None:
            staged.chmod(stat.S_IMODE(existing.st_mode))
        try:
            staged.replace(path)
        except PermissionError:
            if existing is None or not _sticky_directory_blocks_replacement(
                path, existing
            ):
                raise
            _update_existing_file(staged, path, existing)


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


def _update_existing_file(source: Path, path: Path, existing: os.stat_result) -> None:
    """Write staged bytes to the same file that passed the access check."""
    flags = (
        os.O_WRONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    with source.open("rb") as ready, os.fdopen(os.open(path, flags), "wb") as output:
        if not os.path.samestat(existing, os.fstat(output.fileno())):
            raise OSError(f"output file changed while preparing it: {path}")
        output.truncate(0)
        shutil.copyfileobj(ready, output)


@contextmanager
def open_text_output(path: Path, *, newline: str | None = None) -> Iterator[TextIO]:
    """Write UTF-8 and publish after a successful close when possible."""
    with (
        stage_output(path) as staged,
        staged.open("w", encoding="utf-8", newline=newline) as stream,
    ):
        yield stream

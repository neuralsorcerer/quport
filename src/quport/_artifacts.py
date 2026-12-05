# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os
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
def open_text_output(path: Path, *, newline: str | None = None) -> Iterator[TextIO]:
    """Write UTF-8, publishing an ordinary file only after a successful close.

    Symlinks, hard links, and special files keep normal open semantics so an
    explicitly selected alias or stream still receives the data.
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
        with path.open("w", encoding="utf-8", newline=newline) as stream:
            yield stream
        return

    if existing is not None:
        # A directory rename alone would bypass write permissions on the
        # existing file. Check them without truncating it.
        os.close(os.open(path, os.O_WRONLY))

    with tempfile.TemporaryDirectory(prefix=".quport-file-", dir=path.parent) as work:
        staged = Path(work) / "output"
        with staged.open("w", encoding="utf-8", newline=newline) as stream:
            yield stream
        if existing is not None:
            staged.chmod(stat.S_IMODE(existing.st_mode))
        staged.replace(path)

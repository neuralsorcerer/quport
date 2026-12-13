# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import errno
import os
import shutil
import stat
import tempfile
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import BinaryIO, Literal, TextIO

_PublicationObserver = Callable[[Path, os.stat_result], None]
_PublicationReceipt = tuple[Path, os.stat_result | None]
_PartialRecovery = Literal[True] | list[_PublicationReceipt] | None


def is_windows_null(path: str | os.PathLike[str]) -> bool:
    """Recognize Windows' null device even when stat predicates hide it."""
    return os.name == "nt" and os.path.normcase(os.path.normpath(path)) in (
        os.devnull,
        r"\\.\nul",
    )


def verify_output_directory(path: Path, observed: os.stat_result) -> None:
    """Refuse publication through a directory path that now names another entry."""
    try:
        if os.path.samestat(observed, path.stat()):
            return
    except OSError:
        pass
    raise OSError(f"output directory changed during publication: {path}")


@contextmanager
def stage_output(
    path: Path,
    *,
    stage_linked_files: bool = False,
    _published: _PublicationObserver | None = None,
    _recover_partial: _PartialRecovery = True,
) -> Iterator[Path]:
    """Yield an output path, then publish a completed regular-file write.

    Symlinks, hard links, and special files keep normal write semantics.
    ``stage_linked_files`` defers writes through regular-file aliases and
    writable dangling symlinks until rendering succeeds. If adjacent staging
    or rules in a sticky directory block replacement of an existing writable
    regular file, render first and update that file in place. In-place updates
    are not atomic. Readable previous contents can be restored if the failed
    write can be verified.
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
                    if not _same_output_entry(
                        existing, current, check_change_time=True
                    ) or (_missing_link_target(path) != target):
                        raise OSError(f"output file changed while preparing it: {path}")
                if not path.samefile(target):
                    raise OSError(f"output file changed during publication: {path}")
        else:
            symlink = existing if stat.S_ISLNK(existing.st_mode) else None
            with _stage_in_place(
                path,
                referent,
                symlink=symlink,
                published=_published,
                recover_partial=_recover_partial,
            ) as staged:
                yield staged
        return

    with _stage_regular_output(
        path, existing, _published, recover_partial=_recover_partial
    ) as staged:
        yield staged


@contextmanager
def _stage_regular_output(
    path: Path,
    existing: os.stat_result | None,
    published: _PublicationObserver | None,
    *,
    recover_partial: _PartialRecovery = None,
) -> Iterator[Path]:
    """Stage for an absent or regular entry observed before rendering."""
    parent = path.parent.resolve(strict=True)
    observed_parent = parent.stat()
    destination = parent / path.name
    if existing is not None:
        # A directory rename alone would bypass write permissions on the
        # existing file. Check them without truncating it.
        with _open_existing_output(destination, existing):
            pass

    with ExitStack() as staging:
        try:
            staged, observed_staging = staging.enter_context(
                _regular_staging_path(
                    parent,
                    path.name,
                    observed_parent.st_dev,
                    allow_ancestor=existing is None,
                )
            )
        except OSError as exc:
            if existing is None or not (
                isinstance(exc, PermissionError) or _path_too_long(exc)
            ):
                raise
            with _stage_in_place(
                path, existing, published=published, recover_partial=recover_partial
            ) as staged:
                yield staged
            return

        yield staged
        _verify_staging_directory(staged.parent, observed_staging)
        if existing is not None:
            staged.chmod(stat.S_IMODE(existing.st_mode))
        current = _stat_output_entry(destination)
        if not _same_output_entry(existing, current, check_change_time=True):
            raise OSError(f"output file changed while preparing it: {path}")
        prepared = staged.lstat() if published is not None else None
        verify_output_directory(path.parent, observed_parent)
        replaced = False
        try:
            staged.replace(destination)
            replaced = True
        except PermissionError:
            if existing is None or not _sticky_directory_blocks_replacement(
                destination, existing
            ):
                raise
            _verify_staging_directory(staged.parent, observed_staging)
            _update_existing_file(
                staged,
                path,
                existing,
                published=published,
                recover_partial=recover_partial,
            )
        else:
            verify_output_directory(path.parent, observed_parent)
        finally:
            if published is not None and prepared is not None:
                try:
                    current = _stat_output_entry(destination)
                except OSError:
                    current = None
                # A rename can change ctime. Record the renamed entry only
                # if it is still the prepared file we supplied. An interrupt
                # can be raised after the rename has already taken effect.
                if current is not None and _same_output_entry(prepared, current):
                    published(destination, current)
                elif replaced:
                    published(destination, prepared)


def _regular_referent(path: Path, entry: os.stat_result) -> os.stat_result | None:
    """Find the existing regular file reached by a linked output."""
    if stat.S_ISLNK(entry.st_mode):
        try:
            entry = path.stat()
        except FileNotFoundError:
            return None
    return entry if stat.S_ISREG(entry.st_mode) else None


def _stat_output_entry(
    path: Path, *, follow_link: bool = False
) -> os.stat_result | None:
    try:
        return path.stat() if follow_link else path.lstat()
    except FileNotFoundError:
        return None


def _physical_output_entry(path: Path) -> Path:
    """Resolve the output's directory while keeping its own entry."""
    return Path(os.path.realpath(path.parent, strict=True)) / path.name


def _path_too_long(error: OSError) -> bool:
    return error.errno == errno.ENAMETOOLONG or getattr(error, "winerror", None) == 206


def _staging_file(directory: Path, filename: str) -> Path:
    """Keep a short private name when the staging prefix extends the path too far."""
    candidate = directory / filename
    try:
        candidate.lstat()
    except OSError as exc:
        if _path_too_long(exc):
            candidate = directory / "f"
            try:
                candidate.lstat()
            except OSError as compact_error:
                if _path_too_long(compact_error):
                    raise
    return candidate


def _same_staging_directory(path: Path, observed: os.stat_result) -> bool:
    try:
        current = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    return stat.S_ISDIR(current.st_mode) and os.path.samestat(observed, current)


def _verify_staging_directory(path: Path, observed: os.stat_result) -> None:
    if not _same_staging_directory(path, observed):
        raise OSError(f"output staging directory changed during publication: {path}")


@contextmanager
def _temporary_staging_directory(
    prefix: str, directory: Path | None = None
) -> Iterator[tuple[Path, os.stat_result]]:
    # Automatic cleanup would remove whichever directory now has this name.
    temporary = tempfile.TemporaryDirectory(prefix=prefix, dir=directory, delete=False)
    path = Path(temporary.name)
    observed = path.lstat()
    failure = None
    try:
        yield path, observed
    except BaseException as exc:
        failure = exc
        raise
    finally:
        try:
            if _same_staging_directory(path, observed):
                temporary.cleanup()
        except OSError as cleanup_error:
            if failure is None:
                raise
            failure.add_note(
                f"Could not remove staging directory {path}: {cleanup_error}"
            )


@contextmanager
def _regular_staging_path(
    parent: Path, filename: str, device: int, *, allow_ancestor: bool
) -> Iterator[tuple[Path, os.stat_result]]:
    """Prepare a file on the output filesystem even near its path limit."""
    directory = parent
    while True:
        with ExitStack() as staging:
            try:
                temporary, observed = staging.enter_context(
                    _temporary_staging_directory(".quport-file-", directory)
                )
                staged = _staging_file(temporary, filename)
            except OSError as exc:
                ancestor = directory.parent
                if (
                    not allow_ancestor
                    or not _path_too_long(exc)
                    or ancestor == directory
                    or ancestor.stat().st_dev != device
                ):
                    raise
            else:
                yield staged, observed
                return
        directory = ancestor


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
    recover_partial: _PartialRecovery = None,
) -> Iterator[Path]:
    """Prepare output before updating a file whose entry must stay in place."""
    follow_link = symlink is not None
    with _open_existing_output(path, existing, follow_link=follow_link):
        pass
    with _temporary_staging_directory("quport-file-") as (work, observed):
        staged = _staging_file(work, path.name)
        yield staged
        _verify_staging_directory(work, observed)
        if symlink is not None and not _same_output_entry(
            symlink, _stat_output_entry(path), check_change_time=True
        ):
            raise OSError(f"output file changed while preparing it: {path}")
        _update_existing_file(
            staged,
            path,
            existing,
            follow_link=follow_link,
            published=published,
            recover_partial=recover_partial,
        )


def _same_output_entry(
    existing: os.stat_result | None,
    current: os.stat_result | None,
    *,
    check_change_time: bool = False,
) -> bool:
    """Match output metadata with an optional comparable change time."""
    if existing is None or current is None:
        return existing is current
    return (
        os.path.samestat(existing, current)
        and existing.st_nlink == current.st_nlink
        and existing.st_mode == current.st_mode
        and existing.st_mtime_ns == current.st_mtime_ns
        and existing.st_size == current.st_size
        and (not check_change_time or existing.st_ctime_ns == current.st_ctime_ns)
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
def _open_binary_stream(
    path: Path, flags: int, mode: Literal["rb", "wb"]
) -> Iterator[BinaryIO]:
    """Keep ownership of the descriptor while its buffered stream is open."""
    descriptor = os.open(path, flags)
    try:
        with os.fdopen(descriptor, mode, closefd=False) as stream:
            yield stream
    finally:
        os.close(descriptor)


@contextmanager
def _open_existing_output(
    path: Path, existing: os.stat_result, *, follow_link: bool = False
) -> Iterator[BinaryIO]:
    """Open the observed file for writing without truncating it."""
    flags = os.O_WRONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    if not follow_link:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    with _open_binary_stream(path, flags, "wb") as output:
        # Windows path and descriptor stats can report different clocks.
        if not _same_output_entry(
            existing, os.fstat(output.fileno()), check_change_time=os.name != "nt"
        ):
            raise OSError(f"output file changed while preparing it: {path}")
        yield output


def _update_existing_file(
    source: Path,
    path: Path,
    existing: os.stat_result,
    *,
    follow_link: bool = False,
    published: _PublicationObserver | None = None,
    recover_partial: _PartialRecovery = None,
) -> None:
    """Write staged bytes to the same file that passed the access check."""
    written = None
    attempted = False
    write_failure: BaseException | None = None
    with ExitStack() as recovery:
        # A caller with a backup can collect a failed write in its own receipt.
        receipt = recover_partial if isinstance(recover_partial, list) else None
        if recover_partial is True:
            receipt = []
            recovery.enter_context(_restore_on_error(path, receipt, lambda: False))
        # Keep the verified output location available if its name is redirected
        # while the original file is still open for writing.
        destination = path
        if receipt is not None:
            destination = Path(os.path.realpath(path, strict=not follow_link))
            if follow_link:
                named = _stat_output_entry(destination)
                if named is None or not os.path.samestat(existing, named):
                    destination = _physical_output_entry(path)
        try:
            with (
                source.open("rb") as ready,
                _open_existing_output(
                    path, existing, follow_link=follow_link
                ) as output,
            ):
                descriptor = output.fileno()
                before = os.fstat(descriptor) if receipt is not None else None
                truncated = False
                try:
                    attempted = True
                    output.truncate(0)
                    truncated = True
                    shutil.copyfileobj(ready, output)
                    if published is not None or receipt is not None:
                        output.flush()
                        written = os.fstat(descriptor)
                except BaseException as failure:
                    if receipt is not None:
                        write_failure = failure
                        # The handle can still hold buffered bytes when a
                        # stream fails. Record the partial write before close.
                        try:
                            output.flush()
                        except OSError:
                            pass
                        try:
                            observed = os.fstat(descriptor)
                            if (
                                not truncated
                                and before is not None
                                and _same_output_entry(before, observed)
                                and before.st_ctime_ns == observed.st_ctime_ns
                            ):
                                attempted = False
                            # A different file length can mean another writer
                            # truncated or extended this same inode.
                            elif observed.st_size == os.lseek(
                                descriptor, 0, os.SEEK_CUR
                            ):
                                written = observed
                        except OSError:
                            pass
                    raise
            # The opened descriptor was checked against this inode even when
            # the caller does not need publication or recovery metadata.
            if not os.path.samestat(existing, path.stat()):
                raise OSError(f"output file changed while writing it: {path}")
        except BaseException as failure:
            if receipt is not None and attempted:
                receipt.append(
                    (path, _observed_write(source, destination, written, partial=True))
                )
            # Closing a buffered stream can also fail while unwinding an
            # earlier write error. Report the original write failure.
            if (
                write_failure is not None
                and failure is not write_failure
                and isinstance(failure, OSError)
            ):
                raise write_failure from None
            raise
        if published is not None and written is not None:
            published(path, _observed_write(source, path, written) or written)


def _observed_write(
    source: Path, path: Path, written: os.stat_result | None, *, partial: bool = False
) -> os.stat_result | None:
    """Identify our write after close, including delayed Windows timestamps."""
    if written is None:
        return None
    try:
        current = path.stat()
        if (
            not os.path.samestat(written, current)
            or written.st_size != current.st_size
            or written.st_mode != current.st_mode
            or written.st_nlink != current.st_nlink
        ):
            return None
        same_times = (written.st_mtime_ns, written.st_ctime_ns) == (
            current.st_mtime_ns,
            current.st_ctime_ns,
        )
        if partial and not same_times and os.name != "nt":
            return None
        if partial or not same_times:
            if not _has_written_bytes(source, path, current, partial=partial):
                return None
        return current
    except OSError:
        return None


@contextmanager
def _open_observed_input(path: Path, observed: os.stat_result) -> Iterator[BinaryIO]:
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    with _open_binary_stream(path, flags, "rb") as source:
        if not _same_output_entry(observed, os.fstat(source.fileno())):
            raise OSError(f"output file changed while preparing it: {path}")
        yield source


def _has_written_bytes(
    source: Path, path: Path, observed: os.stat_result, *, partial: bool
) -> bool:
    with source.open("rb") as ready, _open_observed_input(path, observed) as current:
        opened = os.fstat(current.fileno())
        # On Windows Python 3.12+, stat reports creation time in st_ctime
        # while fstat reports change time. Compare those clocks separately.
        if not _same_output_entry(observed, opened) or (
            os.name != "nt" and observed.st_ctime_ns != opened.st_ctime_ns
        ):
            return False
        while True:
            chunk = current.read(64 * 1024)
            if chunk != ready.read(len(chunk)):
                return False
            if not chunk:
                final = os.fstat(current.fileno())
                named = path.stat()
                return (
                    (partial or not ready.read(1))
                    and _same_output_entry(opened, final)
                    and opened.st_ctime_ns == final.st_ctime_ns
                    and _same_output_entry(observed, named)
                    and observed.st_ctime_ns == named.st_ctime_ns
                )


@contextmanager
def stage_output_with_rollback(
    path: Path, recovery: ExitStack, companion_published: Callable[[], bool]
) -> Iterator[Path]:
    """Restore this output if the later publication raises an error.

    The two file publications remain separate.
    """
    receipt: list[_PublicationReceipt] = []

    def record(location: Path, observed: os.stat_result) -> None:
        receipt.append((location, observed))

    with stage_output(
        path, stage_linked_files=True, _published=record, _recover_partial=receipt
    ) as staged:
        recovery.enter_context(_restore_on_error(path, receipt, companion_published))
        yield staged


def _ignore_missing_cleanup_entry(
    _operation: Callable[..., object], _path: str, error: BaseException
) -> None:
    """Allow an already removed backup without suppressing other I/O errors."""
    if not isinstance(error, FileNotFoundError) or getattr(
        error, "winerror", None
    ) not in (None, 2, 3):
        raise error


def _new_backup_file(
    directory: Path | None, prefix: str, filename: str
) -> tuple[Path, os.stat_result]:
    staging = Path(tempfile.mkdtemp(prefix=prefix, dir=directory))
    observed = staging.lstat()
    try:
        return _staging_file(staging, filename), observed
    except OSError:
        if _same_staging_directory(staging, observed):
            shutil.rmtree(staging, onexc=_ignore_missing_cleanup_entry)
        raise


def _restore_replaced_file(
    backup: Path, destination: Path, current: os.stat_result
) -> None:
    try:
        backup.replace(destination)
    except OSError as exc:
        if exc.errno != errno.EXDEV and getattr(exc, "winerror", None) != 17:
            raise
        # Retain the original backup until the staged restore succeeds.
        with _stage_regular_output(destination, current, None) as staged:
            shutil.copy2(backup, staged)


@contextmanager
def _restore_on_error(
    path: Path,
    receipt: list[_PublicationReceipt],
    companion_published: Callable[[], bool],
) -> Iterator[None]:
    """Keep the prior bytes and only restore over this writer's publication."""
    # An alias of the parent can change after publication. Verify the same
    # physical entry, including any symlink at the output name, during recovery.
    entry_path = _physical_output_entry(path)
    try:
        destination = entry_path.resolve()
    except RuntimeError as exc:
        # Python <= 3.12 reports a symlink loop during non-strict resolution
        # as a RuntimeError rather than an ordinary filesystem error.
        raise OSError(f"cannot resolve output file {path}: {exc}") from exc
    entry = _stat_output_entry(entry_path)
    previous = _stat_output_entry(destination)
    follow_link = False
    if entry is not None and stat.S_ISLNK(entry.st_mode):
        linked = _regular_referent(entry_path, entry)
        if linked is not None and (
            previous is None or not os.path.samestat(previous, linked)
        ):
            # A descriptor link can open the file even if the target name no
            # longer reaches it. Use the original link and check its referent.
            destination = entry_path
            previous = linked
            follow_link = True
    if previous is not None and not stat.S_ISREG(previous.st_mode):
        yield
        return

    backup_entry = None
    remove_backup = True
    if previous is not None:
        if not follow_link:
            # Retry with a name as short as the publication directory before
            # falling back to a backup that might be on another filesystem.
            for prefix in (".quport-rollback-", ".quport-save-"):
                try:
                    backup_entry = _new_backup_file(
                        destination.parent, prefix, path.name
                    )
                    break
                except PermissionError:
                    break  # A read-only parent can still allow an in-place write.
                except OSError as exc:
                    if not _path_too_long(exc):
                        raise
        if backup_entry is None:
            backup_entry = _new_backup_file(None, "quport-rollback-", path.name)

    primary_failure: BaseException | None = None
    try:
        if backup_entry is not None and previous is not None:
            backup, backup_directory = backup_entry
            with ExitStack() as files:
                try:
                    before = files.enter_context(
                        _open_observed_input(destination, previous)
                    )
                except PermissionError:
                    # A write-only output remains usable, but there are no
                    # prior bytes we can recover if publication fails.
                    yield
                    return
                with backup.open("wb") as saved:
                    shutil.copyfileobj(before, saved)
            _verify_staging_directory(backup.parent, backup_directory)
            shutil.copystat(destination, backup)
            current = _stat_output_entry(destination, follow_link=follow_link)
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
                # Preserve the backup until rollback finishes, even if interrupted.
                remove_backup = False
                try:
                    if written is None:
                        raise OSError("the partial output could not be verified")
                    current = _stat_output_entry(destination, follow_link=follow_link)
                    if (
                        location not in (path, destination)
                        or (not follow_link and entry_path.resolve() != destination)
                        or current is None
                        or not _same_output_entry(written, current)
                        or written.st_ctime_ns != current.st_ctime_ns
                        or (
                            entry is not None
                            and stat.S_ISLNK(entry.st_mode)
                            and not _same_output_entry(
                                entry, _stat_output_entry(entry_path)
                            )
                        )
                    ):
                        raise OSError("the output changed before rollback")
                    if previous is None:
                        destination.unlink()
                    elif backup_entry is not None:
                        backup, backup_directory = backup_entry
                        _verify_staging_directory(backup.parent, backup_directory)
                        if os.path.samestat(previous, written):
                            _update_existing_file(
                                backup, destination, current, follow_link=follow_link
                            )
                        else:
                            _restore_replaced_file(backup, destination, current)
                except (OSError, RuntimeError) as rollback_error:
                    backup_hint = ""
                    if backup_entry is not None:
                        backup, backup_directory = backup_entry
                        if _same_staging_directory(backup.parent, backup_directory):
                            backup_hint = f" Prior bytes are in {backup}."
                    raise OSError(
                        f"{failure}. Could not restore {path} because {rollback_error}.{backup_hint}"
                    ) from rollback_error
                else:
                    remove_backup = True
            raise
    except BaseException as failure:
        primary_failure = failure
        raise
    finally:
        if backup_entry is not None and remove_backup:
            backup, backup_directory = backup_entry
            try:
                if _same_staging_directory(backup.parent, backup_directory):
                    shutil.rmtree(backup.parent, onexc=_ignore_missing_cleanup_entry)
            except OSError as cleanup_error:
                if primary_failure is None:
                    raise
                primary_failure.add_note(
                    f"Could not remove rollback backup directory {backup.parent} "
                    f"because {cleanup_error}."
                )


@contextmanager
def open_text_output(
    path: str | os.PathLike[str], *, newline: str | None = None
) -> Iterator[TextIO]:
    """Write UTF-8 and publish after a successful close when possible."""
    if not isinstance(path, str | os.PathLike):
        raise ValueError("path must be a filesystem path")
    name = os.fspath(path)
    # Inspect the spelling before Path drops trailing separators or a final dot.
    if os.path.basename(name) in ("", ".", "..") and not is_windows_null(name):
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), name)
    with (
        stage_output(Path(name), stage_linked_files=True) as staged,
        staged.open("w", encoding="utf-8", newline=newline) as stream,
    ):
        yield stream

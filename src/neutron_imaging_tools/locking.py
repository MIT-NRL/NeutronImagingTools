"""Cross-platform advisory locks for workspace and workflow writers."""

import os


def lock_writer(stream):
    """Try once to hold the lock until the caller closes this file."""
    if os.name == "nt":
        import msvcrt

        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except PermissionError as exc:
            raise BlockingIOError("Another writer holds the lock") from exc
    else:
        import fcntl

        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

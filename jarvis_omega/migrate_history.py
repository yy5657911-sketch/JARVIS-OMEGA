"""Explicit offline upgrade of the legacy JARVIS history file. Never runs at startup."""
from contextlib import closing
from hashlib import sha256
import hmac
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from .storage import History, UnsafeStorage, check_database, configure_database, local_state_directory
from .windows_protection import ProtectionError, Protector, wipe

MAGIC = b"JOG2\x00"


def read_snapshot(source, label):
    check_database(source)
    data = source.read_bytes()
    if not data.startswith(MAGIC):
        raise ProtectionError()
    start = len(MAGIC) + 4
    end = start + int.from_bytes(data[len(MAGIC):start], "big")
    if not 32 <= end - start <= 4096 or end >= len(data):
        raise ProtectionError()
    box = Protector(b"backup/" + label, data[start:end])
    return box.open(b"archive", data[end:])


def snapshot(raw, destination, label):
    check_database(destination)
    protector = Protector.create(b"backup/" + label)
    key = protector.wrapped_key
    # The archive contains only a DPAPI-wrapped integrity key and sealed data.
    with destination.open("xb") as out:
        out.write(MAGIC + len(key).to_bytes(4, "big") + key)
        out.write(protector.seal(b"archive", raw))
        out.flush()
        os.fsync(out.fileno())
    with read_snapshot(destination, label) as recovered:
        if not hmac.compare_digest(raw, recovered):
            raise ProtectionError()


def _validate_schema(db):
    schema = list(db.execute("SELECT type,name FROM sqlite_master WHERE name NOT GLOB 'sqlite_*'"))
    columns = list(db.execute("PRAGMA table_info(turns)"))
    if (schema != [("table", "turns")] or
            [(row[1], row[2]) for row in columns] !=
            [("id", "INTEGER"), ("user_text", "TEXT"), ("reply_text", "TEXT")] or
            db.execute("PRAGMA quick_check").fetchall() != [("ok",)]):
        raise UnsafeStorage("Unexpected history format. Nothing was replaced.")


def recover_copy(source, directory, *, approved=False):
    """Recover an original backup to a NEW encrypted history, never overwrite the live file."""
    if approved is not True:
        raise PermissionError("Explicit recovery approval required.")
    from uuid import uuid4
    destination = directory / ("recovered-" + uuid4().hex + ".sqlite")
    check_database(destination)
    with read_snapshot(source, b"history") as original, closing(sqlite3.connect(":memory:")) as db:
        db.deserialize(original)
        configure_database(db)
        _validate_schema(db)
        query = "SELECT user_text,reply_text FROM turns ORDER BY id"
        with closing(History(destination)) as target:
            for user, reply in db.execute(query):
                target.add(user, reply)
        with closing(History(destination)) as target:
            stored = target._db.execute("SELECT id,sealed FROM turns ORDER BY id")
            for expected, item in zip(db.execute(query), stored, strict=True):
                if tuple(target._decode(*item)) != expected:
                    raise ProtectionError()
    return destination


def _quiet(path):
    check_database(path)
    if any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
        raise UnsafeStorage("Close the assistant and check pending database journals first.")


def migrate(directory: Path, backup: Path, *, approved=False):
    if approved is not True:
        raise PermissionError("Explicit local migration approval required.")
    path = directory / "history.sqlite"
    _quiet(path)
    if not path.is_file() or path.stat().st_size > 48 * 1024 * 1024:
        raise UnsafeStorage("History missing or beyond the migration size limit.")
    if not backup.is_dir() or not backup.is_relative_to(directory):
        raise UnsafeStorage("Use an existing local backup folder inside JARVIS data.")
    check_database(backup)
    with TemporaryDirectory(dir=directory, prefix="guardian-stage-") as temporary:
        stage = Path(temporary) / "history.sqlite"
        with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=0)) as src:
            configure_database(src)
            src.execute("BEGIN EXCLUSIVE")
            _quiet(path)
            _validate_schema(src)
            raw = bytearray(path.read_bytes())
            try:
                digest = sha256(raw).digest()
                snapshot(raw, backup / "history.sqlite.dpapi", b"history")
            finally:
                wipe(raw)
            for name in ("events.log", "events.log.1", "events.log.2"):
                logfile = directory / name
                check_database(logfile)
                if logfile.is_file() and logfile.stat().st_size:
                    snapshot(logfile.read_bytes(), backup / (name + ".dpapi"), name.encode())
            query = "SELECT user_text,reply_text FROM turns ORDER BY id"
            with closing(History(stage)) as target:
                for user, reply in src.execute(query):
                    target.add(user, reply)
            # Reopen the on-disk file and verify every decrypted pair in order.
            with closing(History(stage)) as target:
                encrypted = target._db.execute("SELECT id,sealed FROM turns ORDER BY id")
                for expected, item in zip(src.execute(query), encrypted, strict=True):
                    if tuple(target._decode(*item)) != expected:
                        raise ProtectionError()
                if target._db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                    raise ProtectionError()
            src.rollback()
        # Close the exclusive handle for Windows replacement. Abort on any observed change.
        _quiet(path)
        _quiet(stage)
        if sha256(path.read_bytes()).digest() != digest:
            raise UnsafeStorage("History changed during migration. Nothing was replaced.")
        sealed_hash = sha256(stage.read_bytes()).digest()
        os.replace(stage, path)
        if sha256(path.read_bytes()).digest() != sealed_hash:
            raise ProtectionError()
        with closing(History(path)) as final:
            final.recent()
        return True


if __name__ == "__main__":
    import sys
    if not sys.stdin.isatty() or input("Back up and encrypt local history? Type MIGRATE: ") != "MIGRATE":
        raise SystemExit("Cancelled.")
    root = local_state_directory()
    from uuid import uuid4
    dest = root / ("history-backup-" + uuid4().hex)
    dest.mkdir()
    try:
        migrate(root, dest, approved=True)
    except Exception:
        raise SystemExit("Migration stopped. Check the database and protected backup before retrying.") from None
    print("Verified encrypted history. Protected backup folder", dest)
